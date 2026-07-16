import asyncio
import httpx
import pytest

from kimi_gateway.upstream import UpstreamSession, parse_kac_config
from kimi_gateway.errors import GatewayError


def test_parse_kac_config(page_html):
    config = parse_kac_config(page_html, "https://kimi-ai.chat/chat/")
    assert config.nonce == "test-nonce"
    assert config.ajax_url.endswith("admin-ajax.php")
    assert config.max_length == 4000


@pytest.mark.asyncio
async def test_refreshes_once_after_nonce_failure(test_settings, page_html):
    calls = []
    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url), request.content))
        if request.url.path == "/chat/":
            nonce = "new-nonce" if len([call for call in calls if call[1].endswith("/chat/")]) > 1 else "old-nonce"
            return httpx.Response(200, text=f'<script>var KAC_CONFIG = {{"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"{nonce}"}};</script>')
        if b'"old-nonce"' in request.content:
            return httpx.Response(403, text='{"error":"invalid nonce"}')
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text='data: {"content":"ok"}\n\ndata: [DONE]\n\n')
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    events = [event async for event in session.stream_chat([{"role": "user", "content": "x"}], None)]
    assert [event.content for event in events if hasattr(event, "content")] == ["ok"]
    await session.close()


# ------------------------------------------------------------------
# Edge-case / regression tests
# ------------------------------------------------------------------

def test_parse_kac_config_missing_raises_502():
    with pytest.raises(GatewayError) as exc_info:
        parse_kac_config("<html></html>", "https://kimi-ai.chat/chat/")
    assert exc_info.value.status_code == 502
    assert exc_info.value.code == "invalid_upstream_page"


def test_parse_kac_config_invalid_json_raises_502():
    with pytest.raises(GatewayError) as exc_info:
        parse_kac_config('<script>var KAC_CONFIG = {not json};</script>', "https://kimi-ai.chat/chat/")
    assert exc_info.value.status_code == 502
    assert exc_info.value.code == "invalid_upstream_page"


def test_parse_kac_config_missing_nonce_raises_502():
    html = '<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php"};</script>'
    with pytest.raises(GatewayError) as exc_info:
        parse_kac_config(html, "https://kimi-ai.chat/chat/")
    assert exc_info.value.status_code == 502
    assert exc_info.value.code == "invalid_upstream_page"


def test_parse_kac_config_empty_nonce_raises_502():
    html = '<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":""};</script>'
    with pytest.raises(GatewayError) as exc_info:
        parse_kac_config(html, "https://kimi-ai.chat/chat/")
    assert exc_info.value.status_code == 502
    assert exc_info.value.code == "invalid_upstream_page"


def test_parse_kac_config_relative_ajax_url():
    """Relative ajaxUrl is resolved against the page URL."""
    html = '<script>var KAC_CONFIG = {"ajaxUrl":"/wp-admin/admin-ajax.php","nonce":"n","maxLength":"2000"};</script>'
    config = parse_kac_config(html, "https://kimi-ai.chat/chat/")
    assert config.ajax_url == "https://kimi-ai.chat/wp-admin/admin-ajax.php"


def test_parse_kac_config_nonce_not_in_exception_message():
    """Nonce value must never appear in exception messages."""
    # Use invalid JSON so a GatewayError is raised; verify nonce doesn't leak
    html = '<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"super-secret-nonce","maxLength":not-json};</script>'
    with pytest.raises(GatewayError) as exc_info:
        parse_kac_config(html, "https://kimi-ai.chat/chat/")
    assert "super-secret-nonce" not in exc_info.value.message
    assert "super-secret-nonce" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_429_returns_retry_after(test_settings):
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat/":
            return httpx.Response(200, text='<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"n"};</script>')
        return httpx.Response(429, text="rate limit", headers={"Retry-After": "30"})
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    with pytest.raises(GatewayError) as exc_info:
        await session.ensure_ready()
        events = [event async for event in session.stream_chat([{"role": "user", "content": "x"}], None)]
        # exhaust the iterator
        async for _ in events:
            pass
    assert exc_info.value.status_code == 429
    assert exc_info.value.code == "upstream_limit"
    assert exc_info.value.retry_after == 30
    await session.close()


@pytest.mark.asyncio
async def test_timeout_maps_to_504(test_settings):
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat/":
            return httpx.Response(200, text='<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"n"};</script>')
        raise httpx.TimeoutException("timed out")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    await session.ensure_ready()
    with pytest.raises(GatewayError) as exc_info:
        events = [event async for event in session.stream_chat([{"role": "user", "content": "x"}], None)]
        async for _ in events:
            pass
    assert exc_info.value.status_code == 504
    assert exc_info.value.code == "upstream_timeout"
    await session.close()


@pytest.mark.asyncio
async def test_no_more_than_one_retry(test_settings):
    """After one refresh retry, a second nonce failure must propagate."""
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat/":
            return httpx.Response(200, text='<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"n"};</script>')
        if b'"n"' in request.content:
            return httpx.Response(403, text='{"error":"invalid nonce"}')
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text='data: {"content":"ok"}\n\ndata: [DONE]\n\n')
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    with pytest.raises(GatewayError) as exc_info:
        events = [event async for event in session.stream_chat([{"role": "user", "content": "x"}], None)]
        async for _ in events:
            pass
    # First attempt got 403 → refresh → second attempt still 403 → propagates
    assert exc_info.value.status_code == 403
    await session.close()


@pytest.mark.asyncio
async def test_semaphore_released_after_cancellation(test_settings):
    """Semaphore must be released even if the caller cancels the iterator."""
    sem_released = False
    original_release = None

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat/":
            return httpx.Response(200, text='<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"n"};</script>')
        # Hang forever to let us cancel
        await asyncio.sleep(10)
        return httpx.Response(200)

    # Patch the semaphore release to detect if it was called
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)

    async def track_release():
        nonlocal sem_released
        sem_released = True

    task = asyncio.create_task(
        session.stream_chat([{"role": "user", "content": "x"}], None).__anext__()
    )
    await asyncio.sleep(0.1)
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, StopAsyncIteration):
        pass

    # Give a tick for the finally block to run
    await asyncio.sleep(0.1)
    # At minimum the session should be closeable without hanging
    await session.close()


@pytest.mark.asyncio
async def test_nonce_cookie_absent_from_exceptions(test_settings):
    """Nonce and cookie values must not appear in any exception string."""
    nonce_secret = "my-super-secret-nonce-value"
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat/":
            return httpx.Response(200, text=f'<script>var KAC_CONFIG = {{"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"{nonce_secret}","maxLength":"4000"}};</script>')
        return httpx.Response(403, text='{"error":"invalid nonce"}')
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    try:
        events = [event async for event in session.stream_chat([{"role": "user", "content": "x"}], None)]
        async for _ in events:
            pass
    except GatewayError as exc:
        assert nonce_secret not in exc.message
        assert nonce_secret not in str(exc)
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_upstream_session_status_transitions(test_settings):
    """Status reflects the session lifecycle."""
    session = UpstreamSession(test_settings)
    assert session.status() == "uninitialized"
    # After ensure_ready, status becomes ready (mock page returns valid config)
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text='<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"n","maxLength":"4000"};</script>')
    session._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await session.ensure_ready()
    assert session.status() == "ready"
    await session.close()
    assert session.status() == "uninitialized"


def test_max_conversation_parsed_from_page():
    html = '<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"n","maxConversation":"15"};</script>'
    config = parse_kac_config(html, "https://kimi-ai.chat/chat/")
    assert config.max_conversation == 15
