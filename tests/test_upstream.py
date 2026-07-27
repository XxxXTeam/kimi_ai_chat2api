import asyncio
import json
import httpx
import pytest

from kimi_gateway.upstream import UpstreamSession, parse_kac_config
from kimi_gateway.errors import GatewayError
from kimi_gateway.models import ErrorEvent


def test_parse_kac_config(page_html):
    config = parse_kac_config(page_html, "https://kimi-ai.chat/chat/")
    assert config.nonce == "test-nonce"
    assert config.ajax_url.endswith("admin-ajax.php")
    assert config.max_length == 4000


def test_parse_kac_config_allows_script_attributes():
    """Real upstream uses <script id="kac-chat-js-extra" type="text/javascript">; the parser must accept attributes."""
    html = '<script id="kac-chat-js-extra" type="text/javascript">var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"attr-nonce","maxLength":"4000"};</script>'
    config = parse_kac_config(html, "https://kimi-ai.chat/chat/")
    assert config.nonce == "attr-nonce"
    assert config.ajax_url.endswith("admin-ajax.php")


@pytest.mark.asyncio
async def test_do_stream_post_uses_chat_stream_action_and_no_body_action(test_settings):
    """Real upstream expects `?action=kac_chat_stream` on the URL and `{nonce, messages, image}` in the body.

    Regression test: previously the gateway POSTed to the bare ajaxUrl with `action: kimi_chat` in the body.
    """
    captured: dict = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat/":
            return httpx.Response(
                200,
                text='<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"abc","maxLength":"4000"};</script>',
            )
        captured["url"] = str(request.url)
        try:
            captured["body"] = json.loads(request.content.decode("utf-8"))
        except Exception:
            captured["body"] = request.content.decode("utf-8", errors="replace")
        # Emit one data chunk so the generator returns
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text='data: {"content":"ok"}\n\ndata: [DONE]\n\n',
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    try:
        events = [
            ev async for ev in session.stream_chat([{"role": "user", "content": "hi"}], None)
        ]
        assert any(getattr(ev, "content", None) == "ok" for ev in events)
    finally:
        await session.close()

    url = captured["url"]
    assert "wp-admin/admin-ajax.php" in url and "action=kac_chat_stream" in url, url
    assert url.startswith("https://kimi-ai.chat"), url

    body = captured["body"]
    assert "action" not in body, body
    assert body.get("nonce") == "abc"
    assert body.get("messages") == [{"role": "user", "content": "hi"}]
    # image is always a string key, defaulting to ""
    assert body.get("image") == ""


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
async def test_transport_error_retries_once_and_succeeds(test_settings):
    """Connect error on first POST attempt triggers one transparent retry; second attempt succeeds."""
    calls = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.url.path == "/chat/":
            return httpx.Response(
                200,
                text='<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"n"};</script>',
            )
        # First POST: simulate a dropped stream (corporate proxy issue)
        post_count = len([c for c in calls if c[0] == "POST"])
        if post_count == 1:
            raise httpx.ConnectError("connection refused")
        # Second POST: succeeds
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text='data: {"content":"recovered"}\n\ndata: [DONE]\n\n',
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    events = [event async for event in session.stream_chat([{"role": "user", "content": "x"}], None)]
    contents = [e.content for e in events if hasattr(e, "content")]
    assert contents == ["recovered"]
    # One page fetch + two POST attempts
    post_calls = [c for c in calls if c[0] == "POST"]
    assert len(post_calls) == 2
    await session.close()


@pytest.mark.asyncio
async def test_transport_error_on_both_attempts_propagates_502(test_settings):
    """Connect error on both POST attempts surfaces 502 upstream_network_error."""
    calls = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.url.path == "/chat/":
            return httpx.Response(
                200,
                text='<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"n"};</script>',
            )
        raise httpx.ConnectError("connection reset")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    await session.ensure_ready()
    with pytest.raises(GatewayError) as exc_info:
        events = [event async for event in session.stream_chat([{"role": "user", "content": "x"}], None)]
        async for _ in events:
            pass
    assert exc_info.value.status_code == 502
    assert exc_info.value.code == "upstream_network_error"
    # One page fetch + two failed POST attempts
    post_calls = [c for c in calls if c[0] == "POST"]
    assert len(post_calls) == 2
    await session.close()


@pytest.mark.asyncio
async def test_timeout_not_retried_504_preserved(test_settings):
    """Timeout is NOT retried; current 504 behavior is preserved."""
    calls = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.url.path == "/chat/":
            return httpx.Response(
                200,
                text='<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"n"};</script>',
            )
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
    # Only one POST attempt (no retry for timeouts)
    post_calls = [c for c in calls if c[0] == "POST"]
    assert len(post_calls) == 1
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
    """Semaphore must be released even if the caller cancels mid-stream.

    The semaphore has capacity 1 (from default ``upstream_max_concurrent``).
    We acquire it ourselves (so the session can never enter), wrap the
    ``stream_chat`` iterator in a task, cancel it, then prove the semaphore
    is actually free again by successfully acquiring it with a zero-wait.
    """
    client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, text='<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"n"};</script>')
    ))
    session = UpstreamSession(test_settings, client=client)

    # Start the stream_chat generator in a background task.
    started = asyncio.Event()
    async def runner():
        agen = session.stream_chat([{"role": "user", "content": "x"}], None)
        try:
            started.set()
            await agen.__anext__()
        finally:
            await agen.aclose()

    task = asyncio.create_task(runner())
    await started.wait()
    # Give the semaphore.acquire() and ensure_ready() time to complete
    await asyncio.sleep(0.05)

    # Cancel the task and wait for the finally block to release the sem.
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, StopAsyncIteration):
        pass

    # Allow the event loop to process the cancellation propagation
    for _ in range(50):
        if not session._sem.locked():
            break
        await asyncio.sleep(0.01)
    assert not session._sem.locked(), "semaphore should be released after cancellation"

    # Stronger proof: actually acquire it with no wait.
    assert session._sem._value == 1, "semaphore should have full capacity after release"

    await session.close()


@pytest.mark.asyncio
async def test_fetch_page_config_timeout_maps_to_504(test_settings):
    """``_fetch_page_config`` must catch TimeoutException before HTTPError and map to 504.

    httpx.TimeoutException is a subclass of httpx.HTTPError, so without
    the correct except order timeouts would silently fall through to the
    502 branch.
    """
    async def handler(request: httpx.Request) -> httpx.Response:
        # Page-fetch path (GET /chat/) should raise TimeoutException
        raise httpx.TimeoutException("page timed out")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    with pytest.raises(GatewayError) as exc_info:
        await session.ensure_ready()
    assert exc_info.value.status_code == 504, (
        f"timeout must map to 504, not {exc_info.value.status_code}"
    )
    assert exc_info.value.code == "upstream_timeout"
    await session.close()


@pytest.mark.asyncio
async def test_sse_nonce_invalid_event_triggers_refresh(test_settings):
    """When upstream SSE yields a nonce-invalid ErrorEvent, refresh and recover.

    First stream returns an ``{"error":{"type":"nonce_invalid",...}}``
    payload; second stream (after refresh) returns real content. The
    recovered content must reach the caller; the nonce-invalid ErrorEvent
    must not.
    """
    calls = []
    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url), request.content))
        if request.url.path == "/chat/":
            nonce = "new-nonce" if len([c for c in calls if c[1].endswith("/chat/")]) > 1 else "old-nonce"
            return httpx.Response(200, text=f'<script>var KAC_CONFIG = {{"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"{nonce}"}};</script>')
        if b'"old-nonce"' in request.content:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text='data: {"error":{"message":"nonce invalid","type":"nonce_invalid"}}\n\n',
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text='data: {"content":"recovered"}\n\ndata: [DONE]\n\n',
        )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    events = [event async for event in session.stream_chat([{"role": "user", "content": "x"}], None)]
    # Caller must not see the nonce-invalid ErrorEvent at all.
    assert all(not isinstance(e, ErrorEvent) for e in events)
    contents = [e.content for e in events if hasattr(e, "content")]
    assert contents == ["recovered"]
    # And the page was re-fetched exactly once.
    page_calls = [c for c in calls if c[1].endswith("/chat/")]
    assert len(page_calls) == 2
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


# ---------------------------------------------------------------------------
# Rate-limit retry tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sse_rate_limit_event_triggers_refresh_and_retry(test_settings):
    """SSE ErrorEvent with rate-limit error_type triggers one transparent refresh+retry.

    First stream returns a rate-limit ErrorEvent; second stream (after refresh)
    returns real content. The caller sees only the recovered content; the
    rate-limit ErrorEvent is NOT surfaced.
    """
    calls = []
    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url), request.content))
        if request.url.path == "/chat/":
            page_count = len([c for c in calls if c[1].endswith("/chat/")])
            nonce = "refreshed-nonce" if page_count > 1 else "first-nonce"
            return httpx.Response(
                200,
                text=f'<script>var KAC_CONFIG = {{"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"{nonce}"}};</script>',
            )
        # First POST: SSE rate-limit error event
        post_count = len([c for c in calls if c[0] == "POST"])
        if post_count == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text='data: {"error":{"message":"You are sending messages too quickly. Please wait a moment and try again.","type":"rate_limit_error"}}\n\n',
            )
        # Second POST: succeeds with real content
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text='data: {"content":"rate-limit recovered"}\n\ndata: [DONE]\n\n',
        )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    events = [event async for event in session.stream_chat([{"role": "user", "content": "x"}], None)]
    # Caller must not see the rate-limit ErrorEvent at all.
    assert all(not isinstance(e, ErrorEvent) for e in events), (
        f"Unexpected ErrorEvent in output: {[e for e in events if isinstance(e, ErrorEvent)]}"
    )
    contents = [e.content for e in events if hasattr(e, "content")]
    assert contents == ["rate-limit recovered"]
    # Page was re-fetched exactly once.
    page_calls = [c for c in calls if c[1].endswith("/chat/")]
    assert len(page_calls) == 2, f"Expected 2 page fetches, got {len(page_calls)}"
    await session.close()


@pytest.mark.asyncio
async def test_http_429_triggers_refresh_and_retry_succeeds(test_settings):
    """HTTP 429 on first POST triggers one transparent refresh+retry; second attempt succeeds."""
    calls = []
    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.url.path == "/chat/":
            return httpx.Response(
                200,
                text='<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"n"};</script>',
            )
        post_count = len([c for c in calls if c[0] == "POST"])
        if post_count == 1:
            return httpx.Response(429, text="rate limit", headers={"Retry-After": "10"})
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text='data: {"content":"recovered"}\n\ndata: [DONE]\n\n',
        )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    events = [event async for event in session.stream_chat([{"role": "user", "content": "x"}], None)]
    contents = [e.content for e in events if hasattr(e, "content")]
    assert contents == ["recovered"], f"Expected ['recovered'], got {contents}"
    post_calls = [c for c in calls if c[0] == "POST"]
    assert len(post_calls) == 2
    await session.close()


@pytest.mark.asyncio
async def test_http_429_triggers_refresh_and_retry_fails_both(test_settings):
    """HTTP 429 on both POST attempts surfaces 429 upstream_limit with retry_after from second response."""
    calls = []
    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.url.path == "/chat/":
            return httpx.Response(
                200,
                text='<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"n"};</script>',
            )
        post_count = len([c for c in calls if c[0] == "POST"])
        if post_count == 1:
            return httpx.Response(429, text="rate limit", headers={"Retry-After": "5"})
        return httpx.Response(429, text="rate limit", headers={"Retry-After": "30"})
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    await session.ensure_ready()
    with pytest.raises(GatewayError) as exc_info:
        events = [event async for event in session.stream_chat([{"role": "user", "content": "x"}], None)]
        async for _ in events:
            pass
    assert exc_info.value.status_code == 429
    assert exc_info.value.code == "upstream_limit"
    assert exc_info.value.retry_after == 30  # retry_after from second (final) attempt
    post_calls = [c for c in calls if c[0] == "POST"]
    assert len(post_calls) == 2
    await session.close()


@pytest.mark.asyncio
async def test_sse_rate_limit_event_on_both_attempts_propagates_retry_after(test_settings):
    """Two consecutive SSE rate-limit ErrorEvents raise a real 429 with the second's retry_after.

    The first rate-limit SSE event is intercepted and triggers a retry. When the
    recovered stream also yields a rate-limit SSE event, a real GatewayError(429)
    is raised — not a fake streaming error chunk — so the OpenAI gateway can
    return a proper 429 response with Retry-After header.
    """
    calls = []
    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.url.path == "/chat/":
            return httpx.Response(
                200,
                text='<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"n"};</script>',
            )
        post_count = len([c for c in calls if c[0] == "POST"])
        if post_count == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text='data: {"error":{"message":"rate limit","type":"rate_limit_error"},"retryAfter":7}\n\n',
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text='data: {"error":{"message":"still rate limited","type":"rate_limit_error"},"retryAfter":15}\n\n',
        )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    await session.ensure_ready()
    with pytest.raises(GatewayError) as exc_info:
        events = [event async for event in session.stream_chat([{"role": "user", "content": "x"}], None)]
        async for _ in events:
            pass
    assert exc_info.value.status_code == 429
    assert exc_info.value.code == "upstream_limit"
    assert exc_info.value.retry_after == 15
    post_calls = [c for c in calls if c[0] == "POST"]
    assert len(post_calls) == 2
    await session.close()


@pytest.mark.asyncio
async def test_sse_rate_limit_first_retry_succeeds_with_content_then_second_only_no_error_event(test_settings):
    """First attempt rate-limited; second attempt returns content only — caller sees content, zero ErrorEvents.

    Unlike the nonce-retry path (which is all-or-nothing), the SSE rate-limit retry
    is transparent: the rate-limit event is dropped, the recovered stream is yielded
    as-is. This test confirms that when the second attempt succeeds with real content,
    no ErrorEvent ever reaches the caller.
    """
    calls = []
    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url), request.content))
        if request.url.path == "/chat/":
            page_count = len([c for c in calls if c[1].endswith("/chat/")])
            nonce = "refreshed-nonce" if page_count > 1 else "first-nonce"
            return httpx.Response(
                200,
                text=f'<script>var KAC_CONFIG = {{"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"{nonce}"}};</script>',
            )
        post_count = len([c for c in calls if c[0] == "POST"])
        if post_count == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text='data: {"error":{"message":"You are sending messages too quickly.","type":"rate_limit_error"}}\n\n',
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text='data: {"content":"hello from second attempt"}\n\ndata: [DONE]\n\n',
        )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    events = [event async for event in session.stream_chat([{"role": "user", "content": "x"}], None)]
    # Caller must not see any ErrorEvent — the rate-limit was silently dropped
    # and the recovered content was yielded transparently.
    assert all(not isinstance(e, ErrorEvent) for e in events), (
        f"Unexpected ErrorEvent in output: {[e for e in events if isinstance(e, ErrorEvent)]}"
    )
    contents = [e.content for e in events if hasattr(e, "content")]
    assert contents == ["hello from second attempt"]
    page_calls = [c for c in calls if c[1].endswith("/chat/")]
    assert len(page_calls) == 2
    await session.close()


# ---------------------------------------------------------------------------
# Session-expired (stale nonce) recovery — HAR/live-verified behaviour
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_session_expired_sse_triggers_nonce_refresh_and_retry(test_settings):
    """A stale nonce comes back as HTTP 200 + {"error":"Your session expired..."}.

    Verified against live upstream: an invalid nonce does NOT produce a 401/403,
    it produces a 200 text/event-stream whose single data frame is
    ``{"error":"Your session expired. Please refresh the page and try again."}``.
    The session must treat that as a nonce error, re-fetch the page for a fresh
    nonce, and retry once — without surfacing the error to the caller.
    """
    posts: list[str] = []
    nonces = iter(["stale-nonce", "fresh-nonce"])

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat/":
            nonce = next(nonces)
            return httpx.Response(
                200,
                text='<script id="kac-chat-js-extra">var KAC_CONFIG = '
                f'{{"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"{nonce}"}};</script>',
            )
        body = json.loads(request.content)
        posts.append(body["nonce"])
        if body["nonce"] == "stale-nonce":
            return httpx.Response(
                200,
                text='data: {"error":"Your session expired. Please refresh the page and try again."}\n\n',
                headers={"Content-Type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            text='data: {"content":"recovered"}\n\ndata: [DONE]\n\n',
            headers={"Content-Type": "text/event-stream"},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    events = [e async for e in session.stream_chat([{"role": "user", "content": "hi"}], None)]

    # Retried with a freshly fetched nonce, and the caller never saw the error.
    assert posts == ["stale-nonce", "fresh-nonce"]
    contents = [e.content for e in events if hasattr(e, "content")]
    assert contents == ["recovered"]
    assert not any(isinstance(e, ErrorEvent) for e in events)
    await client.aclose()


@pytest.mark.asyncio
async def test_post_sends_browser_like_headers(test_settings):
    """Upstream sits behind Cloudflare; the POST must carry the browser headers seen in the HAR."""
    captured: dict = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat/":
            return httpx.Response(
                200,
                text='<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"abc"};</script>',
            )
        captured.update(request.headers)
        return httpx.Response(
            200,
            text='data: {"content":"ok"}\n\ndata: [DONE]\n\n',
            headers={"Content-Type": "text/event-stream"},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    session = UpstreamSession(test_settings, client=client)
    _ = [e async for e in session.stream_chat([{"role": "user", "content": "hi"}], None)]

    assert captured["origin"] == "https://kimi-ai.chat"
    assert captured["referer"] == "https://kimi-ai.chat/chat/"
    assert captured["accept"] == "*/*"
    assert captured["sec-fetch-site"] == "same-origin"
    assert "Mozilla/5.0" in captured["user-agent"]
    await client.aclose()
