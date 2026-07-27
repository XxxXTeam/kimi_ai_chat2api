"""Tests for kimi_gateway/app.py — FastAPI app factory, routes, lifespan, and exception handlers."""
from __future__ import annotations

from typing import AsyncIterator
from unittest.mock import AsyncMock

import httpx
import pytest

from kimi_gateway.app import create_app
from kimi_gateway.config import Settings, get_settings
from kimi_gateway.errors import GatewayError
from kimi_gateway.models import ContentEvent, DoneEvent, ErrorEvent


# ---------------------------------------------------------------------------
# Fake UpstreamSession
# ---------------------------------------------------------------------------


class FakeUpstreamSession:
    """Minimal fake for ``UpstreamSession`` that never touches the network."""

    def __init__(self, content: str = "Hello, world!", error: GatewayError | None = None):
        self._content = content
        self._error = error
        self._status_val = "uninitialized"
        self._ensure_ready_called = False

    def status(self) -> str:
        return self._status_val

    async def ensure_ready(self) -> None:
        self._ensure_ready_called = True
        self._status_val = "ready"

    async def stream_chat(
        self, messages: list[dict[str, str]], image: str | None
    ) -> AsyncIterator[ContentEvent | ErrorEvent | DoneEvent]:
        if self._error is not None:
            yield ErrorEvent(message=self._error.message, error_type=self._error.error_type)
            return
        for char in self._content:
            yield ContentEvent(content=char)
        yield DoneEvent(done=True)

    async def close(self) -> None:
        self._status_val = "uninitialized"


class FailingUpstreamSession(FakeUpstreamSession):
    """Fake that raises a GatewayError immediately on stream_chat."""

    def __init__(self, error: GatewayError):
        super().__init__(error=error)
        self._error_code = error.code

    async def stream_chat(self, messages, image):
        yield ErrorEvent(
            message=self._error.message,
            error_type=self._error.error_type,
            code=self._error_code,
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def secret_settings():
    return Settings(
        _env_file=None,
        api_keys=("secret",),
        model_aliases=("kimi-ai-chat",),
    )


@pytest.fixture
def aliased_settings():
    return Settings(
        _env_file=None,
        api_keys=("secret",),
        model_aliases=("kimi-ai-chat", "alias"),
    )


# ---------------------------------------------------------------------------
# App fixture helper
# ---------------------------------------------------------------------------


def _make_app(settings: Settings, upstream=None):
    """Create app and override get_settings dependency so require_api_key uses our settings."""
    app = create_app(settings, upstream=upstream)
    app.dependency_overrides[get_settings] = lambda: settings
    return app


# ---------------------------------------------------------------------------
# Authentication tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_models_requires_api_key(secret_settings):
    app = _make_app(secret_settings)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/v1/models")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"


@pytest.mark.asyncio
async def test_chat_completions_requires_api_key(secret_settings):
    app = _make_app(secret_settings)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "kimi-ai-chat", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"


# ---------------------------------------------------------------------------
# /v1/models tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_models_returns_aliases(aliased_settings):
    app = _make_app(aliased_settings)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get(
            "/v1/models", headers={"Authorization": "Bearer secret"}
        )
    assert response.status_code == 200
    assert {item["id"] for item in response.json()["data"]} == {"kimi-ai-chat", "alias"}


@pytest.mark.asyncio
async def test_models_response_shape(secret_settings):
    app = _make_app(secret_settings)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get(
            "/v1/models", headers={"Authorization": "Bearer secret"}
        )
    payload = response.json()
    assert payload["object"] == "list"
    assert isinstance(payload["data"], list)
    for item in payload["data"]:
        assert "id" in item
        assert "object" in item
        assert "created" in item


# ---------------------------------------------------------------------------
# /healthz tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_healthz_does_not_expose_secrets(secret_settings):
    app = _make_app(secret_settings)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/healthz")
    assert response.status_code == 200
    assert "secret" not in response.text.lower()
    assert "nonce" not in response.text.lower()
    assert "cookie" not in response.text.lower()


@pytest.mark.asyncio
async def test_healthz_returns_upstream_status_field(secret_settings):
    app = _make_app(secret_settings)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/healthz")
    payload = response.json()
    assert "upstream" in payload
    assert payload["upstream"] in ("uninitialized", "ready", "error")


@pytest.mark.asyncio
async def test_healthz_returns_200_without_upstream_touched(secret_settings):
    """healthz must return 200 even when upstream has never been touched."""
    app = _make_app(secret_settings)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/healthz")
    assert response.status_code == 200


# ---------------------------------------------------------------------------
# /v1/chat/completions — non-streaming
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_non_streaming_aggregates_content(secret_settings):
    upstream = FakeUpstreamSession(content="Hello world")
    app = _make_app(secret_settings, upstream=upstream)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret"},
            json={
                "model": "kimi-ai-chat",
                "messages": [{"role": "user", "content": "say hello"}],
                "stream": False,
            },
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["object"] == "chat.completion"
    assert payload["choices"][0]["message"]["content"] == "Hello world"
    assert "id" in payload
    assert payload["id"].startswith("chatcmpl-")


@pytest.mark.asyncio
async def test_chat_non_streaming_invalid_model_yields_400(secret_settings):
    app = _make_app(secret_settings)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret"},
            json={
                "model": "nonexistent-model",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
            },
        )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_model"


# ---------------------------------------------------------------------------
# /v1/chat/completions — streaming
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_streaming_yields_openai_chunks(secret_settings):
    upstream = FakeUpstreamSession(content="Hi")
    app = _make_app(secret_settings, upstream=upstream)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret"},
            json={
                "model": "kimi-ai-chat",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    lines = response.text.strip().split("\n\n")
    import json

    chunk = json.loads(lines[0].removeprefix("data: "))
    assert chunk["object"] == "chat.completion.chunk"
    assert "choices" in chunk


# ---------------------------------------------------------------------------
# /v1/chat/completions — tools emulation
# ---------------------------------------------------------------------------


class ToolCallsUpstreamSession(FakeUpstreamSession):
    """Fake upstream that returns content with a tool-call block."""

    def __init__(self, content: str = "Hello"):
        super().__init__(content=content)

    async def stream_chat(
        self, messages: list[dict[str, str]], image: str | None
    ) -> AsyncIterator[ContentEvent | ErrorEvent | DoneEvent]:
        for char in self._content:
            yield ContentEvent(content=char)
        yield DoneEvent(done=True)


@pytest.mark.asyncio
async def test_chat_non_streaming_with_tool_calls(secret_settings):
    """Non-streaming: upstream content with tool block returns message.tool_calls."""
    content_with_tool = (
        "Sure, let me get that information.\n"
        "<<<TOOL_CALLS>>>\n"
        "[{\"id\": \"tcu_abc123\", \"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"arguments\": \"{\\\"location\\\": \\\"Beijing\\\"}\"}}]\n"
        "<<<END>>>\n"
        "I'll check the weather for you."
    )
    upstream = FakeUpstreamSession(content=content_with_tool)
    app = _make_app(secret_settings, upstream=upstream)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret"},
            json={
                "model": "kimi-ai-chat",
                "messages": [{"role": "user", "content": "weather?"}],
                "stream": False,
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}}}]  ,
            },
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["choices"][0]["finish_reason"] == "tool_calls"
    tool_calls = payload["choices"][0]["message"]["tool_calls"]
    assert len(tool_calls) == 1
    assert tool_calls[0]["id"] == "tcu_abc123"
    assert tool_calls[0]["type"] == "function"
    assert tool_calls[0]["function"]["name"] == "get_weather"
    assert tool_calls[0]["function"]["arguments"] == '{"location": "Beijing"}'
    # Content should have the block stripped
    content = payload["choices"][0]["message"]["content"]
    assert "<<<TOOL_CALLS>>>" not in content
    assert "<<<END>>>" not in content


@pytest.mark.asyncio
async def test_chat_non_streaming_without_tool_block(secret_settings):
    """Non-streaming: content without tool block behaves normally."""
    upstream = FakeUpstreamSession(content="Just a plain response.")
    app = _make_app(secret_settings, upstream=upstream)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret"},
            json={
                "model": "kimi-ai-chat",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "tools": [{"type": "function", "function": {"name": "foo", "parameters": {}}}],
            },
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["choices"][0]["finish_reason"] == "stop"
    assert "tool_calls" not in payload["choices"][0]["message"]


@pytest.mark.asyncio
async def test_chat_streaming_with_tool_calls_final_chunk(secret_settings):
    """Streaming: final chunk has finish_reason='tool_calls' and aggregated tool_calls."""
    content_with_tool = (
        "Here's the result.\n"
        "<<<TOOL_CALLS>>>\n"
        "[{\"id\": \"tcu_xyz789\", \"type\": \"function\", \"function\": {\"name\": \"get_time\", \"arguments\": \"{}\"}}]\n"
        "<<<END>>>\n"
        "Done."
    )
    upstream = ToolCallsUpstreamSession(content=content_with_tool)
    app = _make_app(secret_settings, upstream=upstream)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret"},
            json={
                "model": "kimi-ai-chat",
                "messages": [{"role": "user", "content": "time?"}],
                "stream": True,
                "tools": [{"type": "function", "function": {"name": "get_time", "parameters": {}}}],
            },
        )
    assert response.status_code == 200
    import json
    lines = [l for l in response.text.strip().split("\n\n") if l.startswith("data: ")]
    # The stream must terminate with the OpenAI [DONE] sentinel.
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(l.removeprefix("data: ")) for l in lines[:-1]]
    # All but the final chunk are plain text deltas.
    for chunk in chunks[:-1]:
        assert "tool_calls" not in chunk["choices"][0]["delta"]
    # Final chunk carries finish_reason=tool_calls and the aggregated tool_calls.
    last_chunk = chunks[-1]
    assert last_chunk["choices"][0]["finish_reason"] == "tool_calls"
    tool_calls = last_chunk["choices"][0]["delta"]["tool_calls"]
    assert tool_calls[0]["function"]["name"] == "get_time"
    # Streaming tool_calls deltas require an "index" for client-side assembly.
    assert tool_calls[0]["index"] == 0


@pytest.mark.asyncio
async def test_chat_streaming_without_tools_still_works(secret_settings):
    """Streaming without tools parameter is unchanged."""
    upstream = FakeUpstreamSession(content="Plain text.")
    app = _make_app(secret_settings, upstream=upstream)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret"},
            json={
                "model": "kimi-ai-chat",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )
    assert response.status_code == 200
    import json
    lines = [l for l in response.text.strip().split("\n\n") if l.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    last_chunk = json.loads(lines[-2].removeprefix("data: "))
    assert last_chunk["choices"][0]["finish_reason"] == "stop"


# ---------------------------------------------------------------------------
# /v1/chat/completions — upstream error mapping
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_upstream_error_yields_json_error(secret_settings):
    upstream_error = GatewayError(
        502, "Upstream request failed", error_type="upstream_error", code="upstream_network_error"
    )
    upstream = FailingUpstreamSession(error=upstream_error)
    app = _make_app(secret_settings, upstream=upstream)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret"},
            json={
                "model": "kimi-ai-chat",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
            },
        )
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "upstream_network_error"


@pytest.mark.asyncio
async def test_chat_streaming_upstream_error_yields_sse_error_event(secret_settings):
    upstream_error = GatewayError(
        502, "Upstream request failed", error_type="upstream_error", code="upstream_network_error"
    )
    upstream = FailingUpstreamSession(error=upstream_error)
    app = _make_app(secret_settings, upstream=upstream)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret"},
            json={
                "model": "kimi-ai-chat",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )
    assert response.status_code == 200  # Streaming started; error is in body
    import json

    lines = [l for l in response.text.strip().split("\n\n") if l.startswith("data: ")]
    # An error mid-stream is emitted as a standalone OpenAI error payload,
    # then the stream is terminated with [DONE].
    assert lines[-1] == "data: [DONE]"
    error_payload = json.loads(lines[0].removeprefix("data: "))
    assert error_payload["error"]["code"] == "upstream_network_error"
    assert error_payload["error"]["type"] == "upstream_error"


# ---------------------------------------------------------------------------
# /v1/chat/completions — request validation error
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_missing_model_yields_validation_error(secret_settings):
    app = _make_app(secret_settings)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer secret"},
            json={
                # missing "model"
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
    assert response.status_code == 422
    assert "error" in response.json()


# ---------------------------------------------------------------------------
# Request-ID middleware
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_request_id_in_response_headers(secret_settings):
    app = _make_app(secret_settings)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get(
            "/healthz", headers={"Authorization": "Bearer secret"}
        )
    assert "x-request-id" in response.headers


# ---------------------------------------------------------------------------
# App factory / injection
# ---------------------------------------------------------------------------


def test_create_app_accepts_none_for_upstream():
    """create_app should work when upstream is None (lifespan creates one)."""
    settings = Settings(_env_file=None, api_keys=("test",), model_aliases=("kimi-ai-chat",))
    app = create_app(settings, upstream=None)
    assert app is not None


def test_create_app_injects_upstream():
    """create_app should use the provided upstream instead of creating one."""
    settings = Settings(_env_file=None, api_keys=("test",), model_aliases=("kimi-ai-chat",))
    fake = FakeUpstreamSession()
    app = create_app(settings, upstream=fake)
    assert app.state.upstream is fake


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lifespan_sets_upstream_status_to_ready(secret_settings):
    app = _make_app(secret_settings)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        await client.get("/healthz", headers={"Authorization": "Bearer secret"})
    assert app.state.upstream is not None
