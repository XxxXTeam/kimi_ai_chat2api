# kimi-ai.chat OpenAI Gateway Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python 3.13 FastAPI gateway that authenticates OpenAI-compatible clients, refreshes the public kimi-ai.chat page nonce automatically, and translates `/v1/chat/completions` text/image requests and SSE responses.

**Architecture:** Keep a thin `main.py` launcher around a focused `kimi_gateway` package. `Settings` owns `.env` parsing, `UpstreamSession` owns the single low-concurrency HTTP session and nonce refresh, `protocol` owns OpenAI/upstream conversion and SSE parsing, and `app` owns HTTP routing and lifecycle. The upstream adapter uses `httpx.AsyncClient` directly; it does not use browser automation, session pools, IP rotation, or limit bypassing.

**Tech Stack:** Python 3.13, FastAPI, Uvicorn, Pydantic v2, pydantic-settings, httpx, pytest, pytest-asyncio, AnyIO, uv (existing project workflow).

## Global Constraints

- Keep `requires-python = ">=3.13"`.
- Use the public page protocol only: GET `https://kimi-ai.chat/chat/`, parse `KAC_CONFIG`, then POST `admin-ajax.php?action=kac_chat_stream`.
- Preserve an `httpx.AsyncClient` Cookie jar, but never accept or reuse third-party account Authorization credentials from the HAR.
- Default to one upstream concurrent request with `UPSTREAM_MAX_CONCURRENT=1`.
- Refresh the page nonce on first use, TTL expiry, 401/403, or an explicit nonce error; retry the original request at most once after refresh.
- Do not log API keys, Cookie headers, nonce values, Authorization headers, message text, or image data URLs.
- Expose only `GET /v1/models`, `POST /v1/chat/completions`, and `GET /healthz`.
- Reject tools/function calling, audio, video, remote image fetching, and unmappable input with an OpenAI-style 400 error; do not emulate tools through prompts.
- Do not commit the supplied HAR file or any real `.env`; commits are omitted unless the user explicitly authorizes them.
- Use mock HTTP transports for automated tests; live upstream calls are manual smoke tests only.

---

## File Map

Create the following focused files:

- `kimi_gateway/__init__.py` — package marker and public version.
- `kimi_gateway/config.py` — `Settings`, comma-separated key/model parsing, secure startup validation.
- `kimi_gateway/errors.py` — `GatewayError`, upstream error categories, OpenAI error payload helpers.
- `kimi_gateway/auth.py` — API key extraction and constant-time validation dependency.
- `kimi_gateway/models.py` — OpenAI request/response Pydantic models and content-part types.
- `kimi_gateway/protocol.py` — message/image normalization, upstream SSE parsing, OpenAI response/chunk serialization.
- `kimi_gateway/upstream.py` — page config parser and single-session nonce-refreshing HTTP adapter.
- `kimi_gateway/app.py` — `create_app()` factory, lifespan, routes, exception handlers, request IDs.
- `main.py` — thin Uvicorn launcher that imports the app factory; replace the scaffold print function.
- `tests/conftest.py` — deterministic settings and reusable mock upstream fixtures.
- `tests/test_config.py` — settings parsing and startup validation.
- `tests/test_auth.py` — API key header and comparison behavior.
- `tests/test_protocol.py` — message/image conversion and SSE parsing/serialization.
- `tests/test_upstream.py` — KAC config parsing, refresh, retry, limits, and mock transport streaming.
- `tests/test_app.py` — ASGI endpoint and error behavior.
- `.env.example` — safe configuration template with a non-working example key.
- `README.md` — install/run/use instructions, examples, limitations, and privacy warning.
- `pyproject.toml` — runtime/test dependencies and pytest configuration.
- `.gitignore` — add `.env`, `.env.*` exceptions for `.env.example`, and test/cache files if missing.

---

### Task 1: Add dependency and configuration scaffolding

**Files:**
- Modify: `pyproject.toml`
- Modify: `.gitignore`
- Create: `kimi_gateway/__init__.py`
- Create: `kimi_gateway/config.py`
- Create: `.env.example`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces `Settings`, `get_settings()`, `parse_csv(value: str) -> tuple[str, ...]`, and `Settings.validate_runtime()` for later app/bootstrap code.
- `Settings` fields must include `host`, `port`, `log_level`, `api_keys`, `default_model`, `model_aliases`, `upstream_page_url`, `upstream_ajax_url`, `upstream_timeout_seconds`, `upstream_refresh_seconds`, `upstream_max_concurrent`, `upstream_max_message_length`, `upstream_max_conversation`, `enable_images`, `trust_proxy_headers`, and `cors_origins`.

- [ ] **Step 1: Add failing settings tests**

```python
# tests/test_config.py
import pytest
from pydantic import ValidationError
from kimi_gateway.config import Settings, parse_csv


def test_parse_csv_strips_empty_items():
    assert parse_csv(" one, two,,one ") == ("one", "two", "one")


def test_settings_loads_multiple_keys_and_models(monkeypatch):
    monkeypatch.setenv("API_KEYS", "alpha,beta")
    monkeypatch.setenv("MODEL_ALIASES", "kimi-ai-chat,alias")
    settings = Settings(_env_file=None)
    assert settings.api_keys == ("alpha", "beta")
    assert settings.model_aliases == ("kimi-ai-chat", "alias")


def test_default_placeholder_key_is_rejected():
    settings = Settings(_env_file=None, api_keys=("change-me",))
    with pytest.raises(ValueError, match="API_KEYS"):
        settings.validate_runtime()


def test_invalid_concurrency_is_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_keys=("real-key",), upstream_max_concurrent=0)
```

- [ ] **Step 2: Run the focused tests and verify they fail**

Run: `uv run pytest tests/test_config.py -q`

Expected: FAIL because `kimi_gateway.config` and `Settings` do not exist.

- [ ] **Step 3: Add runtime dependencies and settings implementation**

Use Pydantic Settings `env_file` loading and `NoDecode`/a before-validator for comma-separated fields so `API_KEYS=alpha,beta` is not treated as JSON:

```toml
# pyproject.toml
[project]
name = "kimi-ai-chat2api"
version = "0.1.0"
description = "OpenAI-compatible gateway for the kimi-ai.chat public demo"
readme = "README.md"
requires-python = ">=3.13"
dependencies = [
  "fastapi>=0.128,<1",
  "httpx>=0.28,<1",
  "pydantic-settings>=2.7,<3",
  "python-dotenv>=1.0,<2",
  "uvicorn[standard]>=0.35,<1",
]

[dependency-groups]
dev = [
  "anyio>=4.8,<5",
  "pytest>=8.3,<9",
  "pytest-asyncio>=0.25,<1",
]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

```python
# kimi_gateway/config.py
from functools import lru_cache
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_PLACEHOLDER_KEYS = {"", "change-me", "changeme", "your-api-key"}


def parse_csv(value: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(item.strip() for item in value.split(",") if item.strip())
    return tuple(item.strip() for item in value if item.strip())


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"
    api_keys: Annotated[tuple[str, ...], NoDecode] = ("change-me",)
    default_model: str = "kimi-ai-chat"
    model_aliases: Annotated[tuple[str, ...], NoDecode] = ("kimi-ai-chat",)
    upstream_page_url: str = "https://kimi-ai.chat/chat/"
    upstream_ajax_url: str = ""
    upstream_timeout_seconds: float = Field(default=60.0, gt=0)
    upstream_refresh_seconds: float = Field(default=900.0, gt=0)
    upstream_max_concurrent: int = Field(default=1, ge=1)
    upstream_max_message_length: int = Field(default=4000, ge=1)
    upstream_max_conversation: int = Field(default=30, ge=1)
    enable_images: bool = True
    trust_proxy_headers: bool = False
    cors_origins: Annotated[tuple[str, ...], NoDecode] = ()

    @field_validator("api_keys", "model_aliases", "cors_origins", mode="before")
    @classmethod
    def parse_csv_fields(cls, value: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
        return parse_csv(value)

    def validate_runtime(self) -> None:
        if not self.api_keys or any(key.casefold() in _PLACEHOLDER_KEYS for key in self.api_keys):
            raise ValueError("API_KEYS must contain at least one non-placeholder key")
        if self.default_model not in self.model_aliases:
            raise ValueError("DEFAULT_MODEL must be included in MODEL_ALIASES")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.validate_runtime()
    return settings
```

Add `.env` and `.env.*` to `.gitignore`, then add `.env.example` with `API_KEYS=replace-with-a-long-random-key` and all exact fields from the approved spec. The example must not be accepted as a real runtime key.

- [ ] **Step 4: Run the focused tests and verify they pass**

Run: `uv run pytest tests/test_config.py -q`

Expected: PASS with four tests.

---

### Task 2: Implement API authentication and OpenAI error primitives

**Files:**
- Create: `kimi_gateway/errors.py`
- Create: `kimi_gateway/auth.py`
- Test: `tests/test_auth.py`

**Interfaces:**
- `GatewayError(status_code: int, message: str, error_type: str = "invalid_request_error", param: str | None = None, code: str | None = None, retry_after: int | None = None)`.
- `openai_error_response(error: GatewayError) -> JSONResponse`.
- `extract_api_key(authorization: str | None, x_api_key: str | None) -> str | None`.
- `validate_api_key(candidate: str | None, configured: tuple[str, ...]) -> None`, raising `GatewayError(401, ...)` on failure.
- `require_api_key(request: Request, settings: Settings = Depends(get_settings)) -> str` as a FastAPI dependency.

- [ ] **Step 1: Write failing auth/error tests**

```python
# tests/test_auth.py
import pytest
from kimi_gateway.auth import extract_api_key, validate_api_key
from kimi_gateway.errors import GatewayError


def test_extracts_bearer_token():
    assert extract_api_key("Bearer alpha", None) == "alpha"


def test_x_api_key_is_supported_when_authorization_is_missing():
    assert extract_api_key(None, "beta") == "beta"

@pytest.mark.parametrize("value", [None, "", "Basic alpha", "Bearer"])
def test_invalid_authorization_has_no_candidate(value):
    assert extract_api_key(value, None) is None


def test_validates_multiple_keys():
    validate_api_key("beta", ("alpha", "beta"))


def test_invalid_key_raises_openai_error():
    with pytest.raises(GatewayError) as exc:
        validate_api_key("wrong", ("alpha",))
    assert exc.value.status_code == 401
    assert exc.value.code == "invalid_api_key"
```

- [ ] **Step 2: Run the focused tests to verify failure**

Run: `uv run pytest tests/test_auth.py -q`

Expected: FAIL because the auth and errors modules do not exist.

- [ ] **Step 3: Implement constant-time auth and error JSON**

```python
# kimi_gateway/errors.py
from fastapi.responses import JSONResponse


class GatewayError(Exception):
    def __init__(self, status_code: int, message: str, error_type: str = "invalid_request_error", param: str | None = None, code: str | None = None, retry_after: int | None = None):
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.param = param
        self.code = code
        self.retry_after = retry_after
        super().__init__(message)

    def payload(self) -> dict:
        error = {"message": self.message, "type": self.error_type}
        if self.param is not None:
            error["param"] = self.param
        if self.code is not None:
            error["code"] = self.code
        return {"error": error}


def openai_error_response(error: GatewayError) -> JSONResponse:
    headers = {"Retry-After": str(error.retry_after)} if error.retry_after is not None else None
    return JSONResponse(status_code=error.status_code, content=error.payload(), headers=headers)
```

```python
# kimi_gateway/auth.py
import secrets
from fastapi import Depends, Request
from .config import Settings, get_settings
from .errors import GatewayError


def extract_api_key(authorization: str | None, x_api_key: str | None) -> str | None:
    if authorization:
        scheme, _, value = authorization.partition(" ")
        if scheme.casefold() == "bearer" and value.strip():
            return value.strip()
    return x_api_key.strip() if x_api_key and x_api_key.strip() else None


def validate_api_key(candidate: str | None, configured: tuple[str, ...]) -> None:
    if candidate is None or not any(secrets.compare_digest(candidate, expected) for expected in configured):
        raise GatewayError(401, "Invalid authentication credentials", code="invalid_api_key")


async def require_api_key(request: Request, settings: Settings = Depends(get_settings)) -> str:
    candidate = extract_api_key(request.headers.get("authorization"), request.headers.get("x-api-key"))
    validate_api_key(candidate, settings.api_keys)
    return candidate  # type: ignore[return-value]
```

- [ ] **Step 4: Run auth tests**

Run: `uv run pytest tests/test_auth.py -q`

Expected: PASS with all authentication tests.

---

### Task 3: Add OpenAI models, content normalization, and SSE protocol conversion

**Files:**
- Create: `kimi_gateway/models.py`
- Create: `kimi_gateway/protocol.py`
- Test: `tests/test_protocol.py`

**Interfaces:**
- `ChatCompletionRequest` with `model`, `messages`, `stream`, optional sampling fields, explicit optional `tools`/`tool_choice` fields, and `extra="allow"` so unsupported fields can be detected explicitly.
- `ContentEvent(content: str)`, `ErrorEvent(message: str, error_type: str | None, retry_after: int | None)`, and `DoneEvent(done: bool)` as frozen dataclasses.
- `NormalizedMessages(messages: list[dict[str, str]], image: str | None)`.
- `normalize_messages(request: ChatCompletionRequest, settings: Settings) -> NormalizedMessages`.
- `parse_upstream_sse(lines: AsyncIterable[str]) -> AsyncIterator[ContentEvent | ErrorEvent | DoneEvent]`.
- `build_completion(model: str, content: str, request_id: str, created: int) -> dict`.
- `build_chunk(model: str, request_id: str, created: int, delta: dict, finish_reason: str | None) -> dict`.
- `format_sse(data: dict | str) -> str`.

- [ ] **Step 1: Write failing protocol tests**

```python
# tests/test_protocol.py
import pytest
from kimi_gateway.config import Settings
from kimi_gateway.models import ChatCompletionRequest
from kimi_gateway.protocol import normalize_messages, parse_upstream_sse


def test_normalizes_text_messages():
    request = ChatCompletionRequest(model="kimi-ai-chat", messages=[
        {"role": "system", "content": "Be concise"},
        {"role": "user", "content": "Hello"},
    ])
    result = normalize_messages(request, Settings(_env_file=None, api_keys=("real",)))
    assert result.messages[-1] == {"role": "user", "content": "Hello"}
    assert result.image is None


def test_extracts_one_image_data_url():
    request = ChatCompletionRequest(model="kimi-ai-chat", messages=[
        {"role": "user", "content": [
            {"type": "text", "text": "Describe it"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
        ]},
    ])
    result = normalize_messages(request, Settings(_env_file=None, api_keys=("real",)))
    assert result.image == "data:image/png;base64,abc"


@pytest.mark.asyncio
async def test_parses_unicode_sse_content_and_done():
    async def lines():
        for line in ["data: {\"content\":\"你好\"}", "", "data: [DONE]", ""]:
            yield line
    events = [event async for event in parse_upstream_sse(lines())]
    assert events[0].content == "你好"
    assert events[-1].done is True


def test_tools_are_rejected():
    request = ChatCompletionRequest(model="kimi-ai-chat", messages=[{"role": "user", "content": "x"}], tools=[])
    with pytest.raises(Exception, match="unsupported"):
        normalize_messages(request, Settings(_env_file=None, api_keys=("real",)))
```

- [ ] **Step 2: Run protocol tests to verify failure**

Run: `uv run pytest tests/test_protocol.py -q`

Expected: FAIL because request models and conversion functions do not exist.

- [ ] **Step 3: Implement strict message/content models and protocol conversion**

Use Pydantic models that accept string content or a list of text/image parts. Reject remote images, more than one image, disabled images, empty messages, invalid roles, and configured length/conversation violations with `GatewayError(400, ..., param="messages")`. Detect `tools`, `tool_choice`, audio, and video from the request model's extra fields before sending upstream.

The SSE parser must ignore comments and blank lines, parse `data:` JSON, yield a typed content event for `content`, yield an error event for upstream `{ "error": ... }`, and yield a done event for `[DONE]`. Decode lines as text supplied by `httpx.Response.aiter_lines()` so UTF-8 boundaries remain handled by HTTPX.

```python
# kimi_gateway/protocol.py (core shape)
from collections.abc import AsyncIterable, AsyncIterator
import json

async def parse_upstream_sse(lines: AsyncIterable[str]) -> AsyncIterator[ContentEvent | ErrorEvent | DoneEvent]:
    async for line in lines:
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        raw = line[5:].strip()
        if raw == "[DONE]":
            yield DoneEvent(done=True)
            return
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise GatewayError(502, "Invalid SSE payload from upstream", error_type="upstream_error", code="invalid_upstream_sse") from exc
        if obj.get("error"):
            yield ErrorEvent(message=str(obj["error"]), error_type=obj.get("type"), retry_after=obj.get("retryAfter"))
            return
        if "content" in obj:
            yield ContentEvent(content=str(obj["content"]))
```

- [ ] **Step 4: Run protocol tests**

Run: `uv run pytest tests/test_protocol.py -q`

Expected: PASS, including Unicode, image, unsupported field, length, and SSE cases.

---

### Task 4: Implement the nonce-refreshing upstream HTTP adapter

**Files:**
- Create: `kimi_gateway/upstream.py`
- Modify: `kimi_gateway/errors.py` if upstream error subclasses are useful
- Test: `tests/test_upstream.py`
- Test: `tests/conftest.py`

**Interfaces:**
- `PageConfig(ajax_url: str, nonce: str, max_length: int | None, max_conversation: int | None)`.
- `parse_kac_config(html: str, page_url: str) -> PageConfig`.
- `UpstreamSession(settings: Settings, client: httpx.AsyncClient | None = None)`.
- `await UpstreamSession.ensure_ready() -> PageConfig`.
- `UpstreamSession.stream_chat(messages: list[dict[str, str]], image: str | None) -> AsyncIterator[ContentEvent | ErrorEvent | DoneEvent]`.
- `await UpstreamSession.close() -> None`.
- `UpstreamSession.status() -> str` returning only `uninitialized`, `ready`, or `error`.

- [ ] **Step 1: Add mock transport fixtures and failing adapter tests**

```python
# tests/conftest.py
import httpx
import pytest
from kimi_gateway.config import Settings

@pytest.fixture
def test_settings():
    return Settings(_env_file=None, api_keys=("real-test-key",), upstream_refresh_seconds=900)

@pytest.fixture
def page_html():
    return '''<script>var KAC_CONFIG = {"ajaxUrl":"https://kimi-ai.chat/wp-admin/admin-ajax.php","nonce":"test-nonce","maxLength":"4000","maxConversation":"30"};</script>'''

@pytest.fixture
def async_client_factory():
    def factory(handler):
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return factory
```

```python
# tests/test_upstream.py
import httpx
import pytest
from kimi_gateway.upstream import UpstreamSession, parse_kac_config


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
```

- [ ] **Step 2: Run adapter tests to verify failure**

Run: `uv run pytest tests/test_upstream.py -q`

Expected: FAIL because `parse_kac_config` and `UpstreamSession` do not exist.

- [ ] **Step 3: Implement page parsing and session lifecycle**

Parse the exact `var KAC_CONFIG = {...};` assignment with a bounded regex and `json.loads`; reject missing/invalid/non-string nonce with `GatewayError(502, ..., code="invalid_upstream_page")`. Resolve a relative ajax URL against the page URL. Never include the parsed nonce in exception messages.

`ensure_ready()` must be protected by an `asyncio.Lock`, check the TTL using a monotonic clock, GET the page with a configured timeout, call `response.raise_for_status()`, parse config, and set status to `ready` only after successful parsing. `stream_chat()` must acquire the semaphore, call `ensure_ready()`, POST JSON with `Content-Type: application/json`, `Origin` and `Referer` based on the page URL, and use `client.stream()` plus `response.aiter_lines()`.

On 401/403 or an upstream JSON/SSE error classified as nonce-invalid, clear the nonce, refresh under the lock, and retry once. Convert a limit response to `GatewayError(429, ..., error_type="rate_limit_error", code="upstream_limit", retry_after=...)`; convert timeout to 504 and network/protocol errors to 502. Release the semaphore in a `finally` block and close only clients owned by `UpstreamSession`.

- [ ] **Step 4: Add adapter edge-case tests and run them**

Add tests for missing KAC config, invalid JSON, relative ajax URL, 429 `Retry-After`, timeout mapping, no more than one retry, semaphore release after cancellation, and absence of nonce/cookie values from exception strings.

Run: `uv run pytest tests/test_upstream.py -q`

Expected: PASS for all upstream adapter tests.

---

### Task 5: Build the FastAPI app, routes, lifespan, and response mapping

**Files:**
- Create: `kimi_gateway/app.py`
- Modify: `main.py`
- Test: `tests/test_app.py`

**Interfaces:**
- `create_app(settings: Settings | None = None, upstream: UpstreamSession | None = None) -> FastAPI`.
- Route handlers use `require_api_key`, `normalize_messages`, `UpstreamSession.stream_chat`, `build_completion`, `build_chunk`, and `format_sse`.

- [ ] **Step 1: Write failing ASGI endpoint tests**

```python
# tests/test_app.py
import httpx
import pytest
from kimi_gateway.app import create_app
from kimi_gateway.config import Settings

@pytest.mark.asyncio
async def test_models_requires_api_key():
    app = create_app(Settings(_env_file=None, api_keys=("secret",)))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/v1/models")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"

@pytest.mark.asyncio
async def test_models_returns_aliases():
    settings = Settings(_env_file=None, api_keys=("secret",), model_aliases=("kimi-ai-chat", "alias"))
    app = create_app(settings)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/v1/models", headers={"Authorization": "Bearer secret"})
    assert response.status_code == 200
    assert {item["id"] for item in response.json()["data"]} == {"kimi-ai-chat", "alias"}

@pytest.mark.asyncio
async def test_healthz_does_not_expose_secrets():
    settings = Settings(_env_file=None, api_keys=("secret",))
    app = create_app(settings)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/healthz")
    assert response.status_code == 200
    assert "secret" not in response.text
    assert "nonce" not in response.text.lower()
```

Add a fake upstream object in the test module implementing `status()` and `stream_chat()` so chat tests never contact the network. Test non-streaming aggregation, streaming OpenAI chunks, invalid model, unsupported tools, and mapping of `GatewayError` to the exact OpenAI error payload.

- [ ] **Step 2: Run app tests to verify failure**

Run: `uv run pytest tests/test_app.py -q`

Expected: FAIL because `create_app` and routes do not exist.

- [ ] **Step 3: Implement app factory and lifespan**

Use FastAPI's `@asynccontextmanager` lifespan to create an `UpstreamSession` when one was not injected and close it on shutdown. Register exception handlers for `GatewayError` and `RequestValidationError`; convert validation errors to the same `{ "error": ... }` shape. Add a request ID middleware that generates an ID, adds it to response headers, and logs only method/path/status/duration/request ID.

Implement routes with these behaviors:

```python
# kimi_gateway/app.py (route shape)
@app.get("/v1/models")
async def models(_: str = Depends(require_api_key)) -> dict:
    return {"object": "list", "data": [model_record(model) for model in settings.model_aliases]}

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest, _: str = Depends(require_api_key)):
    normalized = normalize_messages(request, settings)
    request_id = f"chatcmpl-{uuid4().hex}"
    created = int(time.time())
    if not request.stream:
        content = await collect_upstream_text(upstream, normalized)
        return build_completion(request.model, content, request_id, created)
    return StreamingResponse(
        stream_openai_chunks(upstream, normalized, request.model, request_id, created),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
```

The actual implementation must pass settings/upstream through closures or `app.state`, preserving test injection. Before returning a streaming response, errors that occur while acquiring the upstream request should still become HTTP JSON errors. Once headers are sent, `stream_openai_chunks()` emits an SSE JSON error event and closes without emitting `[DONE]` on an upstream failure.

- [ ] **Step 4: Replace the scaffold launcher**

```python
# main.py
import uvicorn
from kimi_gateway.app import create_app

app = create_app()

if __name__ == "__main__":
    uvicorn.run("main:app", host=app.state.settings.host, port=app.state.settings.port, reload=False)
```

- [ ] **Step 5: Run app tests**

Run: `uv run pytest tests/test_app.py -q`

Expected: PASS for auth, models, healthz, non-streaming chat, streaming chat, validation, and upstream error mapping.

---

### Task 6: Complete project documentation and packaging checks

**Files:**
- Modify: `README.md`
- Modify: `pyproject.toml` if package metadata or CLI details need final alignment
- Modify: `.gitignore`
- Test: no new test file; run the complete suite and packaging checks

**Interfaces:**
- README must document exact environment names, startup command, endpoint paths, auth headers, curl examples, streaming behavior, image limitations, unsupported tools, and the fact that the upstream is an unofficial demo.

- [ ] **Step 1: Write the README usage contract**

Include a setup section with:

```bash
uv sync --dev
copy .env.example .env
# Edit .env and replace API_KEYS with a long random value.
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```

Include non-streaming and streaming examples:

```bash
curl http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $GATEWAY_API_KEY"

curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $GATEWAY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"kimi-ai-chat","messages":[{"role":"user","content":"你好"}],"stream":true}'
```

Document that model and sampling fields are compatibility fields, token usage is unavailable, only one image data URL is supported, tools/function calling are rejected, the gateway refreshes the public page nonce, and sensitive data must not be sent to the unofficial site. Tell users not to place the supplied HAR in a repository.

- [ ] **Step 2: Run syntax, tests, and package checks**

Run: `uv run pytest -q`

Expected: all tests pass.

Run: `uv run python -m compileall kimi_gateway main.py`

Expected: exit code 0 with no syntax errors.

Run: `uv run python -c "from kimi_gateway.config import Settings; print(Settings(_env_file=None, api_keys=('real',)).default_model)"`

Expected: `kimi-ai-chat`.

- [ ] **Step 3: Verify the repository does not track secrets**

Run: `git status --short --ignored`

Expected: `.env` and the HAR are not staged/tracked; `.env.example` is visible as a safe source file. If an accidental secret is detected, delete it from the working tree and rotate it before any publication.

---

### Task 7: Run end-to-end verification before handoff

**Files:**
- No new source files; inspect `kimi_gateway/`, `tests/`, `.env.example`, `README.md`.

**Interfaces:**
- Verifies the complete `create_app()` flow with a mock upstream and then performs an optional real, non-sensitive smoke test only when network access is available.

- [ ] **Step 1: Exercise the mock-backed non-streaming flow**

Run a Python snippet or a dedicated test that creates an ASGI client, injects a fake upstream returning two content events and DONE, and asserts `choices[0].message.content` equals the concatenated content.

Run: `uv run pytest tests/test_app.py::test_chat_completion_non_streaming -q`

Expected: PASS and an OpenAI-shaped JSON response.

- [ ] **Step 2: Exercise the mock-backed streaming flow**

Run: `uv run pytest tests/test_app.py::test_chat_completion_streaming -q`

Expected: PASS; response content type is `text/event-stream`, chunks include the assistant role/content deltas, the final finish reason is `stop`, and the response ends with `data: [DONE]`.

- [ ] **Step 3: Exercise the actual local server**

Run: `uv run uvicorn main:app --host 127.0.0.1 --port 8000` in one terminal, then in another:

```bash
curl -fsS http://127.0.0.1:8000/healthz
curl -fsS http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $GATEWAY_API_KEY"
```

Expected: health JSON has no secrets and models returns configured aliases. Stop the server after verification.

- [ ] **Step 4: Run a controlled live upstream smoke test only with explicit access**

With a locally configured non-placeholder API key and a non-sensitive prompt, run one request against the gateway. Confirm that page bootstrap, nonce parsing, upstream SSE aggregation, and OpenAI conversion work. Do not use the HAR's Authorization header, do not send personal/confidential data, and do not repeat requests to bypass a limit.

- [ ] **Step 5: Record verification results**

Report the exact test command results, whether the live smoke test was run or skipped due to network/upstream availability, and any upstream limitation without claiming success if the real site was unavailable.

---

## Execution Order and Checkpoints

1. Task 1 establishes installable dependencies and safe configuration.
2. Task 2 establishes reusable authentication and error contracts.
3. Task 3 establishes deterministic conversion behavior before network code.
4. Task 4 implements and tests the upstream protocol in isolation.
5. Task 5 wires the tested units into FastAPI and replaces the scaffold.
6. Task 6 documents the public contract and checks packaging/secrets.
7. Task 7 drives the complete local and optional live flows.

Run the focused test command after each task, then run the complete suite before any user-facing completion report. Do not commit or push unless the user separately asks for it.

## Plan Self-Review

- **Spec coverage:** The plan covers page/nonce parsing, Cookie jar, single concurrency, one retry, OpenAI endpoints, `.env`, multi-key auth, image data URLs, tools rejection, SSE conversion, errors, healthz, tests, README, and live/manual verification.
- **Placeholder scan:** No implementation step relies on incomplete markers or unspecified behavior. The example key is intentionally non-working, and the plan explicitly rejects it at runtime.
- **Type consistency:** `Settings`, `GatewayError`, `ChatCompletionRequest`, `NormalizedMessages`, `parse_upstream_sse`, `UpstreamSession`, and `create_app` are introduced before later tasks consume them. The fake upstream test contract mirrors `status()` and `stream_chat()` used by the app.
- **Scope:** The plan remains one cohesive gateway subsystem; database key management, browser automation, official API access, and limit bypassing remain explicit non-goals.

Plan complete and saved to `docs/superpowers/plans/2026-07-15-kimi-ai-openai-gateway.md`.
