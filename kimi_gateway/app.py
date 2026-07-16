"""FastAPI application factory, routes, lifespan, and exception handlers."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, AsyncIterator

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.responses import JSONResponse, Response, StreamingResponse

from .auth import require_api_key
from .config import Settings, get_settings
from .errors import GatewayError, openai_error_response
from .models import ChatCompletionRequest, ContentEvent, DoneEvent, ErrorEvent
from .protocol import (
    build_chunk,
    build_completion,
    format_sse,
    normalize_messages,
    parse_tool_calls,
)

if TYPE_CHECKING:
    from .upstream import UpstreamSession

logger = logging.getLogger(__name__)


def _model_record(model_id: str) -> dict:
    return {
        "id": model_id,
        "object": "model",
        "created": int(time.time()),
        "owned_by": "kimi-ai-chat",
    }


async def _collect_upstream_text(
    upstream: UpstreamSession,
    normalized_messages: list[dict[str, str]],
    image: str | None,
) -> str:
    parts: list[str] = []
    async for event in upstream.stream_chat(normalized_messages, image):
        if isinstance(event, ContentEvent):
            parts.append(event.content)
        elif isinstance(event, DoneEvent):
            break
        elif isinstance(event, ErrorEvent):
            raise GatewayError(
                502,
                event.message or "Upstream error",
                error_type=event.error_type or "upstream_error",
                code=getattr(event, "code", None) or event.error_type,
            )
    return "".join(parts)


async def _stream_openai_chunks(
    upstream: UpstreamSession,
    normalized_messages: list[dict[str, str]],
    image: str | None,
    model: str,
    request_id: str,
    created: int,
) -> AsyncIterator[str]:
    accumulated = ""
    try:
        async for event in upstream.stream_chat(normalized_messages, image):
            if isinstance(event, ContentEvent):
                accumulated += event.content
                chunk = build_chunk(
                    model=model,
                    request_id=request_id,
                    created=created,
                    delta={"content": event.content},
                    finish_reason=None,
                )
                yield format_sse(chunk)
            elif isinstance(event, DoneEvent):
                # Post-parse accumulated content for tool-call block
                parsed = parse_tool_calls(accumulated)
                if parsed is None:
                    # Malformed JSON in tool block
                    error_data = {
                        "error": {
                            "message": "Malformed tool-call JSON",
                            "type": "upstream_protocol_error",
                            "code": "upstream_protocol_error",
                        }
                    }
                    yield format_sse(error_data)
                    return
                clean_content, tool_calls = parsed
                if tool_calls:
                    # Emit final chunk with tool_calls
                    chunk = build_chunk(
                        model=model,
                        request_id=request_id,
                        created=created,
                        delta={"content": clean_content, "tool_calls": tool_calls},
                        finish_reason="tool_calls",
                    )
                else:
                    # Normal stop
                    chunk = build_chunk(
                        model=model,
                        request_id=request_id,
                        created=created,
                        delta={},
                        finish_reason="stop",
                    )
                yield format_sse(chunk)
                return
            elif isinstance(event, ErrorEvent):
                error_code = getattr(event, "code", None) or event.error_type or "upstream_error"
                error_chunk = build_chunk(
                    model=model,
                    request_id=request_id,
                    created=created,
                    delta={
                        "content": f"[upstream error: {event.message}]",
                        "error": {"message": event.message, "type": event.error_type, "code": error_code},
                    },
                    finish_reason="error",
                )
                yield format_sse(error_chunk)
                return
    except GatewayError as exc:
        error_data = {
            "error": {
                "message": exc.message,
                "type": exc.error_type or "upstream_error",
                "code": exc.code,
            }
        }
        yield format_sse(error_data)
        return


class _PlaceholderUpstream:
    """Temporary stand-in until the lifespan initializes the real one."""

    def status(self) -> str:
        return "uninitialized"

    async def ensure_ready(self) -> None:
        pass

    async def stream_chat(self, messages, image):
        return
        yield  # type: ignore[unreachable]

    async def close(self) -> None:
        pass


def create_app(
    settings: Settings | None = None,
    upstream: UpstreamSession | None = None,
) -> FastAPI:
    if settings is None:
        settings = get_settings()

    _injected_upstream = upstream
    _owns_upstream = upstream is None

    @asynccontextmanager
    async def scoped_lifespan(app: FastAPI):
        actual_upstream = _injected_upstream
        if actual_upstream is None:
            from .upstream import UpstreamSession
            actual_upstream = UpstreamSession(settings)
        app.state.upstream = actual_upstream
        try:
            yield
        finally:
            if _owns_upstream:
                await actual_upstream.close()

    app = FastAPI(
        title="Kimi AI Chat2API",
        lifespan=scoped_lifespan,
    )

    app.state.settings = settings
    if upstream is not None:
        app.state.upstream = upstream
    else:
        app.state.upstream = _PlaceholderUpstream()

    @app.exception_handler(GatewayError)
    async def gateway_error_handler(request: Request, error: GatewayError) -> JSONResponse:
        return openai_error_response(error)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, error: RequestValidationError
    ) -> JSONResponse:
        first_error = error.errors()[0] if error.errors() else {"msg": "validation error"}
        message = first_error.get("msg", "validation error")
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": message,
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "validation_error",
                }
            },
        )

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or f"req-{id(request)}"
        start_time = time.monotonic()
        response = await call_next(request)
        duration_ms = (time.monotonic() - start_time) * 1000
        logger.info(
            "%s %s %s %.1fms x-request-id=%s",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request_id,
        )
        response.headers["x-request-id"] = request_id
        return response

    @app.get("/healthz")
    async def healthz() -> dict:
        upstream_: UpstreamSession = app.state.upstream  # type: ignore[assignment]
        return {
            "status": "ok",
            "upstream": upstream_.status(),
        }

    @app.get("/v1/models")
    async def models(_: str = Depends(require_api_key)) -> dict:
        settings_: Settings = app.state.settings  # type: ignore[assignment]
        return {
            "object": "list",
            "data": [_model_record(alias) for alias in settings_.model_aliases],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: ChatCompletionRequest,
        _: str = Depends(require_api_key),
    ) -> Response:
        settings_: Settings = app.state.settings  # type: ignore[assignment]
        upstream_: UpstreamSession = app.state.upstream  # type: ignore[assignment]

        if request.model not in settings_.model_aliases:
            raise GatewayError(
                400,
                f"Invalid model '{request.model}'",
                param="model",
                code="invalid_model",
            )

        normalized = normalize_messages(request, settings_)

        request_id = f"chatcmpl-{id(request):x}"
        created = int(time.time())

        if not request.stream:
            content = await _collect_upstream_text(
                upstream_, normalized.messages, normalized.image
            )
            # Post-parse content for tool-call block
            parsed = parse_tool_calls(content)
            if parsed is None:
                raise GatewayError(
                    502,
                    "Malformed tool-call JSON",
                    error_type="upstream_protocol_error",
                    code="upstream_protocol_error",
                )
            clean_content, tool_calls = parsed
            return JSONResponse(
                status_code=200,
                content=build_completion(
                    request.model, clean_content, request_id, created, tool_calls
                ),
            )

        return StreamingResponse(
            _stream_openai_chunks(
                upstream_,
                normalized.messages,
                normalized.image,
                request.model,
                request_id,
                created,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    return app
