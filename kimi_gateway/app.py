"""FastAPI application factory, routes, lifespan, and exception handlers."""
from __future__ import annotations

import logging
import time
import uuid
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
    build_usage,
    build_usage_chunk,
    format_sse,
    normalize_messages,
    parse_tool_calls,
    prompt_text_from_messages,
    stream_tool_call_deltas,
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
    include_usage: bool = False,
) -> AsyncIterator[str]:
    accumulated = ""
    role_sent = False

    def _finalize(text: str) -> list[str]:
        """Build the terminating SSE frames for a completed stream.

        Returns the frames to emit: an optional tool-call/stop chunk, an
        optional usage chunk, and the ``[DONE]`` sentinel.
        """
        parsed = parse_tool_calls(text)
        if parsed is None:
            return [
                format_sse(
                    {
                        "error": {
                            "message": "Malformed tool-call JSON",
                            "type": "upstream_protocol_error",
                            "code": "upstream_protocol_error",
                        }
                    }
                ),
                format_sse("[DONE]"),
            ]
        clean_content, tool_calls = parsed
        if tool_calls:
            final = build_chunk(
                model=model,
                request_id=request_id,
                created=created,
                delta={"tool_calls": stream_tool_call_deltas(tool_calls)},
                finish_reason="tool_calls",
            )
        else:
            final = build_chunk(
                model=model,
                request_id=request_id,
                created=created,
                delta={},
                finish_reason="stop",
            )
        frames = [format_sse(final)]
        if include_usage:
            frames.append(
                format_sse(
                    build_usage_chunk(
                        model=model,
                        request_id=request_id,
                        created=created,
                        usage=build_usage(
                            prompt_text_from_messages(normalized_messages),
                            clean_content,
                        ),
                    )
                )
            )
        frames.append(format_sse("[DONE]"))
        return frames

    try:
        async for event in upstream.stream_chat(normalized_messages, image):
            if isinstance(event, ContentEvent):
                accumulated += event.content
                # OpenAI's first delta carries the assistant role; some SDKs
                # rely on it to open the message.
                delta: dict = {"content": event.content}
                if not role_sent:
                    delta = {"role": "assistant", "content": event.content}
                    role_sent = True
                chunk = build_chunk(
                    model=model,
                    request_id=request_id,
                    created=created,
                    delta=delta,
                    finish_reason=None,
                )
                yield format_sse(chunk)
            elif isinstance(event, DoneEvent):
                for frame in _finalize(accumulated):
                    yield frame
                return
            elif isinstance(event, ErrorEvent):
                error_code = getattr(event, "code", None) or event.error_type or "upstream_error"
                # Mid-stream errors are surfaced as a standalone error payload
                # followed by [DONE]; "error" is not a valid OpenAI
                # finish_reason, so the terminating chunk uses "stop".
                yield format_sse(
                    {
                        "error": {
                            "message": event.message,
                            "type": event.error_type or "upstream_error",
                            "code": error_code,
                        }
                    }
                )
                yield format_sse(
                    build_chunk(
                        model=model,
                        request_id=request_id,
                        created=created,
                        delta={},
                        finish_reason="stop",
                    )
                )
                yield format_sse("[DONE]")
                return
        # Upstream closed the connection without sending a [DONE] sentinel.
        # Terminate the OpenAI stream properly rather than leaving the client
        # waiting on a stream that never finishes.
        for frame in _finalize(accumulated):
            yield frame
    except GatewayError as exc:
        error_data = {
            "error": {
                "message": exc.message,
                "type": exc.error_type or "upstream_error",
                "code": exc.code,
            }
        }
        yield format_sse(error_data)
        yield format_sse("[DONE]")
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

    @app.get("/v1/models/{model_id:path}")
    async def retrieve_model(
        model_id: str, _: str = Depends(require_api_key)
    ) -> dict:
        settings_: Settings = app.state.settings  # type: ignore[assignment]
        if model_id not in settings_.model_aliases:
            raise GatewayError(
                404,
                f"The model '{model_id}' does not exist",
                error_type="invalid_request_error",
                param="model",
                code="model_not_found",
            )
        return _model_record(model_id)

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

        if request.n is not None and request.n != 1:
            raise GatewayError(
                400,
                "Only n=1 is supported.",
                param="n",
                code="unsupported_value",
            )

        normalized = normalize_messages(request, settings_)

        # id(request) is only unique among live objects; a recycled address
        # could repeat an id across requests, so use a random token.
        request_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        include_usage = False
        stream_options = request.stream_options
        if isinstance(stream_options, dict):
            include_usage = bool(stream_options.get("include_usage"))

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
                    request.model,
                    clean_content,
                    request_id,
                    created,
                    tool_calls,
                    usage=build_usage(
                        prompt_text_from_messages(normalized.messages), clean_content
                    ),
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
                include_usage,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    return app
