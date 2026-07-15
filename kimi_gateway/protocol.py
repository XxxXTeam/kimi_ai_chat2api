from __future__ import annotations

import json
from collections.abc import AsyncIterable, AsyncIterator

from .errors import GatewayError
from .models import (
    ChatCompletionRequest,
    ContentEvent,
    DoneEvent,
    ErrorEvent,
    NormalizedMessages,
)
from .config import Settings


def normalize_messages(request: ChatCompletionRequest, settings: Settings) -> NormalizedMessages:
    """Normalize OpenAI-style messages for upstream and extract image URL.

    - Rejects tools/tool_choice (not supported)
    - Rejects audio/video content types
    - Extracts at most one data:image URL
    - Validates message/role/content constraints
    """
    # Detect unsupported fields via extras
    request_dict = request.model_extra or {}
    if request.tools is not None or "tools" in request_dict:
        raise GatewayError(400, "The 'tools' parameter is unsupported.", param="tools")
    if request.tool_choice is not None or "tool_choice" in request_dict:
        raise GatewayError(400, "The 'tool_choice' parameter is not yet supported.", param="tool_choice")
    if "audio" in request_dict or "video" in request_dict:
        raise GatewayError(400, "Audio and video content are not supported.", param="content")

    normalized: list[dict[str, str]] = []
    image_url: str | None = None
    roles = {"system", "user", "assistant", "tool"}
    total_length = 0

    for i, msg in enumerate(request.messages):
        role = msg.get("role")
        content = msg.get("content", "")

        if not isinstance(role, str) or role not in roles:
            raise GatewayError(
                400,
                f"Invalid role '{role}' at message index {i}.",
                param="messages",
            )

        # Handle content that is a list of parts (text + image_url)
        if isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                part_type = part.get("type", "")
                if part_type == "text":
                    text_parts.append(str(part.get("text", "")))
                elif part_type == "image_url":
                    url = part.get("image_url", {}).get("url", "")
                    if url.startswith("data:"):
                        if image_url is not None:
                            raise GatewayError(
                                400,
                                "Only one image per message is supported.",
                                param="messages",
                            )
                        if not settings.enable_images:
                            raise GatewayError(
                                400,
                                "Images are not enabled.",
                                param="messages",
                            )
                        image_url = url
                    else:
                        raise GatewayError(
                            400,
                            "Remote image URLs are not supported. Use data:image URLs only.",
                            param="messages",
                        )
                elif part_type in ("audio", "video", "input_audio", "video_url"):
                    raise GatewayError(
                        400,
                        f"Content part of type '{part_type}' is not supported.",
                        param="messages",
                    )
            content = "".join(text_parts)

        if not isinstance(content, str):
            content = str(content) if content else ""

        content = content.strip()
        if not content:
            raise GatewayError(
                400,
                f"Empty content for '{role}' message at index {i}.",
                param="messages",
            )

        total_length += len(content)
        if total_length > settings.upstream_max_message_length:
            raise GatewayError(
                400,
                f"Total message content exceeds {settings.upstream_max_message_length} characters.",
                param="messages",
            )

        normalized.append({"role": role, "content": content})

    if len(normalized) > settings.upstream_max_conversation:
        raise GatewayError(
            400,
            f"Conversation exceeds configured max of {settings.upstream_max_conversation} messages.",
            param="messages",
        )

    return NormalizedMessages(messages=normalized, image=image_url)


async def parse_upstream_sse(lines: AsyncIterable[str]) -> AsyncIterator[ContentEvent | ErrorEvent | DoneEvent]:
    """Parse SSE lines from upstream and yield typed events.

    Ignores blank lines and comment lines (starting with ':').
    Parses 'data:' JSON payloads, yielding ContentEvent for 'content',
    ErrorEvent for upstream errors, and DoneEvent for '[DONE]'.
    """
    async for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith(":"):
            continue
        if not stripped.startswith("data:"):
            continue
        raw = stripped[5:].strip()
        if raw == "[DONE]":
            yield DoneEvent(done=True)
            return
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise GatewayError(
                502,
                "Invalid SSE payload from upstream",
                error_type="upstream_error",
                code="invalid_upstream_sse",
            ) from exc
        if obj.get("error"):
            yield _error_event_from(obj)
            return
        if "content" in obj:
            yield ContentEvent(content=str(obj["content"]))


def _error_event_from(obj: dict) -> ErrorEvent:
    """Safely extract an ErrorEvent from an upstream payload.

    Upstream ``error`` may be a string or an object with ``message``/``type``
    fields. Retry-after may be a number or a stringified number.
    """
    raw = obj.get("error")
    error_type: str | None = obj.get("type")

    if isinstance(raw, dict):
        inner_msg = raw.get("message")
        inner_type = raw.get("type")
        message = str(inner_msg) if inner_msg is not None else ""
        if inner_type and not error_type:
            error_type = str(inner_type)
        if not message:
            message = str(raw)
    elif raw is None:
        message = ""
    else:
        message = str(raw)

    retry_after_raw = obj.get("retryAfter") or obj.get("retry_after")
    retry_after: int | None = None
    if isinstance(retry_after_raw, int):
        retry_after = retry_after_raw
    elif isinstance(retry_after_raw, str):
        try:
            retry_after = int(retry_after_raw)
        except ValueError:
            retry_after = None

    return ErrorEvent(message=message, error_type=error_type, retry_after=retry_after)


def build_completion(
    model: str,
    content: str,
    request_id: str,
    created: int,
) -> dict:
    """Build a full OpenAI chat completion response dict."""
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


def build_chunk(
    model: str,
    request_id: str,
    created: int,
    delta: dict,
    finish_reason: str | None,
) -> dict:
    """Build a streaming OpenAI chat completion chunk dict."""
    return {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }


def format_sse(data: dict | str) -> str:
    """Format data as a Server-Sent Event string."""
    if isinstance(data, str):
        return f"data: {data}\n\n"
    return f"data: {json.dumps(data)}\n\n"
