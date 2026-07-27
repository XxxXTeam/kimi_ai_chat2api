from __future__ import annotations

import json
import re
import secrets
from collections.abc import AsyncIterable, AsyncIterator
from typing import Any

from .errors import GatewayError
from .models import (
    ChatCompletionRequest,
    ContentEvent,
    DoneEvent,
    ErrorEvent,
    NormalizedMessages,
)
from .config import Settings


def _validate_tool_calls(parsed: Any) -> list[dict[str, Any]] | None:
    """Return ``parsed`` if it is a well-formed list of tool calls, else None."""
    if not isinstance(parsed, list) or not parsed:
        return None
    for item in parsed:
        if not isinstance(item, dict):
            return None
        if "type" not in item or "function" not in item:
            return None
        func = item["function"]
        if not isinstance(func, dict) or "name" not in func or "arguments" not in func:
            return None
    return parsed


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def parse_tool_calls(content: str) -> tuple[str, list[dict[str, Any]]] | None:
    """Extract a tool-call JSON block from model output.

    Primary form is the instructed ``<<<TOOL_CALLS>>> ... <<<END>>>`` block.
    In practice the upstream model frequently emits the correct JSON array
    while dropping the markers (and sometimes wraps it in a ``` fence), so a
    whole-response bare JSON array of well-formed tool calls is accepted as a
    fallback.

    Returns (cleaned_content, tool_calls) or None if a marked block contains
    malformed JSON.
    """
    pattern = r"<<<TOOL_CALLS>>>\s*(.*?)\s*<<<END>>>"
    match = re.search(pattern, content, re.DOTALL)
    if match is None:
        # Fallback: the entire response is a bare (optionally fenced) JSON
        # array of tool calls. Only treat it as tool calls when it fully
        # validates, so ordinary prose or unrelated JSON is left untouched.
        stripped = content.strip()
        fence = _FENCE_RE.match(stripped)
        if fence:
            stripped = fence.group(1).strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                candidate = json.loads(stripped)
            except json.JSONDecodeError:
                return (content, [])
            validated = _validate_tool_calls(candidate)
            if validated is not None:
                return ("", validated)
        return (content, [])
    json_str = match.group(1).strip()
    # Remove the block from content
    cleaned = content[: match.start()] + content[match.end() :]
    # Strip trailing whitespace around the cut but preserve paragraph breaks
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if not json_str:
        return (cleaned, [])
    try:
        parsed: list[dict[str, Any]] = json.loads(json_str)
    except json.JSONDecodeError:
        return None
    # Validate basic structure: list of dicts with required fields
    if not isinstance(parsed, list):
        return None
    for item in parsed:
        if not isinstance(item, dict):
            return None
        if "id" not in item or "type" not in item or "function" not in item:
            return None
        func = item["function"]
        if not isinstance(func, dict) or "name" not in func or "arguments" not in func:
            return None
    return (cleaned, parsed)


def _build_tools_system_prompt(
    tools: list[dict[str, Any]], tool_choice: Any
) -> str:
    """Build the injected system prompt for tools emulation."""
    if not tools:
        return ""

    # List each function with name, description, and parameters schema
    func_blocks: list[str] = []
    for tool in tools:
        func = tool.get("function", {})
        name = func.get("name", "unknown")
        desc = func.get("description", "")
        params = func.get("parameters", {})
        params_json = json.dumps(params, ensure_ascii=False)
        func_blocks.append(f"  - {name}: {desc}\n    Parameters schema: {params_json}")

    funcs_list = "\n".join(func_blocks)

    tool_choice_instruction: str
    if tool_choice == "none":
        tool_choice_instruction = (
            "You must NOT emit any tool calls. "
            "Respond with plain text only."
        )
    elif tool_choice == "auto" or tool_choice is None:
        tool_choice_instruction = (
            "You may emit a tool call if helpful, or respond with plain text. "
            "To call tools, output a single JSON block in the form:\n"
            "<<<TOOL_CALLS>>>\n"
            "[{\"id\": \"<id>\", \"type\": \"function\", \"function\": {\"name\": \"<name>\", \"arguments\": \"<JSON>\"}}]\n"
            "<<<END>>>"
        )
    elif isinstance(tool_choice, dict):
        forced_name = (
            tool_choice.get("function", {})
            .get("name", "")
        )
        if forced_name:
            tool_choice_instruction = (
                f"You must call the function named '{forced_name}'. "
                "Output exactly one tool call in the form:\n"
                "<<<TOOL_CALLS>>>\n"
                "[{\"id\": \"<id>\", \"type\": \"function\", \"function\": {\"name\": \"<name>\", \"arguments\": \"<JSON>\"}}]\n"
                "<<<END>>>\n"
                "Use sensible argument values matching the schema, or empty {} if no arguments are needed."
            )
        else:
            tool_choice_instruction = (
                "You may emit a tool call if helpful. "
                "To call tools, output a single JSON block in the form:\n"
                "<<<TOOL_CALLS>>>\n"
                "[{\"id\": \"<id>\", \"type\": \"function\", \"function\": {\"name\": \"<name>\", \"arguments\": \"<JSON>\"}}]\n"
                "<<<END>>>"
            )
    else:
        tool_choice_instruction = (
            "You may emit a tool call if helpful. "
            "To call tools, output a single JSON block in the form:\n"
            "<<<TOOL_CALLS>>>\n"
            "[{\"id\": \"<id>\", \"type\": \"function\", \"function\": {\"name\": \"<name>\", \"arguments\": \"<JSON>\"}}]\n"
            "<<<END>>>"
        )

    return (
        "You have access to the following tools:\n"
        f"{funcs_list}\n\n"
        f"{tool_choice_instruction}"
    )


def normalize_messages(request: ChatCompletionRequest, settings: Settings) -> NormalizedMessages:
    """Normalize OpenAI-style messages for upstream and extract image URL.

    - Accepts tools/tool_choice via prompt emulation
    - Rejects audio/video content types
    - Extracts at most one data:image URL
    - Validates message/role/content constraints
    """
    # Detect unsupported fields via extras
    request_dict = request.model_extra or {}
    if "audio" in request_dict or "video" in request_dict:
        raise GatewayError(400, "Audio and video content are not supported.", param="content")

    normalized: list[dict[str, str]] = []
    image_url: str | None = None
    roles = {"system", "user", "assistant", "tool"}
    total_length = 0

    if not request.messages:
        raise GatewayError(
            400,
            "'messages' must contain at least one message.",
            param="messages",
            code="empty_messages",
        )

    # Collect existing system messages to prepend tool prompt to the first one
    existing_system_indices: list[int] = []
    for i, msg in enumerate(request.messages):
        role = msg.get("role")
        if role == "system":
            existing_system_indices.append(i)

    # Build tools system prompt if tools are provided and non-empty
    tools_prompt = _build_tools_system_prompt(request.tools, request.tool_choice)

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

    # Inject tools system prompt
    if tools_prompt:
        if existing_system_indices:
            # Append to the first system message
            first_sys_idx = existing_system_indices[0]
            normalized[first_sys_idx] = {
                "role": "system",
                "content": normalized[first_sys_idx]["content"].strip() + "\n\n" + tools_prompt,
            }
        else:
            # Prepend a system message
            normalized.insert(0, {"role": "system", "content": tools_prompt})

    # Roles pass through unchanged: the live upstream honours `system` and
    # `tool` turns natively (verified against the real endpoint), even though
    # the browser widget only ever emits user/assistant.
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


def _make_tool_call_id() -> str:
    """Generate a unique tool call id."""
    return f"tcu_{secrets.token_hex(8)}"


def _normalize_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure each tool call has an id, filling in a generated one if missing."""
    result = []
    for tc in tool_calls:
        tc = dict(tc)
        if "id" not in tc or not tc["id"]:
            tc["id"] = _make_tool_call_id()
        if "type" not in tc:
            tc["type"] = "function"
        func = tc.get("function")
        if isinstance(func, dict):
            func = dict(func)
            if "name" not in func:
                func["name"] = ""
            if "arguments" not in func:
                func["arguments"] = "{}"
            elif not isinstance(func["arguments"], str):
                func["arguments"] = json.dumps(func["arguments"])
            tc["function"] = func
        tc.setdefault("type", "function")
        result.append(tc)
    return result


def estimate_tokens(text: str) -> int:
    """Approximate a token count for ``text``.

    The upstream never reports usage, but OpenAI clients (and cost/quota
    dashboards built on them) expect a numeric ``usage`` block. CJK codepoints
    are counted as roughly one token each and remaining runs of non-CJK text at
    about four characters per token. This is an estimate, not a true tokenizer
    count.
    """
    if not text:
        return 0

    cjk = 0
    other_chars = 0
    for ch in text:
        code = ord(ch)
        if (
            0x4E00 <= code <= 0x9FFF  # CJK unified ideographs
            or 0x3040 <= code <= 0x30FF  # kana
            or 0xAC00 <= code <= 0xD7AF  # hangul
            or 0x3400 <= code <= 0x4DBF  # CJK ext A
        ):
            cjk += 1
        else:
            other_chars += 1
    return cjk + (other_chars + 3) // 4


def build_usage(prompt_text: str, completion_text: str) -> dict[str, int]:
    """Build an estimated OpenAI ``usage`` block."""
    prompt_tokens = estimate_tokens(prompt_text)
    completion_tokens = estimate_tokens(completion_text)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def prompt_text_from_messages(messages: list[dict[str, str]]) -> str:
    """Join normalized messages into a single string for token estimation."""
    return "\n".join(msg.get("content", "") for msg in messages)


def build_completion(
    model: str,
    content: str,
    request_id: str,
    created: int,
    tool_calls: list[dict[str, Any]] | None = None,
    usage: dict[str, int] | None = None,
) -> dict:
    """Build a full OpenAI chat completion response dict."""
    if tool_calls:
        tool_calls = _normalize_tool_calls(tool_calls)
        message = {"role": "assistant", "content": content or None, "tool_calls": tool_calls}
        finish_reason: str = "tool_calls"
    else:
        message = {"role": "assistant", "content": content}
        finish_reason = "stop"
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage if usage is not None else build_usage("", content),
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
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
    }


def build_usage_chunk(
    model: str,
    request_id: str,
    created: int,
    usage: dict[str, int],
) -> dict:
    """Build the trailing usage-only chunk for ``stream_options.include_usage``.

    OpenAI sends this chunk with an empty ``choices`` array after the final
    content chunk.
    """
    return {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": usage,
    }


def stream_tool_call_deltas(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert tool calls into OpenAI streaming delta form.

    Streaming tool calls carry a positional ``index`` on each entry; the
    non-streaming message form does not.
    """
    deltas: list[dict[str, Any]] = []
    for i, tc in enumerate(_normalize_tool_calls(tool_calls)):
        entry = dict(tc)
        entry["index"] = i
        deltas.append(entry)
    return deltas


def format_sse(data: dict | str) -> str:
    """Format data as a Server-Sent Event string."""
    if isinstance(data, str):
        return f"data: {data}\n\n"
    return f"data: {json.dumps(data)}\n\n"
