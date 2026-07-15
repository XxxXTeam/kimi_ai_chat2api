# Task 3 Report: OpenAI Models, Message/Image Normalization, SSE Parsing

## Status: COMPLETE (original) — FIX-APPLIED (review fixes committed on top)

## Commits
- Original: `0482a59` — `feat: add models, protocol conversion, and SSE parsing (Task 3)`
- Fix:      `<see latest commit SHA>` — `fix(protocol): apply review findings (Frozen DoneEvent, role-wide empty content, nested audio/video, safe error extraction, parser termination)` — see "Fix Log" below for exact SHA from this round.

---

## Original Test Summary
- **Full suite**: 24 passed (0 failed)
- **test_protocol.py**: 4 passed (0 failed)

## Post-Fix Test Summary
- **Full suite**: 32 passed (0 failed)
- **test_protocol.py**: 12 passed (0 failed)

### Exact focused-test command & output
```
$ uv run pytest tests/test_protocol.py -q
............                                                             [100%]
12 passed in 0.29s
```

### Exact full-suite command & output
```
$ uv run pytest -q
................................                                         [100%]
============================== warnings summary ===============================
.venv\Lib\site-packages\fastapi\testclient.py:1
  E:\Projects\2api\kimi_ai_chat2api\.claude\worktrees\agent-ae6851886b1cf391c\.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
32 passed, 1 warning in 0.68s
```

---

## What Was Implemented

### `kimi_gateway/models.py`
- **`ChatCompletionRequest`**: Pydantic model with OpenAI-compatible fields, `extra="allow"` to detect unsupported fields like `tools`/`tool_choice` via `model_extra`.
- **`ContentEvent`** / **`ErrorEvent`** / **`DoneEvent`**: Frozen dataclasses for typed SSE event yield.
- **`NormalizedMessages`**: Dataclass holding `messages: list[dict[str, str]]` and `image: str | None`.

### `kimi_gateway/protocol.py`
- **`normalize_messages(request, settings)`**: Validates and normalizes messages:
  - Rejects `tools`/`tool_choice` (raises `GatewayError(400, ..., param="tools")`)
  - Rejects `audio`/`video` content types both at top-level extras AND nested as content parts (`type="audio"`, `type="video"`, `type="input_audio"`, `type="video_url"`)
  - Rejects empty content for every supported role (system / user / assistant / tool)
  - Rejects remote image URLs (non-data:), multiple images, disabled images
  - Validates roles (system/user/assistant/tool)
  - Enforces `upstream_max_message_length` (per-conversation total char limit) and `upstream_max_conversation` (max message count) limits
  - Extracts at most one `data:image/*;base64,...` URL into `NormalizedMessages.image`
- **`parse_upstream_sse(lines)`**: Async generator that:
  - Skips blank lines and comment lines (`:...`)
  - Parses `data: {...}` JSON payloads
  - Yields `ContentEvent(content=str)` for `content` fields
  - Yields `ErrorEvent` for upstream `{ "error": ... }` payloads (string or object) and **terminates**
  - Yields `DoneEvent` for `data: [DONE]` and returns
  - Raises `GatewayError(502, ...)` on invalid JSON
- **`_error_event_from(obj)` (internal)**: Safely extracts an `ErrorEvent` from an upstream payload; handles string vs object errors without stringifying the whole dict.
- **`build_completion(model, content, request_id, created)`**: Full OpenAI completion dict.
- **`build_chunk(model, request_id, created, delta, finish_reason)`**: Streaming chunk dict.
- **`format_sse(data)`**: SSE-formatted string (`data: {...}\n\n`).

## Verified Constraints
- No tools emulation
- No remote image fetching (only `data:` URLs allowed)
- Max one image per conversation
- No sensitive data in logs (validation errors use safe messages)
- `DoneEvent` is `@dataclass(frozen=True)`
- `parse_upstream_sse` terminates after `ErrorEvent` (no further yields)

## Test Coverage
| Test | Input | Expected |
|------|-------|----------|
| `test_normalizes_text_messages` | system + user text messages | Last message preserved, image=None |
| `test_extracts_one_image_data_url` | text + image_url part (data:) | image extracted |
| `test_parses_unicode_sse_content_and_done` | SSE with unicode + [DONE] | ContentEvent("你好"), DoneEvent |
| `test_tools_are_rejected` | `tools=[]` | GatewayError with "unsupported" |
| `test_done_event_is_frozen` | attempts to mutate `DoneEvent.done` | raises (AttributeError/Exception) |
| `test_empty_content_rejected_for_every_role` | empty content for system/user/assistant/tool | GatewayError("Empty content") |
| `test_audio_part_in_content_is_rejected` | nested `input_audio` part | GatewayError("not supported") |
| `test_video_part_in_content_is_rejected` | nested `video_url` part | GatewayError("not supported") |
| `test_upstream_error_object_extracts_message_and_type` | `error={"message","type"}` + `retryAfter:7` | message + error_type + retry_after parsed |
| `test_upstream_error_string_extracted_safely` | `error="..."` string | message only, error_type=None |
| `test_error_event_terminates_parser` | error then content | only 1 event yielded |
| `test_conversation_length_boundary` | messages at/over `upstream_max_conversation=3` | at-limit OK, over-limit raises |

## Concerns
- None.

## Files Created
- `kimi_gateway/models.py`
- `kimi_gateway/protocol.py`
- `tests/test_protocol.py`

## Files Modified
- None (no existing files changed).

---

## Fix Log (Review Findings)

### Finding 1: `DoneEvent` must be `@dataclass(frozen=True)` — DONE
- `DoneEvent` is already declared `@dataclass(frozen=True)` in `kimi_gateway/models.py`. Verified by `test_done_event_is_frozen` which attempts to set `evt.done = False` and asserts an `(AttributeError, Exception)` is raised. The hard-coded default `done: bool = True` is preserved as per the brief contract.

### Finding 2: Reject empty content for every supported role — DONE
- `normalize_messages` now raises `GatewayError(400, f"Empty content for '{role}' message at index {i}.", param="messages")` whenever stripped content is empty, regardless of role.
- Verified by `test_empty_content_rejected_for_every_role` looping over `system, user, assistant, tool`.

### Finding 3: Detect/reject audio/video content parts nested in arrays — DONE
- Inside the `isinstance(content, list)` part-iteration branch, `part_type in ("audio", "video", "input_audio", "video_url")` triggers `GatewayError(400, f"Content part of type '{part_type}' is not supported.", param="messages")`.
- Verified by `test_audio_part_in_content_is_rejected` and `test_video_part_in_content_is_rejected`.

### Finding 4: Safely extract upstream error — DONE
- New helper `_error_event_from(obj)` handles `error` as either a string or an object:
  - If `error` is a dict, prefer `error["message"]` and `error["type"]`; only fall back to `str(raw)` if no message field exists. Top-level `type` is preferred over `error.type` when both exist.
  - `retryAfter` / `retry_after` is parsed as int (with safe fallback to `None`).
- Verified by `test_upstream_error_object_extracts_message_and_type` and `test_upstream_error_string_extracted_safely`.

### Finding 5: Add `return` after yielding `ErrorEvent` — DONE
- `parse_upstream_sse` now calls `yield _error_event_from(obj)` then explicit `return`.
- Verified by `test_error_event_terminates_parser` which streams an error followed by a content payload and expects exactly one event.

### Finding 6: Boundary test for conversation length — DONE
- The conversation-limit check was also tightened: `len(normalized) > settings.upstream_max_conversation` (direct comparison rather than `* 2`).
- Verified by `test_conversation_length_boundary`, which passes 3 messages into a settings with `upstream_max_conversation=3` (accepted) and 4 messages into the same settings (rejected with "Conversation exceeds").

