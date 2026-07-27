import pytest
from kimi_gateway.config import Settings
from kimi_gateway.errors import GatewayError
from kimi_gateway.models import ChatCompletionRequest
from kimi_gateway.protocol import normalize_messages, parse_tool_calls, parse_upstream_sse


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


# Review-driven boundary / regression tests


def test_done_event_is_frozen():
    from kimi_gateway.models import DoneEvent
    evt = DoneEvent(done=True)
    with pytest.raises((AttributeError, Exception)):
        evt.done = False  # type: ignore[misc]


def test_empty_content_rejected_for_every_role():
    settings = Settings(_env_file=None, api_keys=("real",))
    for role in ("system", "user", "assistant", "tool"):
        request = ChatCompletionRequest(
            model="kimi-ai-chat",
            messages=[{"role": role, "content": "   "}],
        )
        with pytest.raises(GatewayError, match="Empty content"):
            normalize_messages(request, settings)


def test_audio_part_in_content_is_rejected():
    request = ChatCompletionRequest(model="kimi-ai-chat", messages=[
        {"role": "user", "content": [
            {"type": "text", "text": "hear this"},
            {"type": "input_audio", "input_audio": {"data": "abc"}},
        ]},
    ])
    with pytest.raises(GatewayError, match="not supported"):
        normalize_messages(request, Settings(_env_file=None, api_keys=("real",)))


def test_video_part_in_content_is_rejected():
    request = ChatCompletionRequest(model="kimi-ai-chat", messages=[
        {"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "https://example/x.mp4"}},
        ]},
    ])
    with pytest.raises(GatewayError, match="not supported"):
        normalize_messages(request, Settings(_env_file=None, api_keys=("real",)))


@pytest.mark.asyncio
async def test_upstream_error_object_extracts_message_and_type():
    async def lines():
        for line in [
            'data: {"error":{"message":"bad token","type":"auth_error"},"retryAfter":7}',
            "",
        ]:
            yield line
    events = [event async for event in parse_upstream_sse(lines())]
    assert events[0].message == "bad token"
    assert events[0].error_type == "auth_error"
    assert events[0].retry_after == 7


@pytest.mark.asyncio
async def test_upstream_error_string_extracted_safely():
    async def lines():
        yield 'data: {"error":"server exploded"}'
    events = [event async for event in parse_upstream_sse(lines())]
    assert events[0].message == "server exploded"
    assert events[0].error_type is None


@pytest.mark.asyncio
async def test_error_event_terminates_parser():
    async def lines():
        yield 'data: {"error":"oops"}'
        yield 'data: {"content":"should not be seen"}'
    events = [event async for event in parse_upstream_sse(lines())]
    assert len(events) == 1
    assert events[0].message == "oops"


def test_conversation_length_boundary():
    settings = Settings(_env_file=None, api_keys=("real",), upstream_max_conversation=3)
    request_at_limit = ChatCompletionRequest(model="kimi-ai-chat", messages=[
        {"role": "user", "content": "m1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "m2"},
    ])
    normalize_messages(request_at_limit, settings)

    request_over_limit = ChatCompletionRequest(model="kimi-ai-chat", messages=[
        {"role": "user", "content": "m1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "m2"},
        {"role": "assistant", "content": "a2"},
    ])
    with pytest.raises(GatewayError, match="Conversation exceeds"):
        normalize_messages(request_over_limit, settings)


# ---------------------------------------------------------------------------
# tools / tool_choice emulation
# ---------------------------------------------------------------------------


def test_tools_injects_system_prompt_for_auto():
    """tool_choice='auto' (default) tells the model it may call tools or respond normally."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City name"},
                    },
                    "required": ["location"],
                },
            },
        }
    ]
    request = ChatCompletionRequest(
        model="kimi-ai-chat",
        messages=[{"role": "user", "content": "What's the weather?"}],
        tools=tools,
        tool_choice="auto",
    )
    result = normalize_messages(request, Settings(_env_file=None, api_keys=("real",)))
    # Should have injected a system message with tool descriptions
    system_msgs = [m for m in result.messages if m["role"] == "system"]
    assert len(system_msgs) >= 1
    injected = system_msgs[0]["content"]
    assert "get_weather" in injected
    assert "Get weather" in injected
    assert "<<<TOOL_CALLS>>>" in injected
    assert "<<<END>>>" in injected


def test_tools_injects_system_prompt_for_none():
    """tool_choice='none' tells the model it must NOT call tools."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    request = ChatCompletionRequest(
        model="kimi-ai-chat",
        messages=[{"role": "user", "content": "Hello"}],
        tools=tools,
        tool_choice="none",
    )
    result = normalize_messages(request, Settings(_env_file=None, api_keys=("real",)))
    system_msgs = [m for m in result.messages if m["role"] == "system"]
    injected = system_msgs[0]["content"]
    assert "must NOT" in injected or "should NOT" in injected or "do not" in injected.lower()


def test_tools_injects_system_prompt_for_specific_function():
    """tool_choice with specific function name forces that function to be called."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Get time",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]
    request = ChatCompletionRequest(
        model="kimi-ai-chat",
        messages=[{"role": "user", "content": "What's the time?"}],
        tools=tools,
        tool_choice={"type": "function", "function": {"name": "get_time"}},
    )
    result = normalize_messages(request, Settings(_env_file=None, api_keys=("real",)))
    system_msgs = [m for m in result.messages if m["role"] == "system"]
    injected = system_msgs[0]["content"]
    assert "get_time" in injected
    assert "get_weather" in injected  # both listed so model knows available tools


def test_tools_empty_does_not_inject():
    """tools=[] or tools=null must NOT inject any system prompt."""
    request_empty = ChatCompletionRequest(
        model="kimi-ai-chat",
        messages=[{"role": "user", "content": "Hello"}],
        tools=[],
    )
    result = normalize_messages(request_empty, Settings(_env_file=None, api_keys=("real",)))
    system_msgs = [m for m in result.messages if m["role"] == "system"]
    assert all("TOOL_CALLS" not in m["content"] for m in system_msgs)

    request_null = ChatCompletionRequest(
        model="kimi-ai-chat",
        messages=[{"role": "user", "content": "Hello"}],
        tools=None,
    )
    result_null = normalize_messages(request_null, Settings(_env_file=None, api_keys=("real",)))
    system_msgs_null = [m for m in result_null.messages if m["role"] == "system"]
    assert all("TOOL_CALLS" not in m["content"] for m in system_msgs_null)


# ---------------------------------------------------------------------------
# Tool-call JSON block parser
# ---------------------------------------------------------------------------


def test_parse_tool_calls_extracts_block():
    """Content with <<<TOOL_CALLS>>>...<<<END>>> extracts tool_calls list."""
    from kimi_gateway.protocol import parse_tool_calls

    content = "Some text.\n<<<TOOL_CALLS>>>\n[{\"id\": \"tcu_abc123\", \"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"arguments\": \"{\\\"location\\\": \\\"Beijing\\\"}\"}}]\n<<<END>>>\nMore text."
    cleaned, tool_calls = parse_tool_calls(content)
    assert "<<<TOOL_CALLS>>>" not in cleaned
    assert "<<<END>>>" not in cleaned
    assert "Some text." in cleaned
    assert "More text." in cleaned
    assert len(tool_calls) == 1
    assert tool_calls[0]["id"] == "tcu_abc123"
    assert tool_calls[0]["type"] == "function"
    assert tool_calls[0]["function"]["name"] == "get_weather"
    assert tool_calls[0]["function"]["arguments"] == '{"location": "Beijing"}'


def test_parse_tool_calls_no_block():
    """Content without the marker returns unchanged content and empty list."""
    from kimi_gateway.protocol import parse_tool_calls

    content = "Just a plain response with no tools."
    cleaned, tool_calls = parse_tool_calls(content)
    assert cleaned == content
    assert tool_calls == []


def test_parse_tool_calls_malformed_json():
    """Malformed JSON inside the block returns None to signal error."""
    from kimi_gateway.protocol import parse_tool_calls

    content = "<<<TOOL_CALLS>>>\nnot valid json\n<<<END>>>"
    result = parse_tool_calls(content)
    assert result is None  # signals error


def test_parse_tool_calls_multiple_calls():
    """Block can contain multiple tool calls."""
    from kimi_gateway.protocol import parse_tool_calls

    content = (
        "<<<TOOL_CALLS>>>\n"
        "[{\"id\": \"tcu_1\", \"type\": \"function\", \"function\": {\"name\": \"a\", \"arguments\": \"{}\"}},"
        "{\"id\": \"tcu_2\", \"type\": \"function\", \"function\": {\"name\": \"b\", \"arguments\": \"{}\"}}"
        "]\n"
        "<<<END>>>"
    )
    cleaned, tool_calls = parse_tool_calls(content)
    assert len(tool_calls) == 2
    assert tool_calls[0]["function"]["name"] == "a"
    assert tool_calls[1]["function"]["name"] == "b"


# ---------------------------------------------------------------------------
# Tool-call parsing — tolerance for real upstream output
# ---------------------------------------------------------------------------


def test_parse_tool_calls_accepts_bare_json_array_without_markers():
    """The live model often emits the tool-call array without the <<<TOOL_CALLS>>> markers.

    Verified against the real upstream: a forced tool_choice returns the bare
    JSON array as the whole response body, so the parser must accept it.
    """
    raw = (
        '[{"id": "", "type": "function", "function": '
        '{"name": "get_weather", "arguments": "{\\"city\\": \\"Tokyo\\"}"}}]'
    )
    result = parse_tool_calls(raw)
    assert result is not None
    cleaned, tool_calls = result
    assert cleaned == ""
    assert tool_calls[0]["function"]["name"] == "get_weather"


def test_parse_tool_calls_accepts_fenced_json_array():
    """A ```json fenced array is also accepted."""
    raw = '```json\n[{"type": "function", "function": {"name": "f", "arguments": "{}"}}]\n```'
    result = parse_tool_calls(raw)
    assert result is not None
    _, tool_calls = result
    assert tool_calls[0]["function"]["name"] == "f"


def test_parse_tool_calls_leaves_ordinary_prose_and_plain_arrays_alone():
    """Bare-array tolerance must not misread normal answers as tool calls."""
    assert parse_tool_calls("Just a normal answer.") == ("Just a normal answer.", [])
    assert parse_tool_calls("[1, 2, 3]") == ("[1, 2, 3]", [])
    # A JSON array of objects that aren't tool calls is left as content.
    assert parse_tool_calls('[{"a": 1}]') == ('[{"a": 1}]', [])


def test_normalize_messages_rejects_empty_messages():
    """An empty messages array is a 400, not an upstream 502."""
    request = ChatCompletionRequest(model="kimi-ai-chat", messages=[])
    with pytest.raises(GatewayError) as exc_info:
        normalize_messages(request, Settings(_env_file=None, api_keys=("real",)))
    assert exc_info.value.status_code == 400
    assert exc_info.value.param == "messages"
