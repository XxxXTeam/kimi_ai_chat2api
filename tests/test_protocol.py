import pytest
from kimi_gateway.config import Settings
from kimi_gateway.errors import GatewayError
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
