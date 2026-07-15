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
