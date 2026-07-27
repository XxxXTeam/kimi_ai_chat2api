from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field


class ChatCompletionMessage(BaseModel):
    role: str
    content: str | list[dict[str, Any]] = ""
    name: str | None = None

    model_config = {"extra": "allow"}


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request model.

    Accepts extra fields (extra="allow") so that unsupported fields
    like tools/tool_choice can be detected and rejected explicitly.
    """

    model: str
    messages: list[dict[str, Any]] = Field(default_factory=list)
    stream: bool = False
    temperature: float | None = None
    top_p: float | None = Field(default=None, alias="top_p")
    n: int | None = None
    stop: str | list[str] | None = None
    max_tokens: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    logit_bias: dict[str, float] | None = None
    user: str | None = None
    tools: Any = Field(default=None)
    tool_choice: Any = Field(default=None)
    stream_options: dict[str, Any] | None = None
    response_format: Any = Field(default=None)
    seed: float | None = None
    service_tier: str | None = None

    model_config = {
        "extra": "allow",
        "populate_by_name": True,
    }


@dataclass(frozen=True)
class ContentEvent:
    content: str


@dataclass(frozen=True)
class ErrorEvent:
    message: str
    error_type: str | None = None
    retry_after: int | None = None
    code: str | None = None


@dataclass(frozen=True)
class DoneEvent:
    done: bool = True  # kept frozen+bool to satisfy the brief contract


@dataclass
class NormalizedMessages:
    """Normalized messages with optional extracted image URL."""

    messages: list[dict[str, str]] = field(default_factory=list)
    image: str | None = None
