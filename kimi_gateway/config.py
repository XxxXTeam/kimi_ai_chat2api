from functools import lru_cache
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_PLACEHOLDER_KEYS = {"", "change-me", "changeme", "your-api-key", "replace-with-a-long-random-key"}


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
