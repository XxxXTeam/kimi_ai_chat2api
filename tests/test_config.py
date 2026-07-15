import pytest
from pydantic import ValidationError
from kimi_gateway.config import Settings, parse_csv


def test_parse_csv_strips_empty_items():
    assert parse_csv(" one, two,,one ") == ("one", "two", "one")


def test_settings_loads_multiple_keys_and_models(monkeypatch):
    monkeypatch.setenv("API_KEYS", "alpha,beta")
    monkeypatch.setenv("MODEL_ALIASES", "kimi-ai-chat,alias")
    settings = Settings(_env_file=None)
    assert settings.api_keys == ("alpha", "beta")
    assert settings.model_aliases == ("kimi-ai-chat", "alias")


def test_default_placeholder_key_is_rejected():
    settings = Settings(_env_file=None, api_keys=("change-me",))
    with pytest.raises(ValueError, match="API_KEYS"):
        settings.validate_runtime()


def test_invalid_concurrency_is_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_keys=("real-key",), upstream_max_concurrent=0)
