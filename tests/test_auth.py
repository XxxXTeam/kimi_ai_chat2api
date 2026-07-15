import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from kimi_gateway.auth import extract_api_key, require_api_key, validate_api_key
from kimi_gateway.config import get_settings
from kimi_gateway.errors import GatewayError, openai_error_response


@pytest.fixture(autouse=True)
def _reset_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_extracts_bearer_token():
    assert extract_api_key("Bearer alpha", None) == "alpha"


def test_x_api_key_is_supported_when_authorization_is_missing():
    assert extract_api_key(None, "beta") == "beta"


@pytest.mark.parametrize("value", [None, "", "Basic alpha", "Bearer"])
def test_invalid_authorization_has_no_candidate(value):
    assert extract_api_key(value, None) is None


def test_validates_multiple_keys():
    validate_api_key("beta", ("alpha", "beta"))


def test_invalid_key_raises_openai_error():
    with pytest.raises(GatewayError) as exc:
        validate_api_key("wrong", ("alpha",))
    assert exc.value.status_code == 401
    assert exc.value.code == "invalid_api_key"


def test_openai_error_response_default_payload():
    error = GatewayError(400, "bad request")
    response = openai_error_response(error)
    assert response.status_code == 400
    assert response.body == b'{"error":{"message":"bad request","type":"invalid_request_error"}}'


def test_openai_error_response_includes_optional_fields():
    error = GatewayError(422, "missing field", error_type="invalid_request_error", param="messages", code="missing_field")
    response = openai_error_response(error)
    assert response.status_code == 422
    import json

    payload = json.loads(response.body)
    assert payload == {
        "error": {
            "message": "missing field",
            "type": "invalid_request_error",
            "param": "messages",
            "code": "missing_field",
        }
    }


def test_openai_error_response_sets_retry_after_header():
    error = GatewayError(429, "rate limited", code="rate_limit_exceeded", retry_after=30)
    response = openai_error_response(error)
    assert response.status_code == 429
    assert response.headers["retry-after"] == "30"


def test_openai_error_response_omits_retry_after_when_unset():
    error = GatewayError(500, "boom")
    response = openai_error_response(error)
    assert "retry-after" not in response.headers


def test_require_api_key_returns_key_when_bearer_is_valid(monkeypatch):
    monkeypatch.setenv("API_KEYS", "alpha,beta")
    app = FastAPI()

    @app.get("/protected")
    async def protected(api_key: str = Depends(require_api_key)) -> dict:
        return {"api_key": api_key}

    client = TestClient(app)
    response = client.get("/protected", headers={"Authorization": "Bearer beta"})
    assert response.status_code == 200
    assert response.json() == {"api_key": "beta"}


def test_require_api_key_accepts_x_api_key_header(monkeypatch):
    monkeypatch.setenv("API_KEYS", "alpha,beta")
    app = FastAPI()

    @app.get("/protected")
    async def protected(api_key: str = Depends(require_api_key)) -> dict:
        return {"api_key": api_key}

    client = TestClient(app)
    response = client.get("/protected", headers={"x-api-key": "alpha"})
    assert response.status_code == 200
    assert response.json() == {"api_key": "alpha"}


def test_require_api_key_returns_openai_error_on_missing_header(monkeypatch):
    monkeypatch.setenv("API_KEYS", "alpha")
    app = FastAPI()

    @app.get("/protected")
    async def protected(api_key: str = Depends(require_api_key)) -> dict:
        return {"api_key": api_key}

    @app.exception_handler(GatewayError)
    async def handler(_request, error: GatewayError):
        return openai_error_response(error)

    client = TestClient(app)
    response = client.get("/protected")
    assert response.status_code == 401
    assert response.json() == {
        "error": {
            "message": "Invalid authentication credentials",
            "type": "invalid_request_error",
            "code": "invalid_api_key",
        }
    }


def test_require_api_key_returns_openai_error_on_wrong_key(monkeypatch):
    monkeypatch.setenv("API_KEYS", "alpha")
    app = FastAPI()

    @app.get("/protected")
    async def protected(api_key: str = Depends(require_api_key)) -> dict:
        return {"api_key": api_key}

    @app.exception_handler(GatewayError)
    async def handler(_request, error: GatewayError):
        return openai_error_response(error)

    client = TestClient(app)
    response = client.get("/protected", headers={"Authorization": "Bearer wrong"})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"