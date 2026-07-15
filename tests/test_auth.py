import pytest
from kimi_gateway.auth import extract_api_key, validate_api_key
from kimi_gateway.errors import GatewayError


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