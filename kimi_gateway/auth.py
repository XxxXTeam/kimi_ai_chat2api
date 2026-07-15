import secrets

from fastapi import Depends, Request

from .config import Settings, get_settings
from .errors import GatewayError


def extract_api_key(authorization: str | None, x_api_key: str | None) -> str | None:
    if authorization:
        scheme, _, value = authorization.partition(" ")
        if scheme.casefold() == "bearer" and value.strip():
            return value.strip()
    return x_api_key.strip() if x_api_key and x_api_key.strip() else None


def validate_api_key(candidate: str | None, configured: tuple[str, ...]) -> None:
    if candidate is None or not any(secrets.compare_digest(candidate, expected) for expected in configured):
        raise GatewayError(401, "Invalid authentication credentials", code="invalid_api_key")


async def require_api_key(request: Request, settings: Settings = Depends(get_settings)) -> str:
    candidate = extract_api_key(request.headers.get("authorization"), request.headers.get("x-api-key"))
    validate_api_key(candidate, settings.api_keys)
    return candidate  # type: ignore[return-value]
