from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, AsyncIterator
from urllib.parse import urljoin, urlparse

import httpx

from .errors import GatewayError
from .models import ContentEvent, DoneEvent, ErrorEvent
from .protocol import parse_upstream_sse

if TYPE_CHECKING:
    from .config import Settings


_KAC_PATTERN = re.compile(
    r'<script\b[^>]*>\s*var\s+KAC_CONFIG\s*=\s*(\{[^;]+\})\s*;',
    re.DOTALL,
)


@dataclass(frozen=True)
class PageConfig:
    ajax_url: str
    nonce: str
    max_length: int | None
    max_conversation: int | None


def parse_kac_config(html: str, page_url: str) -> PageConfig:
    """Parse the KAC_CONFIG script variable from an upstream page HTML.

    Raises GatewayError(502, code="invalid_upstream_page") if the config
    is missing, malformed, or the nonce is not a valid non-empty string.
    The nonce value itself is never included in any exception message.
    """
    match = _KAC_PATTERN.search(html)
    if not match:
        raise GatewayError(
            502,
            "KAC_CONFIG not found on upstream page",
            error_type="upstream_error",
            code="invalid_upstream_page",
        )

    raw = match.group(1)
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise GatewayError(
            502,
            "Malformed KAC_CONFIG JSON",
            error_type="upstream_error",
            code="invalid_upstream_page",
        ) from exc

    ajax_url: str | None = obj.get("ajaxUrl")
    nonce: str | None = obj.get("nonce")

    if not isinstance(ajax_url, str) or not ajax_url:
        raise GatewayError(
            502,
            "Missing ajaxUrl in KAC_CONFIG",
            error_type="upstream_error",
            code="invalid_upstream_page",
        )

    if not isinstance(nonce, str) or not nonce:
        raise GatewayError(
            502,
            "Invalid nonce in KAC_CONFIG",
            error_type="upstream_error",
            code="invalid_upstream_page",
        )

    # Resolve relative ajax URL against page URL
    if ajax_url.startswith("//"):
        # Protocol-relative URL — assume https
        ajax_url = "https:" + ajax_url
    elif ajax_url.startswith("/"):
        # Root-relative — combine with page origin
        parsed = urlparse(page_url)
        ajax_url = f"{parsed.scheme}://{parsed.netloc}{ajax_url}"
    elif not ajax_url.startswith(("http://", "https://")):
        ajax_url = urljoin(page_url, ajax_url)

    max_length: int | None = None
    max_conv: int | None = None

    ml = obj.get("maxLength")
    if isinstance(ml, (int, str)) and str(ml) not in ("", "null", "none"):
        try:
            max_length = int(ml)
        except (ValueError, TypeError):
            pass

    mc = obj.get("maxConversation")
    if isinstance(mc, (int, str)) and str(mc) not in ("", "null", "none"):
        try:
            max_conv = int(mc)
        except (ValueError, TypeError):
            pass

    return PageConfig(
        ajax_url=ajax_url,
        nonce=nonce,
        max_length=max_length,
        max_conversation=max_conv,
    )


class UpstreamSession:
    """Manages HTTP sessions to the upstream Kimi AI gateway with nonce refresh.

    The session holds a cached page config (including a fresh nonce) and
    transparently retries once when a nonce-invalid error is detected
    (either as an HTTP 401/403 or as an SSE ErrorEvent with code
    ``nonce_invalid`` / error_type ``nonce_invalid``).
    """

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self._settings = settings
        self._client = client if client is not None else httpx.AsyncClient(timeout=settings.upstream_timeout_seconds)
        self._owns_client = client is None
        self._lock = asyncio.Lock()
        self._sem = asyncio.Semaphore(settings.upstream_max_concurrent)
        self._page_config: PageConfig | None = None
        self._page_fetched_at: float = 0.0
        self._status: str = "uninitialized"

    # ------------------------------------------------------------------
    # Public lifecycle
    # ------------------------------------------------------------------

    async def ensure_ready(self) -> PageConfig:
        """Return a valid PageConfig, refreshing if stale or uninitialized.

        Thread-safe via asyncio.Lock; only one coroutine refreshes at a time.
        """
        async with self._lock:
            now = time.monotonic()
            if self._page_config is None or (now - self._page_fetched_at) >= self._settings.upstream_refresh_seconds:
                self._page_config = await self._fetch_page_config()
                self._page_fetched_at = now
                self._status = "ready"
            return self._page_config

    async def stream_chat(
        self, messages: list[dict[str, str]], image: str | None
    ) -> AsyncIterator[ContentEvent | ErrorEvent | DoneEvent]:
        """Stream chat events from the upstream gateway.

        Acquires the concurrency semaphore before sending. On nonce-invalid
        responses (401/403 HTTP, raised ``GatewayError`` with code
        ``nonce_invalid``, or an SSE ``ErrorEvent`` whose
        code/error_type indicates a stale nonce) clears the cached config,
        refreshes under the lock, and retries exactly once. The recovered
        stream is yielded transparently to the caller — a nonce-invalid
        SSE ``ErrorEvent`` is never passed through to the consumer.
        """
        await self._sem.acquire()
        try:
            config = await self.ensure_ready()
            retrying = False
            while True:
                # Buffer events so we can intercept a leading nonce-invalid
                # SSE ErrorEvent before yielding anything to the caller.
                recovered: list[ContentEvent | ErrorEvent | DoneEvent] | None = None
                try:
                    async for event in self._do_stream(config, messages, image):
                        if (
                            not retrying
                            and isinstance(event, ErrorEvent)
                            and self._is_nonce_error_event(event)
                        ):
                            # Intercept nonce-invalid SSE event, drop it,
                            # refresh, and queue events from the recovered
                            # stream so we can yield them transparently.
                            self._page_config = None
                            config = await self.ensure_ready()
                            retrying = True
                            recovered = []
                            async for ev in self._do_stream(config, messages, image):
                                recovered.append(ev)
                            for ev in recovered:
                                yield ev
                            return
                        if (
                            not retrying
                            and isinstance(event, ErrorEvent)
                            and self._is_rate_limit_event(event)
                        ):
                            # Intercept rate-limit SSE event, drop it,
                            # refresh, and queue events from the recovered
                            # stream so we can yield them transparently.
                            self._page_config = None
                            config = await self.ensure_ready()
                            retrying = True
                            recovered = []
                            async for ev in self._do_stream(config, messages, image):
                                recovered.append(ev)
                            # If the recovered stream itself yields a rate-limit
                            # ErrorEvent, raise a real 429 instead of yielding
                            # a fake streaming error chunk to the client.
                            for ev in recovered:
                                if isinstance(ev, ErrorEvent) and self._is_rate_limit_event(ev):
                                    raise GatewayError(
                                        429,
                                        "Upstream rate limit exceeded",
                                        error_type="rate_limit_error",
                                        code="upstream_limit",
                                        retry_after=ev.retry_after,
                                    )
                            for ev in recovered:
                                yield ev
                            return
                        else:
                            yield event
                    return
                except GatewayError as exc:
                    if self._is_nonce_error(exc) and not retrying:
                        # Clear stale config and refresh once
                        self._page_config = None
                        config = await self.ensure_ready()
                        retrying = True
                    elif not retrying and exc.code == "upstream_limit":
                        # Rate-limit HTTP error: clear config, refresh, and retry once.
                        self._page_config = None
                        config = await self.ensure_ready()
                        retrying = True
                    else:
                        raise
                except (httpx.ConnectError, httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError, httpx.PoolTimeout) as exc:
                    if retrying:
                        raise GatewayError(
                            502,
                            "Upstream request failed",
                            error_type="upstream_error",
                            code="upstream_network_error",
                        ) from exc
                    # Transparent retry: clear config, refresh, and continue
                    self._page_config = None
                    config = await self.ensure_ready()
                    retrying = True
        finally:
            self._sem.release()

    async def close(self) -> None:
        """Close the underlying HTTP client if owned by this session."""
        if self._owns_client:
            await self._client.aclose()
        self._status = "uninitialized"

    def status(self) -> str:
        """Return current session status: 'uninitialized', 'ready', or 'error'."""
        return self._status

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _fetch_page_config(self) -> PageConfig:
        """GET the upstream page and parse its KAC_CONFIG.

        Note: ``httpx.TimeoutException`` is a subclass of ``httpx.HTTPError``,
        so it must be caught first to map timeouts to 504 (rather than 502).
        """
        page_url = self._settings.upstream_page_url
        try:
            resp = await self._client.get(page_url)
            resp.raise_for_status()
        except httpx.TimeoutException as exc:
            raise GatewayError(
                504,
                "Upstream page request timed out",
                error_type="upstream_error",
                code="upstream_timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise GatewayError(
                502,
                "Upstream page request failed",
                error_type="upstream_error",
                code="upstream_network_error",
            ) from exc

        config = parse_kac_config(resp.text, page_url)
        return config

    async def _do_stream(
        self,
        config: PageConfig,
        messages: list[dict[str, str]],
        image: str | None,
    ) -> AsyncIterator[ContentEvent | ErrorEvent | DoneEvent]:
        """POST to the ajax endpoint and stream SSE events."""
        page_url = self._settings.upstream_page_url
        headers = {
            "Content-Type": "application/json",
            "Origin": _origin_from_url(page_url),
            "Referer": page_url,
        }

        payload: dict[str, object] = {
            "nonce": config.nonce,
            "messages": messages,
            "image": image or "",
        }

        try:
            async with self._client.stream(
                "POST",
                f"{config.ajax_url}?action=kac_chat_stream",
                headers=headers,
                json=payload,
            ) as resp:
                if resp.status_code == 401 or resp.status_code == 403:
                    raise GatewayError(
                        403,
                        "Nonce invalid",
                        error_type="auth_error",
                        code="nonce_invalid",
                    )
                if resp.status_code == 429:
                    retry_after = _retry_after_from_response(resp)
                    raise GatewayError(
                        429,
                        "Upstream rate limit exceeded",
                        error_type="rate_limit_error",
                        code="upstream_limit",
                        retry_after=retry_after,
                    )
                try:
                    resp.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise GatewayError(
                        502,
                        "Upstream request failed",
                        error_type="upstream_error",
                        code="upstream_http_error",
                    ) from exc

                async for event in parse_upstream_sse(resp.aiter_lines()):
                    yield event

        except httpx.TimeoutException as exc:
            raise GatewayError(
                504,
                "Upstream request timed out",
                error_type="upstream_error",
                code="upstream_timeout",
            ) from exc
        except (httpx.ConnectError, httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError, httpx.PoolTimeout) as exc:
            # Re-raise transport errors so stream_chat can perform a transparent retry.
            raise
        except httpx.HTTPError as exc:
            raise GatewayError(
                502,
                "Upstream request failed",
                error_type="upstream_error",
                code="upstream_network_error",
            ) from exc

    def _is_nonce_error(self, exc: GatewayError) -> bool:
        """Return True if the error indicates a stale nonce."""
        return (
            exc.code == "nonce_invalid"
            or exc.error_type == "nonce_invalid"
            or exc.status_code in (401, 403)
            or (exc.error_type == "auth_error" and "nonce" in exc.message.lower())
        )

    def _is_nonce_error_event(self, event: ErrorEvent) -> bool:
        """Return True if an SSE ErrorEvent indicates a stale nonce."""
        return (
            event.error_type == "nonce_invalid"
            or "nonce_invalid" in (event.message or "").lower()
            or "invalid nonce" in (event.message or "").lower()
        )

    def _is_rate_limit_event(self, event: ErrorEvent) -> bool:
        """Return True if an SSE ErrorEvent indicates a rate-limit condition."""
        msg = (event.message or "").lower()
        return (
            event.error_type in ("limit", "rate_limit", "rate_limit_error")
            or "limit" in msg
            or "please wait" in msg
            or "too quickly" in msg
            or "sending messages too quickly" in msg
        )


def _origin_from_url(url: str) -> str:
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}"


def _retry_after_from_response(resp: httpx.Response) -> int | None:
    """Extract Retry-After header as int, or None if absent/invalid."""
    val = resp.headers.get("Retry-After") or resp.headers.get("retry-after")
    if val:
        try:
            return int(val)
        except ValueError:
            pass
    return None