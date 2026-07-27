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


_KAC_ASSIGN_PATTERN = re.compile(
    r"var\s+KAC_CONFIG\s*=\s*(?=\{)",
    re.DOTALL,
)

# Browser-like headers. The real client is a browser on the kimi-ai.chat page
# (see HAR): WordPress/Cloudflare in front of admin-ajax.php can reject
# requests that lack a plausible User-Agent, so we always send one.
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/150.0.0.0 Safari/537.36 Edg/150.0.0.0"
)
_ACCEPT_LANGUAGE = "zh-CN,zh;q=0.9,en;q=0.8,en-US;q=0.7"


def _extract_json_object(text: str, start: int) -> str | None:
    """Return the balanced ``{...}`` object beginning at ``start``.

    Brace counting is string-aware, so semicolons, braces, and escaped quotes
    inside JSON string values do not terminate the object early. Returns None
    if the object is unbalanced.
    """
    if start >= len(text) or text[start] != "{":
        return None

    depth = 0
    in_string = False
    escaped = False

    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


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
    match = _KAC_ASSIGN_PATTERN.search(html)
    raw = _extract_json_object(html, match.end()) if match else None
    if raw is None:
        raise GatewayError(
            502,
            "KAC_CONFIG not found on upstream page",
            error_type="upstream_error",
            code="invalid_upstream_page",
        )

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
        headers = {
            "User-Agent": _USER_AGENT,
            "Accept": (
                "text/html,application/xhtml+xml,application/xml;q=0.9,"
                "image/avif,image/webp,*/*;q=0.8"
            ),
            "Accept-Language": _ACCEPT_LANGUAGE,
            "Upgrade-Insecure-Requests": "1",
        }
        try:
            resp = await self._client.get(page_url, headers=headers, follow_redirects=True)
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
        # Header set mirrors the browser request captured in the HAR.
        headers = {
            "Content-Type": "application/json",
            "Accept": "*/*",
            "Accept-Language": _ACCEPT_LANGUAGE,
            "User-Agent": _USER_AGENT,
            "Origin": _origin_from_url(page_url),
            "Referer": page_url,
            "Sec-Fetch-Site": "same-origin",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Dest": "empty",
        }

        payload: dict[str, object] = {
            "nonce": config.nonce,
            "messages": messages,
            "image": image or "",
        }

        ajax_url = self._settings.upstream_ajax_url or config.ajax_url

        try:
            async with self._client.stream(
                "POST",
                f"{ajax_url}?action=kac_chat_stream",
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
        """Return True if an SSE ErrorEvent indicates a stale nonce.

        The live upstream does not use an HTTP status or a machine-readable
        code for this: a rejected nonce comes back as HTTP 200 carrying
        ``{"error": "Your session expired. Please refresh the page and try
        again."}``. That wording is matched explicitly (verified against the
        real endpoint) alongside the generic nonce spellings.
        """
        msg = (event.message or "").lower()
        return (
            event.error_type == "nonce_invalid"
            or "nonce_invalid" in msg
            or "invalid nonce" in msg
            or "session expired" in msg
            or "refresh the page" in msg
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