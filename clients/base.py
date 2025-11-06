import os
import random
import asyncio
from typing import Any, Dict, Optional

import httpx


_DEFAULT_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
_DEFAULT_TIMEOUT_CONNECT = float(os.getenv("OPENROUTER_TIMEOUT_CONNECT", "5"))
_DEFAULT_TIMEOUT_READ = float(os.getenv("OPENROUTER_TIMEOUT_READ", "60"))
_DEFAULT_TIMEOUT_WRITE = float(os.getenv("OPENROUTER_TIMEOUT_WRITE", "30"))
_DEFAULT_TIMEOUT_POOL = float(os.getenv("OPENROUTER_TIMEOUT_POOL", "5"))

_DEFAULT_MAX_CONNECTIONS = int(os.getenv("OPENROUTER_MAX_CONNECTIONS", "100"))
_DEFAULT_MAX_KEEPALIVE = int(os.getenv("OPENROUTER_MAX_KEEPALIVE_CONNECTIONS", "32"))
_DEFAULT_KEEPALIVE_EXPIRY = float(os.getenv("OPENROUTER_KEEPALIVE_EXPIRY_SECONDS", "90"))

_DEFAULT_MAX_RETRIES = int(os.getenv("OPENROUTER_MAX_RETRIES", "2"))
_DEFAULT_BACKOFF_MS = int(os.getenv("OPENROUTER_RETRY_BACKOFF_MS", "200"))

# Retryable HTTP statuses for short, bounded retries
_RETRYABLE_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class BaseClient:
    """
    Base OpenAI-compatible HTTP client with connection pooling, retries, and backoff.
    Provides shared infrastructure for chat completions and responses APIs.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = _DEFAULT_BASE_URL,
        *,
        http2: bool = True,
        max_connections: int = _DEFAULT_MAX_CONNECTIONS,
        max_keepalive_connections: int = _DEFAULT_MAX_KEEPALIVE,
        keepalive_expiry: float = _DEFAULT_KEEPALIVE_EXPIRY,
        timeout_connect: float = _DEFAULT_TIMEOUT_CONNECT,
        timeout_read: float = _DEFAULT_TIMEOUT_READ,
        timeout_write: float = _DEFAULT_TIMEOUT_WRITE,
        timeout_pool: float = _DEFAULT_TIMEOUT_POOL,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        backoff_ms: int = _DEFAULT_BACKOFF_MS,
    ) -> None:
        if not api_key:
            raise ValueError("API key is required")

        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._max_retries = max(0, max_retries)
        self._backoff_ms = max(0, backoff_ms)

        limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive_connections,
            keepalive_expiry=keepalive_expiry,
        )

        timeout = httpx.Timeout(
            connect=timeout_connect,
            read=timeout_read,
            write=timeout_write,
            pool=timeout_pool,
        )

        default_headers = self._build_headers()

        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers=default_headers,
            timeout=timeout,
            limits=limits,
            http2=http2,
        )

    def _build_headers(self) -> Dict[str, str]:
        """Build default HTTP headers including authorization and optional site/app headers."""
        headers: Dict[str, str] = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        site = os.getenv("OPENROUTER_SITE_URL")
        app = os.getenv("OPENROUTER_APP_NAME")
        if site:
            headers["HTTP-Referer"] = site
        if app:
            headers["X-Title"] = app
        return headers

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        try:
            await self._client.aclose()
        except Exception:
            pass

    # --- Core request with simple retries ----------------------------------------------------
    async def _request(self, method: str, path: str, *, json_body: Dict[str, Any]) -> httpx.Response:
        """
        Make HTTP request with exponential backoff retry logic.
        
        Retries on network errors and retryable HTTP status codes.
        """
        url = path if path.startswith("/") else f"/{path}"
        attempt = 0

        while True:
            try:
                resp = await self._client.request(method, url, json=json_body)
                if resp.status_code in _RETRYABLE_STATUSES and attempt < self._max_retries:
                    delay = self._retry_delay_ms(resp, attempt) / 1000.0
                    await asyncio.sleep(delay)
                    attempt += 1
                    continue
                resp.raise_for_status()
                return resp
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as e:
                if attempt >= self._max_retries:
                    raise
                delay = self._retry_delay_ms(None, attempt) / 1000.0
                await asyncio.sleep(delay)
                attempt += 1
            except httpx.HTTPStatusError:
                # Non-retriable or out-of-retries
                raise
            except Exception as e:  # Unexpected
                if attempt >= self._max_retries:
                    raise
                delay = self._retry_delay_ms(None, attempt) / 1000.0
                await asyncio.sleep(delay)
                attempt += 1

    def _retry_delay_ms(self, resp: Optional[httpx.Response], attempt: int) -> int:
        """
        Calculate retry delay with exponential backoff and jitter.
        
        Respects Retry-After header if present, otherwise uses exponential backoff.
        """
        if resp is not None:
            ra = resp.headers.get("Retry-After")
            if ra:
                try:
                    # Retry-After can be seconds
                    seconds = float(ra)
                    return max(int(seconds * 1000), self._backoff_ms)
                except Exception:
                    pass
        # Exponential backoff with jitter
        base = self._backoff_ms * (2 ** attempt)
        # Add small random jitter (0..25% of base) to reduce thundering herds
        jitter_max = max(1, int(base * 0.25))
        return base + random.randint(0, jitter_max)

