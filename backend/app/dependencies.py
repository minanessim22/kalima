"""FastAPI dependencies: services access, API key auth, chat rate limiting."""
from __future__ import annotations

import asyncio
import hmac
import time
from collections import defaultdict, deque

from fastapi import Header, HTTPException, Request, status

from app.config import Settings
from app.services.container import Services


def get_services(request: Request) -> Services:
    return request.app.state.services


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"code": "unauthorized", "message_ar": "مفتاح الوصول غلط أو ناقص."},
    )


async def require_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Optional shared secret. When API_KEY is unset the endpoint stays open (dev/demo)."""
    settings: Settings = request.app.state.settings
    if not settings.api_key:
        return
    expected = settings.api_key.get_secret_value().strip()
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise _unauthorized()


class RateLimiter:
    """Per-client sliding window for the chat endpoint (abuse protection, no Redis)."""

    def __init__(self, per_minute: int):
        self._limit = max(0, int(per_minute))
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def allow(self, key: str) -> bool:
        if self._limit <= 0:
            return True
        now = time.monotonic()
        async with self._lock:
            window = self._hits[key]
            while window and now - window[0] >= 60.0:
                window.popleft()
            if len(window) >= self._limit:
                return False
            window.append(now)
            if len(self._hits) > 10_000:  # cheap memory bound
                for stale_key in [k for k, v in self._hits.items() if not v][:1000]:
                    self._hits.pop(stale_key, None)
            return True


def _client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client is not None:
        return request.client.host
    return "unknown"


async def enforce_chat_rate_limit(request: Request) -> None:
    limiter: RateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        return
    if not await limiter.allow(_client_key(request)):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={"code": "rate_limited", "message_ar": "بعثت رسائل كتير في وقت قصير، استنى دقيقة وجرّب تاني."},
        )


__all__ = [
    "RateLimiter",
    "enforce_chat_rate_limit",
    "get_services",
    "get_settings_dep",
    "require_api_key",
]
