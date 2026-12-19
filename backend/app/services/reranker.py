"""Remote Jina reranker for the lightweight Cloud Run / Render image.

No local cross-encoder is loaded (no torch / sentence-transformers). When
``RERANK_ENABLED`` and ``JINA_API_KEY`` are both present, hybrid verse candidates
are re-ranked with Jina ``jina-reranker-v2-base-multilingual`` over HTTPS. Every
failure (missing key, timeout, 4xx/5xx, 429, malformed JSON) falls back to the RRF
order and marks the run degraded — never fatal.
"""
from __future__ import annotations

import logging
from typing import Protocol

import httpx

from app.config import Settings
from app.models import VerseOut
from app.services.commentary_context import commentary_excerpt

log = logging.getLogger("app.reranker")


class Reranker(Protocol):
    enabled: bool

    def status(self) -> dict: ...

    async def rerank(self, query: str, candidates: list[VerseOut]) -> list[VerseOut]: ...


class NoopReranker:
    enabled = False

    def __init__(self, *, requested: bool = False):
        self._requested = requested

    def status(self) -> dict:
        return {
            "enabled": False,
            "state": "disabled",
            "provider": "jina",
            "model": None,
            "error": "Jina reranker is not enabled" if self._requested else None,
        }

    async def rerank(self, query: str, candidates: list[VerseOut]) -> list[VerseOut]:
        return candidates


class JinaReranker:
    """Async Jina reranker; stateless between requests, lazily opens its client."""

    def __init__(self, settings: Settings, *, client: httpx.AsyncClient | None = None):
        self._settings = settings
        self._api_key = settings.jina_api_key_value
        self._model = settings.rerank_model
        self._url = settings.rerank_url
        self._timeout_sec = float(settings.rerank_timeout_sec)
        self._client = client
        self._owns_client = client is None
        self._error: str | None = None

    @property
    def enabled(self) -> bool:
        return bool(self._settings.rerank_enabled and self._api_key)

    def status(self) -> dict:
        if not self.enabled:
            return {"enabled": False, "state": "disabled", "provider": "jina",
                    "model": self._model, "error": None}
        return {"enabled": True, "state": "ok", "provider": "jina",
                "model": self._model, "error": self._error}

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout_sec),
                follow_redirects=True,
            )
        return self._client

    async def rerank(self, query: str, candidates: list[VerseOut]) -> list[VerseOut]:
        if not candidates or not self.enabled:
            return candidates
        documents = []
        for verse in candidates:
            document = " ".join(verse.text_diacritized.split())
            excerpt = commentary_excerpt(verse)
            if excerpt:
                document = f"{document}\nشرح مختصر للآية: {excerpt}"
            documents.append(document)
        payload = {
            "model": self._model,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        try:
            client = await self._ensure_client()
            response = await client.post(self._url, json=payload, headers=headers,
                                         timeout=self._timeout_sec)
            if response.status_code >= 400:
                detail = _detail(response)
                raise RuntimeError(f"HTTP {response.status_code}: {detail}")
            data = response.json()
        except Exception as exc:  # noqa: BLE001 - reranking is never fatal
            self._error = f"{type(exc).__name__}: {exc}"[:300]
            log.warning("Jina reranker failed; keeping RRF order (%s)", self._error)
            return candidates

        results = data.get("results") if isinstance(data, dict) else None
        if not isinstance(results, list):
            self._error = "invalid rerank response (no results list)"
            log.warning("Jina reranker returned no results; keeping RRF order")
            return candidates

        ranked: list[VerseOut] = []
        seen: set[int] = set()
        for item in sorted(results, key=lambda r: float(r.get("relevance_score", 0.0)), reverse=True):
            index = item.get("index")
            if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(candidates):
                if index not in seen:
                    seen.add(index)
                    ranked.append(candidates[index])
        for index, candidate in enumerate(candidates):
            if index not in seen:
                seen.add(index)
                ranked.append(candidate)
        self._error = None
        return ranked

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None


def _detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return " ".join(response.text.split())[:200] or response.reason_phrase
    if isinstance(payload, dict):
        err = payload.get("error") or payload.get("detail") or payload
        text = str(err if not isinstance(err, dict) else (err.get("message") or err))
        return " ".join(text.split())[:200]
    return " ".join(str(payload).split())[:200]


def build_reranker(settings: Settings) -> Reranker:
    """Jina reranker when configured; otherwise a no-op that preserves RRF order."""
    if settings.rerank_enabled and settings.jina_api_key_value:
        log.info("Jina reranker enabled: model=%s", settings.rerank_model)
        return JinaReranker(settings)
    if settings.rerank_enabled:
        log.warning("RERANK_ENABLED is true but JINA_API_KEY is missing; using RRF order")
        return NoopReranker(requested=True)
    return NoopReranker(requested=False)


__all__ = ["JinaReranker", "NoopReranker", "Reranker", "build_reranker"]
