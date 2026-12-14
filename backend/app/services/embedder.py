"""Remote Gemini query embeddings for the backend (no local model, no torch).

The stored 1024-d halfvec vectors are produced by the same ``gemini-embedding-001``
model at ``outputDimensionality=1024`` via NB3. Queries use ``RETRIEVAL_QUERY`` and
documents were indexed with ``RETRIEVAL_DOCUMENT``. Gemini returns non-normalized
vectors for dimensions other than 3072, so every result is L2-normalized here.

* Authentication: ``LLM_API_KEY`` via the ``x-goog-api-key`` header only.
* Caching, a short failure cooldown, timeouts and bad-payload handling are local.
* Any failure returns ``None`` so hybrid retrieval automatically falls back to
  PostgreSQL FTS with reason ``embedding_unavailable``.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections import OrderedDict

import httpx

from app.config import (
    DEFAULT_GEMINI_API_BASE_URL,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    Settings,
)

log = logging.getLogger("app.embedder")

EXPECTED_DIM = DEFAULT_EMBEDDING_DIM
EXPECTED_MODEL = DEFAULT_EMBEDDING_MODEL
TASK_QUERY = "RETRIEVAL_QUERY"
_CACHE_LIMIT = 256


def _error_summary(payload: object) -> str:
    if isinstance(payload, dict):
        err = payload.get("error", payload)
        if isinstance(err, dict):
            status = err.get("status")
            message = err.get("message") or err
            text = str(message)
            if status and status not in text:
                text = f"{status}: {text}"
        else:
            text = str(err)
    else:
        text = str(payload)
    return " ".join(text.split())[:300]


def parse_embedding(payload: object, *, expected_dim: int = EXPECTED_DIM) -> tuple[float, ...]:
    """Extract one L2-normalized vector from a Gemini EmbedContentResponse."""
    if isinstance(payload, dict):
        if payload.get("error") is not None:
            raise ValueError(f"Gemini embedding error: {_error_summary(payload)}")
        embedding = payload.get("embedding")
        if isinstance(embedding, dict):
            payload = embedding
        elif isinstance(embedding, list):
            payload = embedding
        elif isinstance(payload.get("embeddings"), list) and payload["embeddings"]:
            first = payload["embeddings"][0]
            if isinstance(first, dict) and "values" in first:
                payload = first
        if isinstance(payload, dict):
            payload = payload.get("values")
    if not isinstance(payload, (list, tuple)):
        raise ValueError("Gemini embedding response has no values array")
    if len(payload) != expected_dim:
        raise ValueError(f"embedding dim {len(payload)} != expected {expected_dim}")
    try:
        values = tuple(float(item) for item in payload)
    except (TypeError, ValueError) as exc:
        raise ValueError("embedding contains non-numeric values") from exc
    if not all(math.isfinite(item) for item in values):
        raise ValueError("embedding contains NaN or infinity")
    norm = math.sqrt(math.fsum(item * item for item in values))
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError("embedding has zero or non-finite norm")
    return tuple(item / norm for item in values)


def _response_detail(response: httpx.Response) -> str:
    try:
        return _error_summary(response.json())
    except ValueError:
        return " ".join(response.text.split())[:300] or response.reason_phrase


class Embedder:
    """Async Gemini Developer API client for gemini-embedding-001 query vectors."""

    def __init__(self, settings: Settings, *, client: httpx.AsyncClient | None = None):
        self._settings = settings
        self._api_key = settings.llm_api_key_value
        self._model = (settings.embedding_model or EXPECTED_MODEL).strip()
        self._dim = int(settings.embedding_dimensions)
        base = (settings.gemini_api_base_url or DEFAULT_GEMINI_API_BASE_URL).strip().rstrip("/")
        self._url = f"{base}/models/{self._model}:embedContent"
        self._timeout_sec = float(settings.embed_timeout_sec)
        self._cooldown_sec = float(settings.embed_cooldown_sec)
        self._client = client
        self._owns_client = client is None
        self._client_lock = asyncio.Lock()
        self._error: str | None = None
        self._next_retry = 0.0
        self._cache: OrderedDict[str, tuple[float, ...]] = OrderedDict()

    def _config_error(self) -> str | None:
        if not self._settings.embeddings_enabled:
            return None
        if not self._api_key:
            return "LLM_API_KEY is not configured"
        return None

    def status(self) -> dict:
        config_error = self._config_error()
        error = self._error or config_error
        if not self._settings.embeddings_enabled:
            state = "disabled"
        elif error:
            state = "error"
        else:
            state = "ready"
        return {
            "provider": "gemini",
            "state": state,
            "model": self._model,
            "endpoint": self._url,
            "dim": self._dim,
            "task_type": TASK_QUERY,
            "error": error,
        }

    async def warmup(self) -> None:
        """Configuration check only; no network request or model load at startup."""
        if not self._settings.embeddings_enabled:
            log.info("remote embeddings disabled; PostgreSQL FTS only")
            return
        config_error = self._config_error()
        if config_error:
            self._error = self._error or config_error
            log.warning("remote embedder unavailable (%s); PostgreSQL FTS fallback active", config_error)
            return
        log.info("remote embedder ready: provider=gemini model=%s dim=%d timeout=%.1fs",
                 self._model, self._dim, self._timeout_sec)

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is not None:
            return self._client
        async with self._client_lock:
            if self._client is None:
                self._client = httpx.AsyncClient(
                    timeout=httpx.Timeout(self._timeout_sec),
                    follow_redirects=True,
                )
        return self._client

    def _fail(self, message: str) -> None:
        self._error = message[:400]
        self._next_retry = time.monotonic() + self._cooldown_sec
        log.warning("remote embedding unavailable (%s); falling back to PostgreSQL FTS", self._error)

    async def encode(self, text: str) -> tuple[float, ...] | None:
        """Return a unit-length Gemini query vector, or None to trigger FTS fallback."""
        if not text.strip() or not self._settings.embeddings_enabled:
            return None
        config_error = self._config_error()
        if config_error:
            self._error = self._error or config_error
            return None

        cached = self._cache.get(text)
        if cached is not None:
            self._cache.move_to_end(text)
            return cached
        if time.monotonic() < self._next_retry:
            return None

        payload = {
            "model": f"models/{self._model}",
            "content": {"parts": [{"text": text}]},
            "taskType": TASK_QUERY,
            "outputDimensionality": self._dim,
        }
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        try:
            client = await self._ensure_client()
            response = await client.post(self._url, json=payload, headers=headers,
                                         timeout=self._timeout_sec)
        except httpx.TimeoutException:
            self._fail(f"embedding request timed out after {self._timeout_sec:g}s")
            return None
        except httpx.HTTPError as exc:
            self._fail(f"Gemini embedding request failed: {type(exc).__name__}: {exc}")
            return None
        except Exception as exc:  # noqa: BLE001 - never let embedding failure break chat retrieval
            self._fail(f"embedding client error: {type(exc).__name__}: {exc}")
            return None

        if response.status_code >= 400:
            self._fail(f"Gemini embedding HTTP {response.status_code}: {_response_detail(response)}")
            return None
        try:
            vector = parse_embedding(response.json(), expected_dim=self._dim)
        except (ValueError, TypeError) as exc:
            self._fail(f"invalid Gemini embedding response: {exc}")
            return None

        self._error = None
        self._next_retry = 0.0
        self._cache[text] = vector
        if len(self._cache) > _CACHE_LIMIT:
            self._cache.popitem(last=False)
        return vector

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None


def vector_literal(vector: tuple[float, ...] | list[float]) -> str:
    """pgvector text literal, same format M3 used (`[...]::halfvec`)."""
    return "[" + ",".join(f"{x:.6g}" for x in vector) + "]"


__all__ = ["EXPECTED_DIM", "EXPECTED_MODEL", "Embedder", "TASK_QUERY", "parse_embedding", "vector_literal"]
