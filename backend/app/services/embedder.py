"""Remote bge-m3 query embeddings through Hugging Face Inference API.

The database already holds 1024-dim normalized `halfvec` embeddings produced by
`BAAI/bge-m3` (M3 notebook). The backend does NOT load PyTorch or a local model:
it sends the normalized query to the Hugging Face Inference API over async HTTP.

* Same model / same 1024 dimensions as the indexed vectors -> no re-indexing.
* `HF_TOKEN` is required; the token is never logged or exposed in `/healthz`.
* Timeouts, HTTP errors, auth/config failures and malformed responses return
  ``None`` so hybrid retrieval automatically falls back to PostgreSQL FTS.
* A short cooldown avoids paying the timeout on every request during an outage.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections import OrderedDict

import httpx

from app.config import DEFAULT_HF_EMBEDDING_URL, Settings

log = logging.getLogger("app.embedder")

EXPECTED_DIM = 1024
_CACHE_LIMIT = 256


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _first_vector(value: object, depth: int = 0) -> list:
    """Pick the sentence vector from flat, nested-batch or token-level output.

    HF feature-extraction output for a single input can be:
      * [1024 floats]                      -> pooled vector
      * [[1024 floats]]                    -> one pooled row
      * [[tokens...], [1024 floats], ...]  -> token-level matrix; BGE-M3 dense
        embedding is the first (CLS) token, so the first row is selected
      * [[[1024 floats], ...]]             -> batch wrapper around the above
    """
    if depth > 6 or not isinstance(value, list) or not value:
        raise ValueError("empty or non-list embedding payload")
    first = value[0]
    if _is_number(first):
        return value
    if isinstance(first, list):
        if first and all(_is_number(item) for item in first):
            return first
        return _first_vector(first, depth + 1)
    raise ValueError("embedding payload contains non-numeric values")


def _error_summary(payload: object) -> str:
    if isinstance(payload, dict):
        err = payload.get("error") or payload.get("message") or payload
    else:
        err = payload
    text = err if isinstance(err, str) else json.dumps(err, ensure_ascii=False)
    return " ".join(text.split())[:300]


def parse_embedding(payload: object, *, expected_dim: int = EXPECTED_DIM) -> tuple[float, ...]:
    """Return one L2-normalized embedding vector; raise ValueError on bad shape."""
    if isinstance(payload, dict):
        if payload.get("error") is not None:
            raise ValueError(f"HF Inference error: {_error_summary(payload)}")
        for key in ("embedding", "embeddings"):
            if key in payload:
                return parse_embedding(payload[key], expected_dim=expected_dim)
        data = payload.get("data")
        if isinstance(data, list) and data:
            first = data[0]
            if isinstance(first, dict) and "embedding" in first:
                return parse_embedding(first["embedding"], expected_dim=expected_dim)
        raise ValueError("embedding response object contains no vector")
    raw = _first_vector(payload)
    if len(raw) != expected_dim:
        raise ValueError(f"embedding dim {len(raw)} != expected {expected_dim}")
    try:
        values = tuple(float(item) for item in raw)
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
    """Async Hugging Face router client for BAAI/bge-m3 query vectors."""

    def __init__(self, settings: Settings, *, client: httpx.AsyncClient | None = None):
        self._settings = settings
        self._token = settings.hf_token_value
        self._url = (settings.hf_embedding_url or DEFAULT_HF_EMBEDDING_URL).strip()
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
        if not self._token:
            return "HF_TOKEN is not configured"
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
            "provider": "huggingface",
            "state": state,
            "model": self._settings.embedding_model,
            "endpoint": self._url,
            "dim": EXPECTED_DIM,
            "error": error,
        }

    async def warmup(self) -> None:
        """Configuration check only; no network call and no model load at startup."""
        if not self._settings.embeddings_enabled:
            log.info("remote embeddings disabled; PostgreSQL FTS only")
            return
        config_error = self._config_error()
        if config_error:
            self._error = self._error or config_error
            log.warning("remote embedder unavailable (%s); PostgreSQL FTS fallback active", config_error)
            return
        log.info("remote embedder ready: model=%s endpoint=%s timeout=%.1fs",
                 self._settings.embedding_model, self._url, self._timeout_sec)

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
        """Return a unit-length 1024-dim query vector, or None to trigger FTS fallback."""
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

        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload = {"inputs": text, "normalize": True, "truncate": True}
        try:
            client = await self._ensure_client()
            response = await client.post(self._url, json=payload, headers=headers,
                                         timeout=self._timeout_sec)
        except httpx.TimeoutException:
            self._fail(f"embedding request timed out after {self._timeout_sec:g}s")
            return None
        except httpx.HTTPError as exc:
            self._fail(f"HF Inference request failed: {type(exc).__name__}: {exc}")
            return None
        except Exception as exc:  # noqa: BLE001 - never let embedding failure break chat retrieval
            self._fail(f"embedding client error: {type(exc).__name__}: {exc}")
            return None

        if response.status_code >= 400:
            self._fail(f"HF Inference HTTP {response.status_code}: {_response_detail(response)}")
            return None
        try:
            vector = parse_embedding(response.json(), expected_dim=EXPECTED_DIM)
        except (ValueError, TypeError) as exc:
            self._fail(f"invalid HF Inference response: {exc}")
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


__all__ = ["DEFAULT_HF_EMBEDDING_URL", "EXPECTED_DIM", "Embedder", "parse_embedding", "vector_literal"]
