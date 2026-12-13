"""Lazy bge-m3 embedder for query vectors.

The database stores 1024-dim `halfvec` embeddings produced by `BAAI/bge-m3`
(M3 notebook), so the query encoder must be the same model. Memory measures for
HF Spaces free CPU (2 vCPU / 16 GB):
  * fp32 bge-m3 is ~2.3 GB of weights; the Docker image pre-downloads it so
    cold starts load from disk instead of the network;
  * `torch.set_num_threads(2)` and `max_seq_length=256` bound CPU/RAM usage;
  * a small LRU cache absorbs repeated greetings/short prefixes.
If loading or inference fails, `encode()` returns None and retrieval degrades to
Postgres full-text search only instead of failing the chat.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from collections import OrderedDict

from app.config import Settings

log = logging.getLogger("app.embedder")

EXPECTED_DIM = 1024
_CACHE_LIMIT = 256


class Embedder:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._model = None
        self._error: str | None = None
        self._next_retry = 0.0
        self._lock = asyncio.Lock()
        self._cache: OrderedDict[str, tuple[float, ...]] = OrderedDict()

    def status(self) -> dict:
        state = "disabled" if not self._settings.embeddings_enabled else (
            "ready" if self._model is not None else ("error" if self._error else "unloaded")
        )
        return {"state": state, "model": self._settings.embedding_model,
                "dim": EXPECTED_DIM, "error": self._error}

    async def warmup(self) -> None:
        if not self._settings.embeddings_enabled:
            return
        try:
            await self._load()
        except Exception:  # noqa: BLE001 - warmup must not crash the app
            log.exception("embedder warmup failed; retrieval will fall back to FTS")

    def _load_sync(self):
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(self._settings.torch_threads)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        model = SentenceTransformer(self._settings.embedding_model, device="cpu")
        model.max_seq_length = self._settings.embedding_max_seq_len
        model.eval()
        return model

    async def _load(self):
        if self._model is not None:
            return self._model
        if not self._settings.embeddings_enabled:
            return None
        if time.monotonic() < self._next_retry:
            return None
        async with self._lock:
            if self._model is not None:
                return self._model
            try:
                self._model = await asyncio.to_thread(self._load_sync)
                self._error = None
                log.info("embedder loaded: %s (max_seq_len=%d, threads=%d)",
                         self._settings.embedding_model,
                         self._settings.embedding_max_seq_len,
                         self._settings.torch_threads)
            except Exception as exc:  # noqa: BLE001 - degradation is the designed behaviour
                self._error = f"{type(exc).__name__}: {exc}"
                self._next_retry = time.monotonic() + 300.0
                log.error("embedder unavailable (%s); retrieval will use FTS only", self._error)
        return self._model

    @staticmethod
    def _encode_sync(model, text: str) -> tuple[float, ...]:
        vector = model.encode(
            [text],
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        values = tuple(float(x) for x in vector.tolist())
        if len(values) != EXPECTED_DIM:
            raise ValueError(f"embedding dim {len(values)} != expected {EXPECTED_DIM}")
        return values

    async def encode(self, text: str) -> tuple[float, ...] | None:
        if not text.strip():
            return None
        cached = self._cache.get(text)
        if cached is not None:
            self._cache.move_to_end(text)
            return cached

        model = await self._load()
        if model is None:
            return None
        try:
            vector = await asyncio.wait_for(
                asyncio.to_thread(self._encode_sync, model, text),
                timeout=self._settings.embed_timeout_sec,
            )
        except asyncio.TimeoutError:
            self._error = f"embedding timed out after {self._settings.embed_timeout_sec}s"
            log.error("%s", self._error)
            return None
        except Exception as exc:  # noqa: BLE001 - keep retrieval alive via FTS
            self._error = f"{type(exc).__name__}: {exc}"
            log.exception("embedding failed; retrieval will use FTS only")
            return None

        self._cache[text] = vector
        if len(self._cache) > _CACHE_LIMIT:
            self._cache.popitem(last=False)
        return vector


def vector_literal(vector: tuple[float, ...] | list[float]) -> str:
    """pgvector text literal, same format M3 used (`[...]::halfvec`)."""
    return "[" + ",".join(f"{x:.6g}" for x in vector) + "]"


__all__ = ["EXPECTED_DIM", "Embedder", "vector_literal"]
