"""Optional cross-encoder reranker, disabled by default for free CPU Spaces.

RRF already orders candidates well. Turning on `BAAI/bge-reranker-v2-m3` costs
another ~2.3 GB of RAM and a few seconds of CPU per request, so it stays off
unless RERANK_ENABLED=true. Any load/inference failure disables it for the
process and the caller keeps the RRF order.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Protocol

from app.config import Settings
from app.models import VerseOut

log = logging.getLogger("app.reranker")


class Reranker(Protocol):
    enabled: bool

    def status(self) -> dict: ...

    async def rerank(self, query: str, candidates: list[VerseOut]) -> list[VerseOut]: ...


class NoopReranker:
    enabled = False

    def status(self) -> dict:
        return {"enabled": False, "model": None, "error": None}

    async def rerank(self, query: str, candidates: list[VerseOut]) -> list[VerseOut]:
        return candidates


class CrossEncoderReranker:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._model = None
        self._error: str | None = None
        self._failed = False
        self.enabled = settings.rerank_enabled
        self._lock = asyncio.Lock()

    def status(self) -> dict:
        return {
            "enabled": self.enabled,
            "model": self._settings.rerank_model if self.enabled else None,
            "loaded": self._model is not None,
            "error": self._error,
        }

    def _load_sync(self):
        import torch
        from sentence_transformers import CrossEncoder

        torch.set_num_threads(self._settings.torch_threads)
        return CrossEncoder(self._settings.rerank_model, device="cpu", max_length=512)

    async def _ensure_model(self):
        if not self.enabled or self._failed:
            return None
        if self._model is not None:
            return self._model
        async with self._lock:
            if self._model is not None:
                return self._model
            try:
                self._model = await asyncio.to_thread(self._load_sync)
                log.info("reranker loaded: %s", self._settings.rerank_model)
            except Exception as exc:  # noqa: BLE001 - reranking is best-effort
                self._failed = True
                self._error = f"{type(exc).__name__}: {exc}"
                log.error("reranker disabled after load failure (%s)", self._error)
        return self._model

    @staticmethod
    def _predict_sync(model, pairs: list[tuple[str, str]]) -> list[float]:
        scores = model.predict(pairs, batch_size=8, show_progress_bar=False)
        return [float(score) for score in scores]

    async def rerank(self, query: str, candidates: list[VerseOut]) -> list[VerseOut]:
        model = await self._ensure_model()
        if model is None or len(candidates) < 2:
            return candidates
        cutoff = max(1, min(len(candidates), self._settings.rerank_candidates))
        pool = candidates[:cutoff]
        pairs = [(query, verse.text_diacritized) for verse in pool]
        try:
            scores = await asyncio.to_thread(self._predict_sync, model, pairs)
        except Exception as exc:  # noqa: BLE001 - fall back to RRF order
            self._failed = True
            self._error = f"{type(exc).__name__}: {exc}"
            log.exception("reranker inference failed; using RRF order")
            return candidates
        ranked = sorted(zip(pool, scores), key=lambda item: item[1], reverse=True)
        reordered = [verse.model_copy(update={"score": round(float(score), 4)}) for verse, score in ranked]
        reordered.extend(candidates[cutoff:])
        return reordered


def build_reranker(settings: Settings) -> NoopReranker | CrossEncoderReranker:
    if settings.rerank_enabled:
        return CrossEncoderReranker(settings)
    return NoopReranker()


__all__ = ["CrossEncoderReranker", "NoopReranker", "Reranker", "build_reranker"]
