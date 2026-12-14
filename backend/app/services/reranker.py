"""Reranking is disabled in the lightweight Cloud Run / Render image.

RRF already orders candidates well. The previous local cross-encoder needed
torch + sentence-transformers (~2.3 GB model, several GB RAM), which contradicts
the <300 MB memory target. Those packages are no longer installed, so this build
always keeps the RRF order. `RERANK_ENABLED=true` is accepted for compatibility
but reported as unavailable in /healthz.
"""
from __future__ import annotations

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

    def __init__(self, *, requested: bool = False):
        self._requested = requested

    def status(self) -> dict:
        return {
            "enabled": False,
            "model": None,
            "error": "local cross-encoder is not installed in the lightweight image" if self._requested else None,
        }

    async def rerank(self, query: str, candidates: list[VerseOut]) -> list[VerseOut]:
        return candidates


def build_reranker(settings: Settings) -> NoopReranker:
    if settings.rerank_enabled:
        log.warning("RERANK_ENABLED is ignored: local cross-encoder is not installed; using RRF order")
        return NoopReranker(requested=True)
    return NoopReranker(requested=False)


__all__ = ["NoopReranker", "Reranker", "build_reranker"]
