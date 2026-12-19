"""Concise, bounded commentary context shared by reranker and LLM prompt."""
from __future__ import annotations

from app.models import VerseOut

COMMENTARY_CONTEXT_CHARS = 280


def commentary_excerpt(verse: VerseOut, *, limit: int = COMMENTARY_CONTEXT_CHARS) -> str:
    """First non-empty father commentary, whitespace-normalised and bounded."""
    for commentary in verse.commentaries:
        text = " ".join((commentary.content or "").split())
        if not text:
            continue
        if len(text) > limit:
            return text[:limit].rstrip() + "…"
        return text
    return ""


__all__ = ["COMMENTARY_CONTEXT_CHARS", "commentary_excerpt"]
