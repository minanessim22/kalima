"""Hybrid retrieval: Jina query vector + Postgres FTS fused with RRF.

Everything returned here is a database row. Verse text is copied verbatim from
`text_diacritized` (whitespace-normalised only), commentaries keep their father
attribution, and sermon references keep the stored timestamps.

Query vectors come from ``Embedder`` (Jina ``jina-embeddings-v3`` at 1024
dimensions). If that remote call times out or fails, the vector side is skipped
and PostgreSQL FTS still returns results; the result is marked degraded. The same
FTS-only fallback covers a vector SQL failure/timeout (for example while the HNSW
index is being rebuilt) with reason ``vector_search_failed``.
"""
from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from app.config import Settings
from app.models import CommentaryOut, SermonOut, VerseOut
from app.services.embedder import Embedder, vector_literal
from app.services.query_expansion import build_classical_query
from app.services.repository import Repository
from app.services.reranker import Reranker
from app.services.youtube import youtube_url

log = logging.getLogger("app.retrieval")

_COMMENTARY_MAX_CHARS = 1500
_SERMON_EXCERPT_CHARS = 320
_FTS_STOPWORDS = frozenset({
    "انا", "انت", "انتي", "احنا", "هم", "هي", "هو", "هذا", "هذه", "ذلك", "التي", "الذي",
    "من", "في", "على", "علي", "إلى", "الي", "اللي", "عن", "مع", "او", "أو", "ثم", "لكن", "بس", "ما", "لا",
    "لم", "لن", "قد", "كان", "كانت", "يكون", "تكون", "مش", "مفيش", "ايه", "ايش", "ليه",
    "ليش", "ازاي", "كيف", "عشان", "علشان", "كل", "هنا", "هناك", "عايز", "عاوز", "ممكن", "لازم",
})


def fts_fallback_query(query: str, *, max_terms: int = 10) -> str:
    """Turn a normalized natural-language message into a tolerant OR query.

    ``websearch_to_tsquery('simple', <whole message>)`` ANDs every word, so a
    pastoral chat message almost never matches. Only the FTS-only fallback uses
    this OR form; normal hybrid retrieval keeps the exact query for precision.
    """
    terms: list[str] = []
    for token in re.findall(r"[^\W\d_]+", query, flags=re.UNICODE):
        bare = token[1:] if len(token) > 2 and token[0] in "وفب" else token
        if len(token) < 3 or token in _FTS_STOPWORDS or bare in _FTS_STOPWORDS:
            continue
        if token not in terms:
            terms.append(token)
        if len(terms) >= max_terms:
            break
    return " OR ".join(terms) if terms else query


class RetrievalError(RuntimeError):
    """Raised when the retrieval backend fails (the graph degrades gracefully)."""


@dataclass(frozen=True, slots=True)
class RrfHit:
    key: str
    score: float
    first_seen: int


@dataclass(slots=True)
class RetrievalResult:
    verses: list[VerseOut]
    sermons: list[SermonOut]
    query: str
    degraded: bool = False
    reasons: list[str] = field(default_factory=list)

    @classmethod
    def empty(cls, query: str = "", reasons: Sequence[str] = ()) -> "RetrievalResult":
        return cls(verses=[], sermons=[], query=query, degraded=True, reasons=list(reasons))


def rrf_fuse(ranked_lists: Sequence[Sequence[str]], *, k: int = 60) -> list[RrfHit]:
    """Reciprocal Rank Fusion. Stable ordering by first appearance on ties."""
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    for ranked in ranked_lists:
        for rank, key in enumerate(ranked, start=1):
            if not key:
                continue
            if key not in first_seen:
                first_seen[key] = len(first_seen)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores, key=lambda key: (-scores[key], first_seen[key]))
    return [RrfHit(key=key, score=scores[key], first_seen=first_seen[key]) for key in ordered]


def _excerpt(text: str) -> str:
    cleaned = " ".join((text or "").split())
    return cleaned[:_SERMON_EXCERPT_CHARS]


def verse_from_row(row: dict, score: float | None = None) -> VerseOut:
    return VerseOut(
        id=str(row["id"]),
        book_code=str(row["book_code"]),
        book_name_ar=str(row.get("book_name_ar") or row["book_code"]),
        chapter=int(row["chapter"]),
        verse_num=int(row["verse_num"]),
        text_diacritized=str(row["text_diacritized"]),
        score=round(float(score), 6) if score is not None else None,
    )


def sermon_from_row(row: dict, score: float | None = None) -> SermonOut:
    start_sec = float(row["start_sec"])
    source_url = row.get("source_url") or row.get("youtube_id")
    audio_url = str(row.get("audio_url") or "").strip() or None
    return SermonOut(
        chunk_id=int(row["chunk_id"]),
        sermon_id=int(row["sermon_id"]),
        title=str(row.get("title") or ""),
        speaker=row.get("speaker"),
        audio_url=audio_url,
        start_sec=start_sec,
        end_sec=float(row["end_sec"]),
        transcript_excerpt=_excerpt(str(row.get("transcript") or "")),
        emotion_tags=[str(tag) for tag in (row.get("emotion_tags") or [])],
        topic_tags=[str(tag) for tag in (row.get("topic_tags") or [])],
        score=round(float(score), 6) if score is not None else None,
        youtube_url=youtube_url(source_url, start_sec) if source_url else None,
    )


class RetrievalService:
    def __init__(self, repository: Repository, embedder: Embedder,
                 reranker: Reranker, settings: Settings):
        self._repo = repository
        self._embedder = embedder
        self._reranker = reranker
        self._settings = settings

    def _emotions(self, labels: Sequence[str]) -> list[str]:
        valid = {"burnout", "grief", "anxiety", "guilt", "loneliness", "anger", "confusion", "gratitude"}
        return [label for label in labels[:3] if label in valid]

    async def retrieve(self, *, query_text: str,
                       emotions: Sequence[str] = (),
                       needs: Sequence[str] = ()) -> RetrievalResult:
        if not self._settings.db_configured:
            raise RetrievalError("database_not_configured")
        reasons: list[str] = []
        query = query_text.strip()
        # Embed and rerank against a short Classical/Biblical query; FTS keeps the
        # original normalized message so the fallback path is unchanged.
        pastoral_query = build_classical_query(query, emotions, needs)

        vector: tuple[float, ...] | None = None
        if self._settings.embeddings_enabled and query:
            try:
                vector = await self._embedder.encode(pastoral_query)
            except Exception as exc:  # noqa: BLE001 - remote embedder failure must degrade to FTS
                log.warning("query embedder raised %s; using PostgreSQL FTS only", type(exc).__name__)
                vector = None
            if vector is None:
                reasons.append("embedding_unavailable")

        # With no query vector, broaden FTS so a full natural-language message
        # still finds scripture/sermons instead of AND-ing every spoken word.
        fts_query = fts_fallback_query(query) if vector is None else query

        verse_rows_vector: list[dict] = []
        verse_rows_fts: list[dict] = []
        if vector is not None:
            try:
                literal = vector_literal(vector)
                verse_rows_vector = await asyncio.to_thread(
                    self._repo.search_verses_vector, literal, self._settings.vector_top_k)
            except Exception as exc:  # noqa: BLE001 - e.g. statement timeout before HNSW rebuild
                # A vector DB timeout must not discard the FTS fallback: without HNSW
                # indexes a sequential scan can exceed statement_timeout. Broaden the
                # FTS query, skip sermon vector search, and return safe degraded results.
                log.warning("verse vector search failed (%s); using PostgreSQL FTS only",
                            type(exc).__name__)
                reasons.append("vector_search_failed")
                vector = None
                fts_query = fts_fallback_query(query)
        try:
            if query:
                verse_rows_fts = await asyncio.to_thread(
                    self._repo.search_verses_fts, fts_query, self._settings.fts_top_k)
        except Exception as exc:  # noqa: BLE001 - normalize to RetrievalError
            raise RetrievalError(f"verse search failed: {type(exc).__name__}") from exc

        rows: dict[str, dict] = {}
        for row in [*verse_rows_vector, *verse_rows_fts]:
            rows.setdefault(str(row["id"]), row)
        fused = rrf_fuse(
            [[str(row["id"]) for row in verse_rows_vector],
             [str(row["id"]) for row in verse_rows_fts]],
            k=self._settings.rrf_k,
        )
        candidates = [verse_from_row(rows[hit.key], hit.score) for hit in fused if hit.key in rows]

        if self._settings.rerank_enabled and self._reranker.enabled and candidates:
            pool = candidates[: self._settings.rerank_top_k]
            try:
                # The reranker sees a concise commentary excerpt per candidate, so a
                # verse quoted out of context (ritual law, rebuke) loses to comfort.
                pool = await self._attach_commentaries(pool)
                reranked = await self._reranker.rerank(pastoral_query, pool)
                verses = reranked[: self._settings.top_verses]
            except Exception:  # noqa: BLE001 - reranking is never fatal
                log.exception("rerank failed; keeping RRF order")
                reasons.append("rerank_failed")
                verses = await self._attach_commentaries(candidates[: self._settings.top_verses])
        else:
            verses = await self._attach_commentaries(candidates[: self._settings.top_verses])

        sermons = await self._retrieve_sermons(fts_query, vector, self._emotions(emotions), reasons)
        degraded = any(reason in {"embedding_unavailable", "vector_search_failed", "rerank_failed"}
                       for reason in reasons)
        return RetrievalResult(verses=verses, sermons=sermons, query=query,
                               degraded=degraded, reasons=reasons)

    async def _attach_commentaries(self, verses: list[VerseOut]) -> list[VerseOut]:
        if not verses or self._settings.max_commentaries_per_verse <= 0:
            return verses
        verse_ids = [verse.id for verse in verses]
        try:
            rows = await asyncio.to_thread(self._repo.fetch_commentaries, verse_ids)
        except Exception:  # noqa: BLE001 - verse text is still safe to show without commentaries
            log.exception("commentary join failed; returning verses without commentaries")
            return verses

        grouped: dict[str, list[CommentaryOut]] = {}
        for row in rows:
            verse_id = str(row["verse_id"])
            bucket = grouped.setdefault(verse_id, [])
            if len(bucket) >= self._settings.max_commentaries_per_verse:
                continue
            content = " ".join(str(row.get("content") or "").split())
            if not content:
                continue
            bucket.append(CommentaryOut(
                father=str(row.get("father") or "غير معروف"),
                source_book=row.get("source_book"),
                content=content[:_COMMENTARY_MAX_CHARS],
                source_url=row.get("source_url"),
            ))
        return [
            verse.model_copy(update={"commentaries": grouped.get(verse.id, [])})
            for verse in verses
        ]

    async def _retrieve_sermons(self, query: str, vector: tuple[float, ...] | None,
                                emotions: list[str], reasons: list[str]) -> list[SermonOut]:
        if self._settings.top_sermons <= 0 or not query:
            return []

        try:
            vector_rows, fts_rows = await self._search_sermon_rows(query, vector, emotions, reasons)
        except Exception:  # noqa: BLE001 - sermons are optional context
            log.exception("sermon search failed")
            reasons.append("sermon_search_failed")
            return []

        rows_by_key: dict[str, dict] = {}
        for row in [*vector_rows, *fts_rows]:
            rows_by_key.setdefault(str(row["chunk_id"]), row)
        if not rows_by_key:
            return []

        fused = rrf_fuse(
            [[str(row["chunk_id"]) for row in vector_rows],
             [str(row["chunk_id"]) for row in fts_rows]],
            k=self._settings.rrf_k,
        )
        scores = {hit.key: hit.score for hit in fused}
        ordered = [rows_by_key[hit.key] for hit in fused if hit.key in rows_by_key]
        return [
            sermon_from_row(row, scores.get(str(row["chunk_id"])))
            for row in ordered[: self._settings.top_sermons]
        ]

    async def _search_sermon_rows(self, query: str, vector: tuple[float, ...] | None,
                                  emotions: list[str],
                                  reasons: list[str]) -> tuple[list[dict], list[dict]]:
        """Vector + FTS rows; retry without the emotion filter when it returns nothing."""
        attempts: list[list[str]] = [emotions, []] if emotions else [[]]
        for labels in attempts:
            vector_rows: list[dict] = []
            if vector is not None:
                literal = vector_literal(vector)
                vector_rows = await asyncio.to_thread(
                    self._repo.search_sermons_vector, literal,
                    self._settings.fts_top_k, labels)
            fts_rows = await asyncio.to_thread(
                self._repo.search_sermons_fts, query,
                self._settings.fts_top_k, labels)
            if vector_rows or fts_rows:
                if not labels and emotions:
                    reasons.append("emotion_filter_fallback")
                return vector_rows, fts_rows
        return [], []


__all__ = [
    "RetrievalError",
    "RetrievalResult",
    "RetrievalService",
    "RrfHit",
    "rrf_fuse",
    "sermon_from_row",
    "verse_from_row",
]
