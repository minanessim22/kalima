"""Postgres + pgvector access (psycopg3). All SQL for the API lives here.

Schema comes from M1 (`schema.sql`) and the M2/M3 migrations. psycopg is
imported lazily so the API and its offline tests boot without the driver; the
connection pool is opened on first query, so a temporarily unreachable Supabase
project degrades requests instead of crashing startup.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence

from app.config import Settings

log = logging.getLogger("app.repository")

# A sermon is playable when it has R2 audio OR a YouTube fallback (source_url / youtube_id).
# NULL audio_url must not hide YouTube-only sermons: NULL <> '' is UNKNOWN in SQL.
_PLAYABLE_SERMON_SQL = (
    "(nullif(btrim(coalesce(s.audio_url, '')), '') is not null "
    "or nullif(btrim(coalesce(s.source_url, '')), '') is not null "
    "or nullif(btrim(coalesce(s.youtube_id, '')), '') is not null)"
)


class RepositoryError(RuntimeError):
    """Raised when the database cannot serve a query."""


class RepositoryUnavailable(RepositoryError):
    """Raised when the database is not configured or the pool cannot open."""


_VECTOR_VERSE_SQL = """
select v.id, v.book_code, v.chapter, v.verse_num, v.text_diacritized,
       coalesce(b.name_ar, v.book_code) as book_name_ar,
       1 - (v.embedding <=> %s::halfvec) as score
from verses v
left join books b on b.code = v.book_code
where v.embedding is not null
order by v.embedding <=> %s::halfvec
limit %s
"""

_FTS_VERSE_SQL = """
select v.id, v.book_code, v.chapter, v.verse_num, v.text_diacritized,
       coalesce(b.name_ar, v.book_code) as book_name_ar,
       ts_rank(v.fts, websearch_to_tsquery('simple', %s)) as score
from verses v
left join books b on b.code = v.book_code
where v.fts @@ websearch_to_tsquery('simple', %s)
order by score desc
limit %s
"""

_VECTOR_SERMON_SQL = """
select k.id as chunk_id, k.sermon_id, k.start_sec::float8 as start_sec,
       k.end_sec::float8 as end_sec, k.transcript, k.emotion_tags, k.topic_tags,
       s.title, s.audio_url, s.source_url, s.youtube_id, sp.name_ar as speaker,
       1 - (k.embedding <=> %s::halfvec) as score
from sermon_chunks k
join sermons s on s.id = k.sermon_id
left join speakers sp on sp.id = s.speaker_id
where k.embedding is not null
  and """ + _PLAYABLE_SERMON_SQL + """
  {emotion_filter}
order by k.embedding <=> %s::halfvec
limit %s
"""

_FTS_SERMON_SQL = """
select k.id as chunk_id, k.sermon_id, k.start_sec::float8 as start_sec,
       k.end_sec::float8 as end_sec, k.transcript, k.emotion_tags, k.topic_tags,
       s.title, s.audio_url, s.source_url, s.youtube_id, sp.name_ar as speaker,
       ts_rank(k.fts, websearch_to_tsquery('simple', %s)) as score
from sermon_chunks k
join sermons s on s.id = k.sermon_id
left join speakers sp on sp.id = s.speaker_id
where k.fts @@ websearch_to_tsquery('simple', %s)
  and """ + _PLAYABLE_SERMON_SQL + """
  {emotion_filter}
order by score desc
limit %s
"""

_COMMENTARIES_SQL = """
select c.verse_id, f.name_ar as father, c.source_book, c.content, c.source_url
from commentaries c
join fathers f on f.id = c.father_id
where c.verse_id = any(%s::text[])
order by c.verse_id, c.id
"""

_VERSE_DETAIL_SQL = """
select v.id, v.book_code, v.chapter, v.verse_num, v.text_diacritized,
       coalesce(b.name_ar, v.book_code) as book_name_ar
from verses v
left join books b on b.code = v.book_code
where v.id = %s
"""

_SERMON_LIST_SQL = """
select s.id, s.title, sp.name_ar as speaker, s.audio_url, s.duration_sec, s.source_url, s.youtube_id
from sermons s
left join speakers sp on sp.id = s.speaker_id
where """ + _PLAYABLE_SERMON_SQL + """
  {filters}
order by s.id desc
limit %s
"""


def _emotion_filter(emotions: Sequence[str], column: str) -> tuple[str, list]:
    if not emotions:
        return "", []
    return f"and {column} && %s::text[]", [list(emotions)]


class Repository:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._dsn = settings.database_url
        self._pool = None

    # -- infrastructure --------------------------------------------------------
    def _ensure_pool(self):
        if self._pool is not None:
            return self._pool
        if not self._dsn:
            raise RepositoryUnavailable("DATABASE_URL is not configured")
        try:
            from psycopg_pool import ConnectionPool
        except ImportError as exc:  # pragma: no cover - environment guard
            raise RepositoryUnavailable("psycopg_pool is not installed") from exc
        try:
            pool = ConnectionPool(
                conninfo=self._dsn,
                min_size=self._settings.db_pool_min,
                max_size=self._settings.db_pool_max,
                timeout=self._settings.db_timeout_sec,
                open=False,
                configure=self._configure_connection,
                kwargs={"application_name": "rafiq-api"},
            )
            pool.open(wait=False)
        except Exception as exc:  # noqa: BLE001 - surface as 503-friendly error
            raise RepositoryUnavailable(f"database pool failed: {type(exc).__name__}") from exc
        self._pool = pool
        log.info("database pool opened (max_size=%d)", self._settings.db_pool_max)
        return pool

    def _configure_connection(self, conn) -> None:
        try:
            conn.execute(f"set statement_timeout = {int(self._settings.db_statement_timeout_ms)}")
            conn.commit()
        except Exception:  # noqa: BLE001 - not fatal; Supabase may restrict SET
            log.debug("could not set statement_timeout", exc_info=True)

    def _fetch(self, sql: str, params: Sequence) -> list[dict]:
        pool = self._ensure_pool()
        from psycopg.rows import dict_row

        try:
            with pool.connection(timeout=self._settings.db_timeout_sec) as conn:
                with conn.cursor(row_factory=dict_row) as cursor:
                    cursor.execute(sql, tuple(params))
                    return cursor.fetchall()
        except RepositoryError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize driver failures
            raise RepositoryError(f"database query failed: {type(exc).__name__}") from exc

    def ping(self) -> bool:
        try:
            self._fetch("select 1 as ok", ())
            return True
        except RepositoryError:
            return False

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    # -- retrieval -------------------------------------------------------------
    def search_verses_vector(self, vector: str, limit: int) -> list[dict]:
        return self._fetch(_VECTOR_VERSE_SQL, (vector, vector, limit))

    def search_verses_fts(self, query: str, limit: int) -> list[dict]:
        return self._fetch(_FTS_VERSE_SQL, (query, query, limit))

    def search_sermons_vector(self, vector: str, limit: int,
                              emotions: Sequence[str] = ()) -> list[dict]:
        fragment, emotion_params = _emotion_filter(emotions, "k.emotion_tags")
        sql = _VECTOR_SERMON_SQL.format(emotion_filter=fragment)
        return self._fetch(sql, [vector, *emotion_params, vector, limit])

    def search_sermons_fts(self, query: str, limit: int,
                           emotions: Sequence[str] = ()) -> list[dict]:
        fragment, emotion_params = _emotion_filter(emotions, "k.emotion_tags")
        sql = _FTS_SERMON_SQL.format(emotion_filter=fragment)
        # SQL placeholder order is: score query, where query, optional emotion array(s), limit.
        return self._fetch(sql, [query, query, *emotion_params, limit])

    def fetch_commentaries(self, verse_ids: Sequence[str]) -> list[dict]:
        if not verse_ids:
            return []
        return self._fetch(_COMMENTARIES_SQL, (list(verse_ids),))

    # -- reader / browse -------------------------------------------------------
    def get_verse(self, verse_id: str) -> dict | None:
        rows = self._fetch(_VERSE_DETAIL_SQL, (verse_id,))
        return rows[0] if rows else None

    def list_sermons(self, limit: int, *, emotion: str | None = None,
                     topic: str | None = None) -> list[dict]:
        filters: list[str] = []
        params: list = []
        if emotion:
            filters.append("exists (select 1 from sermon_chunks k where k.sermon_id = s.id "
                           "and %s::text = any(k.emotion_tags))")
            params.append(emotion)
        if topic:
            filters.append("exists (select 1 from sermon_chunks k where k.sermon_id = s.id "
                           "and %s::text = any(k.topic_tags))")
            params.append(topic)
        filter_clause = "\n  ".join(f"and {clause}" for clause in filters)
        sql = _SERMON_LIST_SQL.format(filters=filter_clause)
        params.append(limit)
        return self._fetch(sql, params)


__all__ = ["Repository", "RepositoryError", "RepositoryUnavailable"]
