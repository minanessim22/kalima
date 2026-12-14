"""Gemini gemini-embedding-001 (1024-d) batch embeddings, checkpointing, HNSW and smoke test.

Re-embeds every non-empty verse and sermon chunk, including rows that already hold
old bge-m3 vectors. No torch, sentence-transformers, GPU or model download is used:
each batch is a synchronous ``batchEmbedContents`` HTTP call with a persistent client.

Resuming is safe via an append-only JSONL checkpoint written only AFTER the matching
DB batch commits. The checkpoint includes model, dimensions, table, id and text hash,
so old-model entries or changed text are re-embedded. Run NB3 from a CPU runtime.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx

log = logging.getLogger("embed")

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 1024
DEFAULT_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
TASK_QUERY = "RETRIEVAL_QUERY"
TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"
MAX_BATCH_SIZE = 100  # Gemini hard cap for one batchEmbedContents request
MAX_RETRY_WAIT_SECONDS = 300.0
TARGETS = {"verses": ("id", "text_normalized"), "sermon_chunks": ("id", "transcript_normalized")}


class EmbeddingError(RuntimeError):
    """Gemini embedding call failed permanently or exhausted retries."""


class EmbeddingQuotaExhausted(EmbeddingError):
    """Daily/quota window exceeded: stop cleanly; the checkpoint is safe to resume."""


class EmbeddingResponseError(EmbeddingError):
    """The API returned an unexpected number/shape/dimension of vectors."""


def _walk_json(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_json(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_json(child)


def _retry_after_header(headers: Mapping[str, str] | httpx.Headers | None) -> float | None:
    if headers is None:
        return None
    value = None
    try:
        value = headers.get("retry-after") or headers.get("Retry-After")
    except Exception:
        value = None
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            when = parsedate_to_datetime(str(value))
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def _parse_delay(value) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return max(0.0, float(value))
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)s\s*", value)
    if not match:
        return None
    return max(0.0, float(match.group(1)))


def classify_embed_error(status_code: int, payload: object,
                         headers: Mapping[str, str] | httpx.Headers | None = None) -> tuple[str, float | None]:
    """Return (kind, retry_after_seconds): daily | rate_limit | transient | fatal."""
    retry = _retry_after_header(headers)
    daily = False
    if status_code == 429:
        for node in _walk_json(payload):
            for key, value in node.items():
                normalized = key.lower().replace("_", "")
                if normalized == "retrydelay":
                    parsed = _parse_delay(value)
                    if parsed is not None:
                        retry = parsed
                if isinstance(value, str) and key in {"quotaId", "quota_id", "quotaMetric", "quota_metric"}:
                    compact = re.sub(r"[^a-z]", "", value.lower())
                    if "perday" in compact or "requestsday" in compact:
                        daily = True
                if isinstance(value, str) and key.lower() == "message":
                    low = value.lower()
                    if "per day" in low or "daily" in low:
                        daily = True
                    if retry is None:
                        m = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", low)
                        if m:
                            retry = float(m.group(1))
        return ("daily" if daily else "rate_limit", retry)
    if status_code in {408, 425, 500, 502, 503, 504, 529}:
        return ("transient", retry)
    return ("fatal", None)


def _error_detail(payload: object, fallback: str = "") -> str:
    if isinstance(payload, dict):
        err = payload.get("error", payload)
        if isinstance(err, dict):
            status = err.get("status")
            message = err.get("message") or err.get("detail") or err
            text = str(message)
            if status and status not in text:
                text = f"{status}: {text}"
        else:
            text = str(err)
    elif payload is None:
        text = fallback
    else:
        text = str(payload)
    return " ".join(text.split())[:400]


def _normalize(values: Sequence[float], dimensions: int) -> tuple[float, ...]:
    if not isinstance(values, (list, tuple)) or len(values) != dimensions:
        got = len(values) if isinstance(values, (list, tuple)) else type(values).__name__
        raise EmbeddingResponseError(f"embedding dimension {got} != expected {dimensions}")
    try:
        vector = tuple(float(x) for x in values)
    except (TypeError, ValueError) as exc:
        raise EmbeddingResponseError("embedding contains non-numeric values") from exc
    if not all(math.isfinite(x) for x in vector):
        raise EmbeddingResponseError("embedding contains NaN or infinity")
    norm = math.sqrt(math.fsum(x * x for x in vector))
    if not math.isfinite(norm) or norm == 0.0:
        raise EmbeddingResponseError("embedding has zero or non-finite norm")
    return tuple(x / norm for x in vector)


class GeminiEmbedder:
    """Synchronous Gemini embedding client for batch re-indexing and smoke tests."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = EMBEDDING_MODEL,
        dimensions: int = EMBEDDING_DIM,
        api_base_url: str = DEFAULT_API_BASE,
        batch_size: int = MAX_BATCH_SIZE,
        rpm: float = 60.0,
        timeout_sec: float = 120.0,
        max_retries: int = 5,
        client: httpx.Client | None = None,
        sleep=time.sleep,
        rand=random.uniform,
    ):
        key = (api_key or "").strip()
        if not key:
            raise RuntimeError("LLM_API_KEY is not set; add it as a Colab secret")
        if not 1 <= int(batch_size) <= MAX_BATCH_SIZE:
            raise ValueError(f"batch_size must be between 1 and {MAX_BATCH_SIZE}")
        if not 1 <= int(dimensions) <= 3072:
            raise ValueError("dimensions must be between 1 and 3072")
        self.api_key = key
        self.model = (model or EMBEDDING_MODEL).strip() or EMBEDDING_MODEL
        self.dimensions = int(dimensions)
        self.api_base_url = ((api_base_url or DEFAULT_API_BASE).strip().rstrip("/"))
        self.batch_size = int(batch_size)
        self.rpm = float(rpm)
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(0, int(max_retries))
        self._sleep = sleep
        self._rand = rand
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(self.timeout_sec, connect=15.0), follow_redirects=True)
        self._last_request = 0.0

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "GeminiEmbedder":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _endpoint(self, method: str) -> str:
        return f"{self.api_base_url}/models/{self.model}:{method}"

    def _headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json",
                "Accept": "application/json"}

    def _pace(self) -> None:
        if self.rpm <= 0:
            return
        interval = 60.0 / self.rpm
        wait = interval - (time.monotonic() - self._last_request)
        if wait > 0:
            self._sleep(wait)
        self._last_request = time.monotonic()

    def _post(self, method: str, payload: dict) -> dict:
        url = self._endpoint(method)
        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                response = self._client.post(url, json=payload, headers=self._headers())
            except httpx.HTTPError as exc:
                if attempt >= self.max_retries:
                    raise EmbeddingError(f"Gemini embedding network error: {type(exc).__name__}: {exc}") from exc
                wait = min(60.0, 2.0 ** attempt) + self._rand(0.0, 1.0)
                log.warning("embedding network error (%s); retry %d in %.1fs", type(exc).__name__, attempt + 1, wait)
                self._sleep(wait)
                continue
            if response.status_code < 400:
                try:
                    data = response.json()
                except ValueError as exc:
                    if attempt >= self.max_retries:
                        raise EmbeddingResponseError("Gemini embedding returned invalid JSON") from exc
                    self._sleep(min(60.0, 2.0 ** attempt))
                    continue
                if isinstance(data, dict) and isinstance(data.get("error"), dict):
                    status_code = int(data["error"].get("code") or response.status_code)
                    payload_err = data
                else:
                    return data
            else:
                status_code = response.status_code
                try:
                    payload_err = response.json()
                except ValueError:
                    payload_err = response.text
            kind, retry_after = classify_embed_error(status_code, payload_err, response.headers)
            detail = _error_detail(payload_err, response.reason_phrase)
            message = f"Gemini embedding HTTP {status_code}: {detail}"
            if kind == "fatal":
                raise EmbeddingError(message)
            wait = retry_after if retry_after is not None else min(60.0, 2.0 ** attempt) + self._rand(0.0, 1.0)
            if retry_after is not None:
                wait += self._rand(0.0, 1.0)
            if kind == "daily" or wait > MAX_RETRY_WAIT_SECONDS:
                raise EmbeddingQuotaExhausted(message + " - rerun this cell after the quota resets")
            if attempt >= self.max_retries:
                raise EmbeddingError(message + f" (after {attempt + 1} attempts)")
            log.warning("%s; retry %d in %.1fs", message, attempt + 1, wait)
            self._sleep(max(0.0, wait))
        raise EmbeddingError("Gemini embedding retries exhausted")

    @staticmethod
    def _request(text: str, *, model: str, task_type: str, dimensions: int) -> dict:
        return {
            "model": f"models/{model}",
            "content": {"parts": [{"text": text}]},
            "taskType": task_type,
            "outputDimensionality": int(dimensions),
        }

    def batch_embed(self, texts: Sequence[str], *, task_type: str = TASK_DOCUMENT) -> list[tuple[float, ...]]:
        texts = list(texts)
        if not texts:
            return []
        if len(texts) > MAX_BATCH_SIZE:
            raise ValueError(f"batchEmbedContents accepts at most {MAX_BATCH_SIZE} requests")
        requests = [self._request(text, model=self.model, task_type=task_type,
                                  dimensions=self.dimensions) for text in texts]
        data = self._post("batchEmbedContents", {"requests": requests})
        embeddings = data.get("embeddings") if isinstance(data, dict) else None
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            count = len(embeddings) if isinstance(embeddings, list) else type(embeddings).__name__
            raise EmbeddingResponseError(f"expected {len(texts)} embeddings, got {count}")
        vectors: list[tuple[float, ...]] = []
        for item in embeddings:
            values = item.get("values") if isinstance(item, dict) else None
            vectors.append(_normalize(values, self.dimensions))
        return vectors

    def embed_query(self, query: str) -> tuple[float, ...]:
        payload = self._request(query, model=self.model, task_type=TASK_QUERY,
                                dimensions=self.dimensions)
        data = self._post("embedContent", payload)
        item = data.get("embedding") if isinstance(data, dict) else None
        values = item.get("values") if isinstance(item, dict) else None
        return _normalize(values, self.dimensions)


def make_embedder(api_key: str | None = None, **kwargs) -> GeminiEmbedder:
    """Build the Gemini embedder from LLM_API_KEY (or an explicit key)."""
    return GeminiEmbedder(api_key if api_key is not None else os.environ.get("LLM_API_KEY", ""), **kwargs)


def _lit(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{x:.6g}" for x in vec) + "]"


vector_literal = _lit


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_checkpoint(path: str | Path | None, *, model: str = EMBEDDING_MODEL,
                    dimensions: int = EMBEDDING_DIM) -> dict[tuple[str, str], str]:
    """Return {(table, id): text_sha256} for entries matching this model/dimension."""
    result: dict[tuple[str, str], str] = {}
    if path is None:
        return result
    p = Path(path)
    if not p.exists():
        return result
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("model") != model or rec.get("dimensions") != dimensions:
            continue
        table = rec.get("table")
        if table not in TARGETS or not rec.get("id") or not isinstance(rec.get("sha256"), str):
            continue
        result[(table, str(rec["id"]))] = rec["sha256"]
    return result


def embed_table(dsn: str, embedder: GeminiEmbedder, table: str, *, batch: int | None = None,
                checkpoint: str | Path | None = None, connection_factory=None) -> dict:
    """Embed ALL non-empty rows in ``table``, overwriting old-model vectors.

    Completed batches are committed to DB first, then appended+fsynced to the
    checkpoint. Rerun after quota/network failure skips rows whose checkpoint
    digest matches the current text. Returns counts for progress/verification.
    """
    import psycopg

    if table not in TARGETS:
        raise ValueError(table)
    batch_size = embedder.batch_size if batch is None else int(batch)
    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise ValueError(f"batch must be between 1 and {MAX_BATCH_SIZE}")
    idc, txtc = TARGETS[table]
    ckpt = Path(checkpoint) if checkpoint is not None else None
    if ckpt is not None:
        ckpt.parent.mkdir(parents=True, exist_ok=True)
    done = load_checkpoint(ckpt, model=embedder.model, dimensions=embedder.dimensions) if ckpt else {}
    connect = connection_factory or psycopg.connect
    with connect(dsn) as conn:
        rows = conn.execute(
            f"select {idc}, {txtc} from {table} where {txtc} is not null and {txtc} <> '' order by {idc}"
        ).fetchall()
        pending: list[tuple[object, str, str]] = []
        for row_id, text in rows:
            digest = _digest(text)
            if ckpt is not None and done.get((table, str(row_id))) == digest:
                continue
            pending.append((row_id, text, digest))
        already = len(rows) - len(pending)
        log.info("%s: %d rows total, %d already current, %d to embed", table, len(rows), already, len(pending))
        embedded = 0
        writer_context = ckpt.open("a", encoding="utf-8") if ckpt is not None else nullcontext(None)
        with writer_context as checkpoint_file:
            for start in range(0, len(pending), batch_size):
                part = pending[start:start + batch_size]
                vectors = embedder.batch_embed([str(text) for _, text, _ in part], task_type=TASK_DOCUMENT)
                if len(vectors) != len(part):
                    raise EmbeddingResponseError("embedding count differs from input batch")
                with conn.cursor() as cursor:
                    cursor.executemany(
                        f"update {table} set embedding=%s::halfvec where {idc}=%s",
                        [(_lit(vector), row_id) for vector, (row_id, _, _) in zip(vectors, part)],
                    )
                conn.commit()
                if checkpoint_file is not None:
                    for row_id, _, digest in part:
                        checkpoint_file.write(json.dumps({
                            "table": table, "id": str(row_id), "model": embedder.model,
                            "dimensions": embedder.dimensions, "sha256": digest,
                        }, ensure_ascii=False) + "\n")
                    checkpoint_file.flush()
                    try:
                        os.fsync(checkpoint_file.fileno())  # best effort on FUSE/Drive
                    except OSError:
                        log.debug("checkpoint fsync unsupported", exc_info=True)
                embedded += len(part)
                log.info("%s: %d/%d embedded this run", table, embedded, len(pending))
    return {"table": table, "rows": len(rows), "already_current": already,
            "embedded": embedded, "remaining": len(pending) - embedded}


def drop_hnsw(dsn: str) -> None:
    import psycopg
    with psycopg.connect(dsn, autocommit=True) as c:
        c.execute("drop index if exists verses_hnsw"); c.execute("drop index if exists chunks_hnsw")


def build_hnsw(dsn: str) -> None:
    """Use the DIRECT or session-pooler connection string (not the transaction pooler)."""
    import psycopg
    with psycopg.connect(dsn, autocommit=True) as c:
        c.execute("set statement_timeout = 0")
        try:
            c.execute("set maintenance_work_mem = '128MB'")
        except psycopg.Error as e:
            log.warning("could not raise maintenance_work_mem: %s", e)
        c.execute("create index if not exists verses_hnsw on verses using hnsw "
                  "(embedding halfvec_cosine_ops) with (m=16, ef_construction=64)")
        c.execute("create index if not exists chunks_hnsw on sermon_chunks using hnsw "
                  "(embedding halfvec_cosine_ops) with (m=16, ef_construction=64)")


def search(dsn: str, embedder: GeminiEmbedder, query: str, k: int = 5) -> dict:
    import psycopg
    q = _lit(embedder.embed_query(normalize_ar(query)))
    with psycopg.connect(dsn) as c:
        c.execute("set hnsw.ef_search = 64")
        v = c.execute("select id, text_diacritized, 1-(embedding <=> %s::halfvec) s from verses "
                      "where embedding is not null order by embedding <=> %s::halfvec limit %s", (q, q, k)).fetchall()
        s = c.execute("select se.title, k.start_sec, k.emotion_tags, 1-(k.embedding <=> %s::halfvec) sc "
                      "from sermon_chunks k join sermons se on se.id=k.sermon_id "
                      "where k.embedding is not null order by k.embedding <=> %s::halfvec limit %s",
                      (q, q, k)).fetchall()
    return {"verses": v, "sermons": s}
