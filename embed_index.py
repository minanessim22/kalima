"""Jina jina-embeddings-v3 (1024-d) batch embeddings, checkpointing, HNSW and smoke test.

Re-embeds every non-empty sermon chunk and verse, including rows that already hold
old bge-m3 or Gemini vectors. No torch, sentence-transformers, GPU or model download
is used: each batch is a synchronous ``POST /v1/embeddings`` with a persistent HTTP
client, task ``retrieval.passage`` and OpenAI-style ``data[i]["embedding"]`` parsing.

Resuming is safe via an append-only JSONL checkpoint written only AFTER the matching
DB batch commits. The checkpoint includes model, dimensions, table, id and text hash,
so old-model checkpoint entries and changed text are re-embedded. Run NB3 on CPU.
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
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx

log = logging.getLogger("embed")

EMBEDDING_MODEL = "jina-embeddings-v3"
EMBEDDING_DIM = 1024
DEFAULT_API_URL = "https://api.jina.ai/v1/embeddings"
TASK_QUERY = "retrieval.query"
TASK_DOCUMENT = "retrieval.passage"
EMBED_ORDER = ("sermon_chunks", "verses")
MAX_BATCH_SIZE = 100
MAX_RETRY_WAIT_SECONDS = 300.0
DEFAULT_RPM = 15.0
DEFAULT_TPM = 90_000.0  # 10% headroom below Jina free-tier 100,000 TPM
TARGETS = {"verses": ("id", "text_normalized"), "sermon_chunks": ("id", "transcript_normalized")}


class EmbeddingError(RuntimeError):
    """Jina embedding call failed permanently or exhausted retries."""


class EmbeddingQuotaExhausted(EmbeddingError):
    """Quota window exhausted: stop cleanly; the checkpoint is safe to resume."""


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
        err = payload.get("error") or payload.get("detail") or payload.get("message") or payload
        if isinstance(err, dict):
            status = err.get("status")
            message = err.get("message") or err.get("detail") or err
            text = str(message)
            if status and str(status) not in text:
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


class JinaEmbedder:
    """Synchronous Jina embeddings client with RPM + TPM pacing for re-indexing."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = EMBEDDING_MODEL,
        dimensions: int = EMBEDDING_DIM,
        api_url: str = DEFAULT_API_URL,
        batch_size: int = MAX_BATCH_SIZE,
        rpm: float = DEFAULT_RPM,
        tpm: float = DEFAULT_TPM,
        timeout_sec: float = 120.0,
        max_retries: int = 5,
        client: httpx.Client | None = None,
        sleep=time.sleep,
        rand=random.uniform,
        clock=time.monotonic,
    ):
        key = (api_key or "").strip()
        if not key:
            raise RuntimeError("JINA_API_KEY is not set; add it as a Colab secret")
        if not 1 <= int(batch_size) <= MAX_BATCH_SIZE:
            raise ValueError(f"batch_size must be between 1 and {MAX_BATCH_SIZE}")
        if not 1 <= int(dimensions) <= 3072:
            raise ValueError("dimensions must be between 1 and 3072")
        if rpm < 0 or tpm < 0:
            raise ValueError("rpm and tpm must be non-negative (0 disables that limiter)")
        self.api_key = key
        self.model = (model or EMBEDDING_MODEL).strip() or EMBEDDING_MODEL
        self.dimensions = int(dimensions)
        self.api_url = ((api_url or DEFAULT_API_URL).strip())
        self.batch_size = int(batch_size)
        self.rpm = float(rpm)
        self.tpm = float(tpm)
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(0, int(max_retries))
        self._sleep = sleep
        self._rand = rand
        self._clock = clock
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(self.timeout_sec, connect=15.0), follow_redirects=True)
        self._last_request_start: float | None = None
        self._usage_window: deque[tuple[float, int]] = deque()
        self._tokens_per_char: float | None = None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "JinaEmbedder":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                "Accept": "application/json"}

    def _estimate_tokens(self, texts: Sequence[str]) -> int:
        chars = sum(len(text) for text in texts)
        if chars <= 0:
            return 1
        ratio = self._tokens_per_char if self._tokens_per_char is not None else 0.5
        return max(1, int(chars * ratio) + len(texts))

    def _prune_usage(self, now: float) -> None:
        while self._usage_window and now - self._usage_window[0][0] >= 60.0:
            self._usage_window.popleft()

    def _pace(self, estimated_tokens: int) -> None:
        """Stay under both RPM and the rolling 60-second TPM budget."""
        if self.rpm > 0 and self._last_request_start is not None:
            interval = 60.0 / self.rpm
            wait = interval - (self._clock() - self._last_request_start)
            if wait > 0:
                self._sleep(wait)
        if self.tpm > 0:
            while True:
                now = self._clock()
                self._prune_usage(now)
                used = sum(tokens for _, tokens in self._usage_window)
                if not self._usage_window or used + estimated_tokens <= self.tpm:
                    break
                oldest = self._usage_window[0][0]
                wait = max(0.05, 60.0 - (now - oldest) + 0.05)
                log.info("TPM pacing: waiting %.1fs (used=%d, next≈%d, cap=%d)",
                         wait, used, estimated_tokens, int(self.tpm))
                self._sleep(wait)
        self._last_request_start = self._clock()

    def _record_usage(self, data: dict, texts: Sequence[str]) -> None:
        usage = data.get("usage") if isinstance(data, dict) else None
        used = 0
        if isinstance(usage, dict):
            for key in ("total_tokens", "prompt_tokens", "input_tokens"):
                value = usage.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                    used = int(value)
                    break
        if used <= 0:
            used = self._estimate_tokens(texts)
        chars = sum(len(text) for text in texts)
        if chars > 0:
            observed = used / chars
            self._tokens_per_char = observed if self._tokens_per_char is None else (
                0.7 * self._tokens_per_char + 0.3 * observed
            )
        now = self._clock()
        self._usage_window.append((now, used))
        self._prune_usage(now)

    def _post(self, payload: dict, texts: Sequence[str]) -> dict:
        estimated = self._estimate_tokens(texts)
        for attempt in range(self.max_retries + 1):
            self._pace(estimated)
            try:
                response = self._client.post(self.api_url, json=payload, headers=self._headers())
            except httpx.HTTPError as exc:
                if attempt >= self.max_retries:
                    raise EmbeddingError(f"Jina embedding network error: {type(exc).__name__}: {exc}") from exc
                wait = min(60.0, 2.0 ** attempt) + self._rand(0.0, 1.0)
                log.warning("embedding network error (%s); retry %d in %.1fs", type(exc).__name__, attempt + 1, wait)
                self._sleep(wait)
                continue
            if response.status_code < 400:
                try:
                    data = response.json()
                except ValueError as exc:
                    if attempt >= self.max_retries:
                        raise EmbeddingResponseError("Jina embedding returned invalid JSON") from exc
                    self._sleep(min(60.0, 2.0 ** attempt))
                    continue
                if isinstance(data, dict) and isinstance(data.get("error"), dict):
                    status_code = int(data["error"].get("code") or response.status_code)
                    payload_err = data
                else:
                    self._record_usage(data, texts)
                    return data
            else:
                status_code = response.status_code
                try:
                    payload_err = response.json()
                except ValueError:
                    payload_err = response.text
            kind, retry_after = classify_embed_error(status_code, payload_err, response.headers)
            detail = _error_detail(payload_err, response.reason_phrase)
            message = f"Jina embedding HTTP {status_code}: {detail}"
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
        raise EmbeddingError("Jina embedding retries exhausted")

    @staticmethod
    def _request(text: str, *, model: str, task: str, dimensions: int) -> dict:
        return {
            "model": model,
            "task": task,
            "dimensions": int(dimensions),
            "normalized": True,
            "input": [text],
        }

    def batch_embed(self, texts: Sequence[str], *, task: str = TASK_DOCUMENT) -> list[tuple[float, ...]]:
        texts = list(texts)
        if not texts:
            return []
        if len(texts) > MAX_BATCH_SIZE:
            raise ValueError(f"Jina batch accepts at most {MAX_BATCH_SIZE} inputs")
        payload = {
            "model": self.model,
            "task": task,
            "dimensions": self.dimensions,
            "normalized": True,
            "input": texts,
        }
        data = self._post(payload, texts)
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list) or len(items) != len(texts):
            count = len(items) if isinstance(items, list) else type(items).__name__
            raise EmbeddingResponseError(f"expected {len(texts)} embeddings, got {count}")
        indexed: list[tuple[int, object]] = []
        for position, item in enumerate(items):
            if not isinstance(item, dict):
                raise EmbeddingResponseError("embedding item is not an object")
            index = item.get("index", position)
            if not isinstance(index, int) or isinstance(index, bool):
                raise EmbeddingResponseError("embedding index is not an integer")
            indexed.append((index, item.get("embedding")))
        if sorted(index for index, _ in indexed) != list(range(len(texts))):
            raise EmbeddingResponseError("embedding indices do not match the input batch")
        return [_normalize(values, self.dimensions) for _, values in sorted(indexed, key=lambda pair: pair[0])]

    def embed_query(self, query: str) -> tuple[float, ...]:
        return self.batch_embed([query], task=TASK_QUERY)[0]


def make_embedder(api_key: str | None = None, **kwargs) -> JinaEmbedder:
    """Build the Jina embedder from JINA_API_KEY (or an explicit key)."""
    return JinaEmbedder(api_key if api_key is not None else os.environ.get("JINA_API_KEY", ""), **kwargs)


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


def embed_table(dsn: str, embedder: JinaEmbedder, table: str, *, batch: int | None = None,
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
                vectors = embedder.batch_embed([str(text) for _, text, _ in part], task=TASK_DOCUMENT)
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
    """Build both HNSW indexes with conservative Supabase Free Tier settings."""
    import psycopg
    with psycopg.connect(dsn, autocommit=True) as c:
        c.execute("set statement_timeout = 0")
        c.execute("set maintenance_work_mem = '64MB'")
        c.execute("set max_parallel_maintenance_workers = 0")
        c.execute("create index if not exists verses_hnsw on verses using hnsw "
                  "(embedding halfvec_cosine_ops) with (m=16, ef_construction=64)")
        c.execute("create index if not exists chunks_hnsw on sermon_chunks using hnsw "
                  "(embedding halfvec_cosine_ops) with (m=16, ef_construction=64)")


def search(dsn: str, embedder: JinaEmbedder, query: str, k: int = 5) -> dict:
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
