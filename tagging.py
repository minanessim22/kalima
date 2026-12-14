"""LLM auto-tagging (emotions, topics, linked verses) for sermon chunks.

Model-agnostic through an OpenAI-compatible endpoint. With only ``LLM_API_KEY``
set, it uses Gemini's OpenAI-compatible endpoint and ``gemini-2.5-flash``.
``LLM_BASE_URL`` / ``LLM_MODEL`` override those defaults. Handles RPM/TPM limits,
server-directed backoff (``Retry-After`` / Google ``retryDelay``), jitter, a clean
stop on daily quota, and append-only Drive checkpoints (resumable).

Env: LLM_API_KEY required for real calls; LLM_BASE_URL / LLM_MODEL optional;
     DATABASE_URL is only needed by fetch_chunks/fetch_verse_ids/apply_to_db.
"""
from __future__ import annotations
import asyncio, collections, json, logging, os, random, re, time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from arabic import VerseRef
from books import BOOKS

log = logging.getLogger("tagging")

EMOTIONS = ["burnout", "grief", "anxiety", "guilt", "loneliness", "anger", "confusion", "gratitude"]
TOPICS = ["work_stress", "anxiety", "relationships", "burnout", "hope", "repentance", "forgiveness",
          "trust_in_god", "prayer", "suffering", "family", "fear", "patience", "purpose"]
MAX_VERSES = 8
DEFAULT_LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_LLM_MODEL = "gemini-2.5-flash"
# A per-minute limit resets quickly; a server asking us to wait longer than this
# is almost certainly a daily/quota pause. Stop cleanly instead of sleeping in Colab.
MAX_RETRY_WAIT_SECONDS = 300.0

_BOOKS_LINE = "; ".join(f"{c}={n}" for c, n, _ in BOOKS)
SYSTEM = f"""You label Arabic (Egyptian dialect) Christian sermon excerpts for a retrieval system.
For EACH excerpt return:
- emotion_tags: 0-3 from {EMOTIONS} — emotions a listener who NEEDS this excerpt would feel.
- topic_tags: 0-3 from {TOPICS} — what the excerpt is actually about.
- verse_refs: Bible verses the speaker EXPLICITLY quotes or cites in the excerpt, as "BOOKCODE-chapter-verse"
  (one entry per verse, no ranges, max {MAX_VERSES}). NEVER guess or add related verses; if none are clearly cited, return [].
Book codes: {_BOOKS_LINE}.
Use only the allowed tag values. Output ONLY JSON: {{"results":[{{"id":<int>,"emotion_tags":[],"topic_tags":[],"verse_refs":[]}}]}}
with exactly one result per excerpt id given."""


class DailyQuotaExhausted(Exception):
    pass


class FatalLLMError(Exception):
    """Configuration/auth/model errors that retrying cannot fix."""


def llm_config(env: dict[str, str] | None = None) -> dict[str, str]:
    """Resolve the OpenAI-compatible endpoint. Only LLM_API_KEY is mandatory."""
    source = os.environ if env is None else env
    base_url = str(source.get("LLM_BASE_URL") or "").strip() or DEFAULT_LLM_BASE_URL
    model = str(source.get("LLM_MODEL") or "").strip() or DEFAULT_LLM_MODEL
    return {"base_url": base_url, "model": model}


def _walk_json(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_json(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_json(child)


def _retry_after_header(response) -> float | None:
    headers = getattr(response, "headers", None)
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


def classify_llm_error(exc: BaseException) -> tuple[str, float | None]:
    """Return (kind, retry_after_seconds) for an OpenAI-compatible API failure.

    Gemini's OpenAI endpoint may return an error object wrapped in a top-level JSON
    array, and quota failures can include several quotaIds (per-minute and per-day)
    plus a RetryInfo.retryDelay. We inspect the parsed body when available, not only
    the exception text. Kinds: daily, rate_limit, transient, fatal.
    """
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None

    raw_parts = [str(exc)]
    payloads: list = []
    body = getattr(exc, "body", None)
    if body is not None:
        payloads.append(body)
    if response is not None:
        for attr in ("text",):
            value = getattr(response, attr, None)
            if isinstance(value, str) and value.strip():
                raw_parts.append(value)
                try:
                    payloads.append(json.loads(value))
                except (ValueError, TypeError):
                    pass
        json_method = getattr(response, "json", None)
        if callable(json_method):
            try:
                payloads.append(json_method())
            except Exception:
                pass

    normalized = []
    for payload in payloads:
        if isinstance(payload, str):
            raw_parts.append(payload)
            try:
                payload = json.loads(payload)
            except (ValueError, TypeError):
                continue
        normalized.append(payload)

    quota_ids: list[str] = []
    retry_candidates: list[float] = []
    for payload in normalized:
        for node in _walk_json(payload):
            quota_id = node.get("quotaId")
            if isinstance(quota_id, str):
                quota_ids.append(quota_id.lower())
            for key in ("retryDelay", "retry_delay"):
                delay_value = node.get(key)
                if isinstance(delay_value, str):
                    match = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)s\s*$", delay_value)
                    if match:
                        retry_candidates.append(float(match.group(1)))
            # Some Google error payloads use camelCase retryDelay in the message.
    raw = " ".join(raw_parts)
    for match in re.finditer(r"retryDelay[\\\"':\s]+([0-9]+(?:\.[0-9]+)?)s", raw):
        try:
            retry_candidates.append(float(match.group(1)))
        except ValueError:
            pass

    header_wait = _retry_after_header(response)
    if header_wait is not None:
        retry_candidates.append(header_wait)
    retry_after = max(retry_candidates) if retry_candidates else None

    combined = (raw + " " + " ".join(quota_ids)).lower()
    daily_markers = (
        "perday", "per day", "per-day", "requests per day", "tokens per day",
        "input tokens per day", "daily limit", "daily quota", "quota will reset",
    )
    if any(marker in combined for marker in daily_markers):
        return "daily", retry_after

    name = type(exc).__name__.lower()
    if status == 429 or "ratelimit" in name or "resource_exhausted" in combined:
        return "rate_limit", retry_after
    if status == 408 or (status is not None and status >= 500):
        return "transient", retry_after
    if status is None and any(token in name for token in ("timeout", "connection", "connect", "network")):
        return "transient", retry_after
    return "fatal", retry_after


class RateLimiter:
    """Sliding 60s window for RPM and (estimated) TPM, plus even spacing between calls."""
    def __init__(self, rpm: int, tpm: int):
        self.rpm, self.tpm = rpm, tpm
        self._calls: collections.deque[tuple[float, int]] = collections.deque()
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def acquire(self, tokens: int) -> None:
        tokens = min(tokens, self.tpm)
        while True:
            async with self._lock:
                now = time.monotonic()
                while self._calls and now - self._calls[0][0] >= 60:
                    self._calls.popleft()
                used = sum(t for _, t in self._calls)
                spaced = now - self._last >= 60 / self.rpm
                if len(self._calls) < self.rpm and used + tokens <= self.tpm and spaced:
                    self._calls.append((now, tokens)); self._last = now
                    return
                wait = 1.0 if not self._calls else max(0.5, 60 - (now - self._calls[0][0]) + 0.1)
                wait = min(wait, 60 / self.rpm)
            await asyncio.sleep(wait)


def estimate_tokens(texts: list[str]) -> int:
    return int(sum(len(t) for t in texts) / 2.5) + 700   # Arabic is token-heavy; be conservative


def _retry_after(exc) -> float | None:
    """Backwards-compatible helper: seconds requested by the server, if any."""
    return classify_llm_error(exc)[1]


async def call_llm(client, model: str, limiter: RateLimiter, user: str, est_tokens: int,
                   max_retries: int = 8) -> str:
    delay = 4.0
    for attempt in range(1, max_retries + 1):
        await limiter.acquire(est_tokens)
        try:
            r = await client.chat.completions.create(
                model=model, temperature=0.1, timeout=120,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
            return r.choices[0].message.content or ""
        except Exception as e:  # noqa: BLE001 - classify OpenAI-compatible transient errors
            kind, retry_after = classify_llm_error(e)
            if kind == "fatal":
                raise FatalLLMError(f"{type(e).__name__}: {e}") from e
            if kind == "daily" or (retry_after is not None and retry_after > MAX_RETRY_WAIT_SECONDS):
                raise DailyQuotaExhausted(str(e)) from e
            if attempt >= max_retries:
                break
            wait = retry_after if retry_after is not None else delay
            wait = min(max(0.0, float(wait)), MAX_RETRY_WAIT_SECONDS) + random.uniform(0, 1.5)
            log.warning("LLM retry %d/%d in %.1fs (%s)", attempt, max_retries, wait, kind)
            await asyncio.sleep(wait)
        delay = min(delay * 2, 120)
    raise RuntimeError("LLM call failed after retries")


def parse_results(raw: str, expected_ids: set[int], known_verses: set[str]) -> dict[int, dict]:
    """Strict validation. Unknown tags dropped; verse refs must exist in the DB (no hallucinated verses).

    Accepts either a top-level JSON list of results or a wrapper object containing the
    list under ``results`` / ``items`` / ``data`` (some Gemini models return a bare list).
    """
    txt = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    data = json.loads(txt)
    rows: list | None
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        rows = None
        for key in ("results", "items", "data"):
            candidate = data.get(key)
            if isinstance(candidate, list):
                rows = candidate
                break
        if rows is None:
            list_values = [value for value in data.values() if isinstance(value, list)]
            if len(list_values) == 1:
                rows = list_values[0]
        if rows is None:
            raise ValueError("expected a JSON list or an object wrapping a list under results/items/data")
    else:
        raise ValueError(f"expected a JSON list or object, got {type(data).__name__}")
    out: dict[int, dict] = {}
    for index, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f"result at index {index} must be an object")
        try:
            cid = int(r["id"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"result at index {index} has a missing or invalid id") from e
        if cid not in expected_ids:
            continue
        verses, dropped = [], []
        for ref in (r.get("verse_refs") or [])[:MAX_VERSES]:
            try:
                vid = VerseRef.parse(str(ref).strip().upper()).id
            except ValueError:
                dropped.append(str(ref)); continue
            (verses if vid in known_verses else dropped).append(vid if vid in known_verses else str(ref))
        out[cid] = {
            "id": cid,
            "emotion_tags": [e for e in dict.fromkeys(r.get("emotion_tags") or []) if e in EMOTIONS][:3],
            "topic_tags": [t for t in dict.fromkeys(r.get("topic_tags") or []) if t in TOPICS][:3],
            "linked_verse_ids": list(dict.fromkeys(verses)),
            "dropped_refs": dropped,
        }
    missing = expected_ids - out.keys()
    if missing:
        raise ValueError(f"model omitted ids: {sorted(missing)}")
    return out


def load_done(ckpt: Path) -> dict[int, dict]:
    done: dict[int, dict] = {}
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                done[int(rec["id"])] = rec
            except (ValueError, KeyError):
                continue  # torn last line after a disconnect
    return done


async def tag_all(chunks: list[dict], known_verses: set[str], ckpt: Path, *, client, model: str,
                  rpm: int = 8, tpm: int = 200_000, per_request: int = 2, workers: int = 2,
                  max_requests: int | None = None) -> dict:
    """chunks: [{'id': int, 'transcript': str}]. Appends one JSON line per chunk to `ckpt`."""
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(ckpt)
    todo = [c for c in chunks if c["id"] not in done]
    batches = [todo[i:i + per_request] for i in range(0, len(todo), per_request)]
    if max_requests:
        batches = batches[:max_requests]
    log.info("%d chunks, %d already done, %d requests planned", len(chunks), len(done), len(batches))
    limiter, lock, stop = RateLimiter(rpm, tpm), asyncio.Lock(), asyncio.Event()
    queue: asyncio.Queue = asyncio.Queue()
    for b in batches:
        queue.put_nowait(b)
    stats = {"ok": 0, "failed": 0, "daily_quota": False}

    async def worker():
        while not stop.is_set():
            try:
                batch = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            user = "\n\n".join(f"### excerpt id={c['id']}\n{c['transcript']}" for c in batch)
            ids = {c["id"] for c in batch}
            try:
                for parse_try in range(2):   # one extra attempt if the JSON is malformed/incomplete
                    raw = await call_llm(client, model, limiter, user, estimate_tokens([c["transcript"] for c in batch]))
                    try:
                        res = parse_results(raw, ids, known_verses)
                        break
                    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                        log.warning("bad model output (%s)", e)
                        res = None
                if res is None:
                    stats["failed"] += len(batch); continue
                async with lock:
                    with ckpt.open("a", encoding="utf-8") as f:
                        for rec in res.values():
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush(); os.fsync(f.fileno())
                stats["ok"] += len(batch)
            except DailyQuotaExhausted:
                log.error("Daily quota exhausted — stopping. Re-run tomorrow; checkpoint keeps progress.")
                stats["daily_quota"] = True; stop.set()
            except FatalLLMError as e:
                log.error("LLM call failed permanently — stopping: %s", e)
                stats["fatal_error"] = str(e)[:300]
                stop.set()
            except Exception as e:
                log.error("batch %s failed: %r", sorted(ids), e)
                stats["failed"] += len(batch)

    await asyncio.gather(*(worker() for _ in range(workers)))
    return stats


def fetch_chunks(dsn: str) -> list[dict]:
    import psycopg
    with psycopg.connect(dsn) as c:
        rows = c.execute("select id, transcript from sermon_chunks order by id").fetchall()
    return [{"id": r[0], "transcript": r[1]} for r in rows]


def fetch_verse_ids(dsn: str) -> set[str]:
    import psycopg
    with psycopg.connect(dsn) as c:
        return {r[0] for r in c.execute("select id from verses").fetchall()}


def apply_to_db(ckpt: Path, dsn: str) -> int:
    import psycopg
    done = load_done(ckpt)
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.executemany(
            "update sermon_chunks set emotion_tags=%s, topic_tags=%s, linked_verse_ids=%s where id=%s",
            [(d["emotion_tags"], d["topic_tags"], d["linked_verse_ids"], cid) for cid, d in done.items()])
        conn.commit()
    return len(done)


def make_client():
    api_key = str(os.environ.get("LLM_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("LLM_API_KEY is not set; add it to Colab Secrets with Notebook access")
    from openai import AsyncOpenAI
    cfg = llm_config()
    return AsyncOpenAI(api_key=api_key, max_retries=0,   # we do our own backoff
                       base_url=cfg["base_url"])
