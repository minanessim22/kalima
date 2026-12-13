"""LLM auto-tagging (emotions, topics, linked verses) for sermon chunks.
Model-agnostic via an OpenAI-compatible endpoint (Gemini default). Handles RPM/TPM limits,
exponential backoff + jitter, daily-quota stop, and append-only Drive checkpoints (resumable).
Env: LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, DATABASE_URL, LLM_RPM, LLM_TPM"""
from __future__ import annotations
import asyncio, collections, json, logging, os, random, re, time
from pathlib import Path

from arabic import VerseRef
from books import BOOKS

log = logging.getLogger("tagging")

EMOTIONS = ["burnout", "grief", "anxiety", "guilt", "loneliness", "anger", "confusion", "gratitude"]
TOPICS = ["work_stress", "anxiety", "relationships", "burnout", "hope", "repentance", "forgiveness",
          "trust_in_god", "prayer", "suffering", "family", "fear", "patience", "purpose"]
MAX_VERSES = 8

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
    try:
        v = exc.response.headers.get("retry-after")
        return float(v) if v else None
    except Exception:
        return None


async def call_llm(client, model: str, limiter: RateLimiter, user: str, est_tokens: int,
                   max_retries: int = 8) -> str:
    from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError
    delay = 4.0
    for attempt in range(1, max_retries + 1):
        await limiter.acquire(est_tokens)
        try:
            r = await client.chat.completions.create(
                model=model, temperature=0.1, timeout=120,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
            return r.choices[0].message.content or ""
        except RateLimitError as e:
            msg = str(e).lower()
            if "perday" in msg or "per day" in msg or "daily" in msg:
                raise DailyQuotaExhausted(str(e)) from e
            wait = _retry_after(e) or delay
        except (APIConnectionError, APITimeoutError):
            wait = delay
        except APIStatusError as e:
            if e.status_code < 500:
                raise
            wait = delay
        wait += random.uniform(0, 1.5)
        log.warning("LLM retry %d/%d in %.1fs", attempt, max_retries, wait)
        await asyncio.sleep(wait)
        delay = min(delay * 2, 120)
    raise RuntimeError("LLM call failed after retries")


def parse_results(raw: str, expected_ids: set[int], known_verses: set[str]) -> dict[int, dict]:
    """Strict validation. Unknown tags dropped; verse refs must exist in the DB (no hallucinated verses)."""
    txt = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    data = json.loads(txt)
    out: dict[int, dict] = {}
    for r in data["results"]:
        cid = int(r["id"])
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
    from openai import AsyncOpenAI
    return AsyncOpenAI(api_key=os.environ["LLM_API_KEY"], max_retries=0,   # we do our own backoff
                       base_url=os.environ.get("LLM_BASE_URL",
                                               "https://generativelanguage.googleapis.com/v1beta/openai/"))
