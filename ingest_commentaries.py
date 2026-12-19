"""Practical st-takla.org Arabic Orthodox commentary ingestion.

Fetches chapter pages politely (1.5s between requests, retries) from the
church-encyclopedia commentary series, parses the article body with the standard
library HTML parser, splits the inline ``ع N : ...`` comments into verse-linked
blocks, and stores them in the existing ``commentaries`` table with a ``source_url``.

Usage:
    python ingest_commentaries.py --books psalms,proverbs,matthew,john,romans,philippians

Env: DATABASE_URL. No extra third-party dependency (only httpx + stdlib parser).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Sequence

log = logging.getLogger("ingest_commentaries")

BASE_URL = "https://st-takla.org/bible/commentary/ar"
DEFAULT_DELAY = 1.5
DEFAULT_TIMEOUT = 35.0
MAX_RETRIES = 3
FATHER_NAME = "الموسوعة الكنسية لتفسير الكتاب المقدس"
FATHER_SLUG = "church_encyclopedia"
SOURCE_BOOK_OT = "الموسوعة الكنسية لتفسير العهد القديم"
SOURCE_BOOK_NT = "الموسوعة الكنسية لتفسير العهد الجديد"

# High-impact starter set; more books can be added incrementally with --books.
STARTER_BOOKS: tuple[str, ...] = ("psalms", "proverbs", "matthew", "john", "romans", "philippians")
BOOKS: dict[str, dict] = {
    "psalms": {"code": "PSA", "testament": "ot", "slug": "psalms", "width": 3},
    "proverbs": {"code": "PRO", "testament": "ot", "slug": "proverbs", "width": 2},
    "matthew": {"code": "MAT", "testament": "nt", "slug": "matthew", "width": 2},
    "john": {"code": "JHN", "testament": "nt", "slug": "john", "width": 2},
    "romans": {"code": "ROM", "testament": "nt", "slug": "romans", "width": 2},
    "philippians": {"code": "PHP", "testament": "nt", "slug": "philippians", "width": 2},
}
BOOK_ALIASES: dict[str, str] = {
    "psa": "psalms", "psalm": "psalms", "psalms": "psalms",
    "pro": "proverbs", "prov": "proverbs", "proverbs": "proverbs",
    "mat": "matthew", "matt": "matthew", "matthew": "matthew",
    "jhn": "john", "john": "john",
    "rom": "romans", "romans": "romans",
    "php": "philippians", "phil": "philippians", "philippians": "philippians",
}

_SECTION_RE = re.compile(r"^\(\s*[0-9٠-٩]+\s*\)\s*$")
_MARKER_RE = re.compile(r"^\s*ع\s*([0-9٠-٩]+)(?:\s*[-–—]\s*([0-9٠-٩]+))?\s*:\s*(.*)$")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def parse_books(raw: str | None) -> list[str]:
    """Parse --books (starter default) accepting keys, codes or common aliases."""
    if not raw or not raw.strip():
        return list(STARTER_BOOKS)
    out: list[str] = []
    for token in raw.split(","):
        key = BOOK_ALIASES.get(token.strip().lower())
        if not key:
            choices = ", ".join(STARTER_BOOKS)
            raise ValueError(f"unknown book {token!r}; choose from {choices}")
        if key not in out:
            out.append(key)
    return out


def chapter_url(book_key: str, chapter: int) -> str:
    spec = BOOKS[book_key]
    name = f"chapter-{int(chapter):0{spec['width']}d}.html"
    return f"{BASE_URL}/{spec['testament']}/church-encyclopedia/{spec['slug']}/{name}"


# ------------------------------------------------------------------------------------
# Clean article-only HTML text extraction
# ------------------------------------------------------------------------------------
_SKIP_TAGS = {"script", "style", "noscript", "table", "select", "option", "svg", "head"}
_BLOCK_TAGS = {"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "tr", "section", "article"}


class _BodyTextParser(HTMLParser):
    """Collect visible text inside <div id="bodytext">; skip scripts/styles/tables."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.in_body = False
        self.done = False
        self.depth = 0
        self.skip = 0
        self.parts: list[str] = []
        self._buf: list[str] = []

    def _flush(self) -> None:
        text = " ".join("".join(self._buf).split())
        if text:
            self.parts.append(text)
        self._buf = []

    def handle_starttag(self, tag: str, attrs):
        tag = tag.lower()
        if not self.in_body:
            if tag == "div" and dict(attrs).get("id", "").lower() == "bodytext":
                self.in_body = True
                self.depth = 1
            return
        if self.done:
            return
        if tag == "div":
            self.depth += 1
        if tag in _SKIP_TAGS:
            self.skip += 1
            return
        if self.skip:
            return
        if tag in _BLOCK_TAGS:
            self._flush()

    def handle_startendtag(self, tag: str, attrs):
        if self.in_body and not self.done and not self.skip and tag.lower() == "br":
            self._flush()

    def handle_endtag(self, tag: str):
        if not self.in_body or self.done:
            return
        tag = tag.lower()
        if tag == "div":
            self.depth -= 1
            if self.depth <= 0:
                self._flush()
                self.done = True
                self.in_body = False
                return
        if tag in _SKIP_TAGS:
            if self.skip > 0:
                self.skip -= 1
            return
        if self.skip:
            return
        if tag in _BLOCK_TAGS or tag == "br":
            self._flush()

    def handle_data(self, data: str):
        if self.in_body and not self.done and self.skip == 0:
            self._buf.append(data)

    def close(self):
        super().close()
        if self.in_body and not self.done:
            self._flush()
            self.done = True


def extract_body_lines(html_text: str) -> list[str]:
    parser = _BodyTextParser()
    parser.feed(html_text or "")
    parser.close()
    return parser.parts


@dataclass(frozen=True, slots=True)
class CommentaryBlock:
    start_verse: int
    end_verse: int
    text: str


def parse_commentary_blocks(html_text: str) -> list[CommentaryBlock]:
    """Split the article into ``ع N : ...`` commentary blocks (heading-safe)."""
    lines = [line.translate(_DIGITS) for line in extract_body_lines(html_text)]
    markers = [i for i, line in enumerate(lines) if _MARKER_RE.match(line)]
    blocks: list[CommentaryBlock] = []
    seen: set[tuple[int, int, str]] = set()
    for pos, index in enumerate(markers):
        match = _MARKER_RE.match(lines[index])
        if not match:
            continue
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else start
        body: list[str] = [match.group(3).strip()] if match.group(3).strip() else []
        limit = markers[pos + 1] if pos + 1 < len(markers) else len(lines)
        for j in range(index + 1, limit):
            line = lines[j]
            if _SECTION_RE.match(line):
                break
            body.append(line)
        text = " ".join(" ".join(body).split())
        key = (start, end, text)
        if text and len(text) >= 8 and key not in seen:
            seen.add(key)
            blocks.append(CommentaryBlock(start, max(start, end), text))
    return blocks


# ------------------------------------------------------------------------------------
# Polite HTTP fetcher (1.5s delay, retries)
# ------------------------------------------------------------------------------------
def decode_st_takla(content: bytes) -> str:
    # The legacy pages declare and serve windows-1256/cp1256 Arabic bytes.
    try:
        return content.decode("windows-1256")
    except UnicodeDecodeError:
        return content.decode("utf-8", errors="replace")


class PoliteFetcher:
    """Sequential fetcher with a fixed delay between requests and bounded retries."""

    RETRYABLE = {408, 425, 429, 500, 502, 503, 504}

    def __init__(self, *, delay: float = DEFAULT_DELAY, timeout: float = DEFAULT_TIMEOUT,
                 max_retries: int = MAX_RETRIES, client=None, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        if delay < 0:
            raise ValueError("delay must be non-negative")
        self.delay = float(delay)
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self._client = client
        self._owns_client = client is None
        self._sleep = sleep
        self._clock = clock
        self._last = 0.0
        self._had_request = False

    def _ensure_client(self):
        if self._client is None:
            import httpx
            self._client = httpx.Client(timeout=self.timeout, follow_redirects=True,
                                        headers={"User-Agent": "KalimaCommentaryIngest/1.0 (educational; polite)"})
        return self._client

    def get(self, url: str) -> str:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            wait = self.delay - (self._clock() - self._last) if self._had_request else 0.0
            if wait > 0:
                self._sleep(wait)
            self._last = self._clock()
            self._had_request = True
            try:
                response = self._ensure_client().get(url)
            except Exception as exc:  # noqa: BLE001 - retried below
                last_error = exc
                if attempt < self.max_retries:
                    self._sleep(self.delay * (2 ** attempt))
                    continue
                break
            if response.status_code == 200:
                return decode_st_takla(response.content)
            if response.status_code in self.RETRYABLE and attempt < self.max_retries:
                backoff = self.delay * (2 ** attempt)
                retry_after = (getattr(response, "headers", {}) or {}).get("Retry-After")
                try:
                    backoff = max(backoff, float(retry_after)) if retry_after else backoff
                except (TypeError, ValueError):
                    pass
                self._sleep(min(backoff, 30.0))
                continue
            raise RuntimeError(f"HTTP {response.status_code} for {url}")
        raise RuntimeError(f"failed to fetch {url}: {type(last_error).__name__}: {last_error}")

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None


# ------------------------------------------------------------------------------------
# Resume checkpoint + DB writes
# ------------------------------------------------------------------------------------
def load_checkpoint(path: Path) -> set[str]:
    done: set[str] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                done.add(f"{record['book']}:{int(record['chapter'])}")
            except (ValueError, KeyError, TypeError):
                continue
    return done


def append_checkpoint(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass


def ensure_commentary_schema(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("alter table commentaries add column if not exists source_url text")
        cur.execute("create index if not exists commentaries_source_url_idx on commentaries(source_url)")
    conn.commit()


def upsert_father(conn, slug: str = FATHER_SLUG, name_ar: str = FATHER_NAME) -> int:
    with conn.cursor() as cur:
        cur.execute("select id from fathers where slug=%s", (slug,))
        row = cur.fetchone()
        if row:
            return int(row[0])
        cur.execute("select id from fathers where name_ar=%s", (name_ar,))
        row = cur.fetchone()
        if row:
            return int(row[0])
        cur.execute("insert into fathers (name_ar, slug) values (%s, %s) returning id", (name_ar, slug))
        father_id = int(cur.fetchone()[0])
    conn.commit()
    return father_id


def _source_book(spec: dict) -> str:
    return SOURCE_BOOK_OT if spec['testament'] == 'ot' else SOURCE_BOOK_NT


def ingest_commentaries(books: Sequence[str] | None = None, *, work_dir: str | Path | None = None,
                        dsn: str | None = None, fetcher: PoliteFetcher | None = None,
                        delay: float = DEFAULT_DELAY) -> dict:
    import psycopg
    dsn = dsn or os.environ.get("DATABASE_URL")
    if not dsn:
        raise RuntimeError("DATABASE_URL is not set")
    selected = list(books) if books else list(STARTER_BOOKS)
    for key in selected:
        if key not in BOOKS:
            raise ValueError(f"unknown book key: {key}")
    work = Path(work_dir or os.environ.get("KALIMA_COMMENTARY_WORK") or "work/commentaries")
    work.mkdir(parents=True, exist_ok=True)
    ckpt = work / "checkpoint.jsonl"
    done = load_checkpoint(ckpt)
    own_fetcher = fetcher is None
    fetcher = fetcher or PoliteFetcher(delay=delay)
    report: dict = {"ok": [], "skipped": [], "empty": [], "failed": []}
    try:
        with psycopg.connect(dsn) as conn:
            ensure_commentary_schema(conn)
            father_id = upsert_father(conn)
            for book_key in selected:
                spec = BOOKS[book_key]
                code = spec["code"]
                rows = conn.execute(
                    "select id, chapter, verse_num from verses where book_code=%s order by chapter, verse_num",
                    (code,)).fetchall()
                chapters: dict[int, set[int]] = {}
                for row in rows:
                    verse_num = int(row[2])
                    chapters.setdefault(int(row[1]), set()).add(verse_num)
                if not chapters:
                    log.warning("no verses found for %s", code)
                    continue
                for chapter in sorted(chapters):
                    key = f"{code}:{chapter}"
                    if key in done:
                        report["skipped"].append(key)
                        continue
                    url = chapter_url(book_key, chapter)
                    try:
                        page = fetcher.get(url)
                        blocks = parse_commentary_blocks(page)
                        records = []
                        for block in blocks:
                            if block.start_verse not in chapters[chapter]:
                                continue
                            verse_id = f"{code}-{chapter}-{block.start_verse}"
                            records.append((verse_id, father_id, _source_book(spec), block.text[:12000], url))
                        if not records:
                            log.warning("%s parsed 0 usable commentary blocks", url)
                            report["empty"].append(key)
                            continue
                        with conn.cursor() as cur:
                            cur.execute("delete from commentaries where source_url=%s and father_id=%s",
                                        (url, father_id))
                            cur.executemany(
                                "insert into commentaries (verse_id, father_id, source_book, content, source_url) "
                                "values (%s, %s, %s, %s, %s)", records)
                        conn.commit()
                        append_checkpoint(ckpt, {"book": code, "chapter": chapter, "url": url,
                                                  "rows": len(records), "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                        done.add(key)
                        report["ok"].append({"key": key, "rows": len(records)})
                        log.info("%s %s -> %d commentary rows", code, chapter, len(records))
                    except Exception as exc:  # noqa: BLE001 - keep going, resume later
                        try:
                            conn.rollback()
                        except Exception:
                            pass
                        log.exception("commentary chapter %s failed: %s", key, exc)
                        report["failed"].append({"key": key, "error": f"{type(exc).__name__}: {exc}"[:300]})
    finally:
        if own_fetcher:
            fetcher.close()
    report["ok_count"] = len(report["ok"])
    report["skipped_count"] = len(report["skipped"])
    report["failed_count"] = len(report["failed"])
    report["empty_count"] = len(report["empty"])
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest st-takla.org Arabic chapter commentaries")
    parser.add_argument("--books", default=",".join(STARTER_BOOKS),
                        help="comma-separated: psalms, proverbs, matthew, john, romans, philippians")
    parser.add_argument("--work-dir", default=None, help="checkpoint directory")
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY, help="seconds between HTTP requests")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        books = parse_books(args.books)
        report = ingest_commentaries(books, work_dir=args.work_dir, delay=args.delay)
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}")
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not report["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

