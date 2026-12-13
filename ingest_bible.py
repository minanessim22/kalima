"""Validate + load Van Dyck JSON into Supabase.
Usage: python ingest_bible.py vandyck.json [--dry-run]   (needs DATABASE_URL unless --dry-run)
Accepted record keys: book_code, chapter, verse|verse_num, text_diacritized."""
from __future__ import annotations
import argparse, json, logging, os, sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from arabic import VerseRef, normalize_ar
from books import BOOKS, BOOK_CODES

log = logging.getLogger("bible")
EXPECTED_VERSES = 31102  # approximate; mismatch is a warning only


class ValidationError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Verse:
    id: str
    book_code: str
    chapter: int
    verse_num: int
    text_diacritized: str
    text_normalized: str


def load_and_validate(path: Path) -> list[Verse]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValidationError("top-level JSON must be a list of verse records")
    errors: list[str] = []
    seen: set[str] = set()
    out: list[Verse] = []
    for i, r in enumerate(raw):
        try:
            code = str(r["book_code"]).strip().upper()
            ch = int(r["chapter"])
            vs = int(r.get("verse", r.get("verse_num")))
            text = str(r["text_diacritized"]).strip()
            if code not in BOOK_CODES:
                raise ValueError(f"unknown book_code {code!r}")
            if not text:
                raise ValueError("empty text")
            ref = VerseRef(code, ch, vs)
            if ref.id in seen:
                raise ValueError(f"duplicate {ref.id}")
            norm = normalize_ar(text)
            if not norm:
                raise ValueError("text empty after normalization")
        except (KeyError, TypeError, ValueError) as e:
            errors.append(f"record {i}: {e}")
            continue
        seen.add(ref.id)
        out.append(Verse(ref.id, code, ch, vs, text, norm))
    if errors:
        for e in errors[:25]:
            log.error(e)
        raise ValidationError(f"{len(errors)} invalid records (first 25 logged)")

    # structural checks: verse gaps are warnings (some editions differ)
    by_chapter: dict[tuple[str, int], list[int]] = defaultdict(list)
    for v in out:
        by_chapter[(v.book_code, v.chapter)].append(v.verse_num)
    for (b, c), nums in by_chapter.items():
        nums.sort()
        if nums[0] != 1 or nums[-1] != len(nums):
            log.warning("gap in %s %d: have %d verses, max %d", b, c, len(nums), nums[-1])
    missing = BOOK_CODES - {v.book_code for v in out}
    if missing:
        log.warning("missing books: %s", sorted(missing))
    if abs(len(out) - EXPECTED_VERSES) > 150:
        log.warning("verse count %d far from expected ~%d", len(out), EXPECTED_VERSES)
    return out


UPSERT_BOOK = ("insert into books (code,name_ar,testament,book_order) values (%s,%s,%s,%s) "
               "on conflict (code) do update set name_ar=excluded.name_ar")
UPSERT_VERSE = ("insert into verses (id,book_code,chapter,verse_num,text_diacritized,text_normalized) "
                "values (%s,%s,%s,%s,%s,%s) on conflict (id) do update set "
                "text_diacritized=excluded.text_diacritized, text_normalized=excluded.text_normalized")


def load_to_db(verses: list[Verse], dsn: str, batch: int = 1000) -> None:
    import psycopg  # lazy: not needed for --dry-run
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.executemany(UPSERT_BOOK, [(c, n, t, i + 1) for i, (c, n, t) in enumerate(BOOKS)])
        for s in range(0, len(verses), batch):
            cur.executemany(UPSERT_VERSE, [(v.id, v.book_code, v.chapter, v.verse_num,
                                             v.text_diacritized, v.text_normalized)
                                            for v in verses[s:s + batch]])
            log.info("upserted %d/%d", min(s + batch, len(verses)), len(verses))
        conn.commit()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        verses = load_and_validate(a.json_path)
    except (ValidationError, OSError, json.JSONDecodeError) as e:
        log.error("%s", e)
        return 1
    log.info("validated %d verses", len(verses))
    if not a.dry_run:
        dsn = os.environ.get("DATABASE_URL")
        if not dsn:
            log.error("DATABASE_URL not set")
            return 1
        load_to_db(verses, dsn)
    return 0


if __name__ == "__main__":
    sys.exit(main())
