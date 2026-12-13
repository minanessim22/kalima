"""Download the Arabic Smith & Van Dyck Bible and convert it for `ingest_bible.py`.

The getbible.net `arabicsv` edition is fully diacritized (tashkeel preserved):
66 books, 31,102 verses, KJV versification. Source:

    https://api.getbible.net/v2/arabicsv.json

License note: the getbible metadata says "Copyrighted; Permission granted to
distribute non-commercially in SWORD format". The underlying 1865 Van Dyck text
is public domain, but this digitization carries its own terms — verify before
any commercial distribution. An undiacritized alternative (which does NOT meet
the diacritics requirement) is:

    https://raw.githubusercontent.com/tobias-graf-p/bible-sources/master/json/ar_svd.json

Usage (from the repository root):

    python tools/convert_vandyck.py --download --out vandyck.json
    python tools/convert_vandyck.py --source arabicsv.json --out vandyck.json

Output schema (a JSON list accepted by `ingest_bible.py`):

    [{"book_code": "MAT", "chapter": 11, "verse": 28,
      "text_diacritized": "تَعَالَوْا إِلَيَّ ..."}]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from books import BOOKS, BOOK_CODES  # noqa: E402

SOURCE_URL = "https://api.getbible.net/v2/arabicsv.json"
EXPECTED_BOOKS = 66
EXPECTED_VERSES = 31_102


def download_source(url: str) -> Path:
    """Download the source JSON to a temporary file (the caller deletes it)."""
    request = urllib.request.Request(url, headers={"User-Agent": "kalima-vandyck-converter/1.0"})
    print(f"downloading {url} ...")
    with urllib.request.urlopen(request, timeout=180) as response:  # noqa: S310 - fixed dataset URL
        payload = response.read()
    if not payload:
        raise RuntimeError("downloaded source is empty")
    handle = tempfile.NamedTemporaryFile(prefix="arabicsv_", suffix=".json", delete=False)
    handle.write(payload)
    handle.close()
    print(f"downloaded {len(payload) / 1_048_576:.1f} MB")
    return Path(handle.name)


def load_source(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"cannot read source {path}: {error}") from error


def _source_books(data: object) -> list[dict]:
    if isinstance(data, dict) and isinstance(data.get("books"), list):
        books = data["books"]
    elif isinstance(data, list):
        books = data
    else:
        raise SystemExit("unsupported source structure: expected getbible object with 'books'")
    if len(books) != EXPECTED_BOOKS:
        raise SystemExit(f"expected {EXPECTED_BOOKS} books, found {len(books)}")
    return books


def convert(data: object) -> list[dict]:
    """Map books by getbible `nr` (1=Genesis … 66=Revelation) to books.py codes."""
    books = _source_books(data)
    by_nr: dict[int, dict] = {}
    for index, book in enumerate(books, start=1):
        try:
            nr = int(book.get("nr", index))
        except (TypeError, ValueError) as error:
            raise SystemExit(f"invalid book number in source: {error}") from error
        if not 1 <= nr <= EXPECTED_BOOKS or nr in by_nr:
            raise SystemExit(f"invalid or duplicate book number: {nr}")
        by_nr[nr] = book
    if set(by_nr) != set(range(1, EXPECTED_BOOKS + 1)):
        raise SystemExit("source does not contain the full 1..66 canon")

    records: list[dict] = []
    seen: set[tuple[str, int, int]] = set()
    chapters = Counter()
    for nr in range(1, EXPECTED_BOOKS + 1):
        book_code = BOOKS[nr - 1][0]
        book_chapters = by_nr[nr].get("chapters")
        if not isinstance(book_chapters, list):
            raise SystemExit(f"book {nr} has no chapters list")
        for chapter in book_chapters:
            chapter_number = int(chapter["chapter"])
            chapters[book_code] += 1
            for verse in chapter["verses"]:
                verse_number = int(verse["verse"])
                text = str(verse["text"]).strip()
                if not text:
                    raise SystemExit(f"empty text at {book_code} {chapter_number}:{verse_number}")
                key = (book_code, chapter_number, verse_number)
                if key in seen:
                    raise SystemExit(f"duplicate verse {key}")
                seen.add(key)
                records.append(
                    {
                        "book_code": book_code,
                        "chapter": chapter_number,
                        "verse": verse_number,
                        "text_diacritized": text,
                    }
                )

    used_codes = {record["book_code"] for record in records}
    if used_codes != BOOK_CODES:
        raise SystemExit(f"book code mismatch; missing {sorted(BOOK_CODES - used_codes)}")
    if len(records) != EXPECTED_VERSES:
        print(f"WARNING: expected {EXPECTED_VERSES} verses, found {len(records)}")
    return records


def summarize(records: list[dict]) -> None:
    diacritics = sum(
        1
        for record in records
        for char in record["text_diacritized"]
        if "\u064b" <= char <= "\u0652"
    )
    print(
        f"validated: {len(records)} verses, "
        f"{len({r['book_code'] for r in records})} books, "
        f"{diacritics:,} tashkeel marks"
    )
    for book_code in ("GEN", "PSA", "MAT", "JHN", "REV"):
        sample = next(r for r in records if r["book_code"] == book_code)
        print(f"  sample {book_code} {sample['chapter']}:{sample['verse']} -> {sample['text_diacritized'][:70]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, help="local getbible ar_svd JSON")
    parser.add_argument("--download", action="store_true", help="download from getbible.net")
    parser.add_argument("--url", default=SOURCE_URL, help="override the source URL")
    parser.add_argument("--out", type=Path, default=ROOT / "vandyck.json")
    args = parser.parse_args()

    if args.source is not None:
        source_path = args.source
        cleanup = False
    elif args.download:
        source_path = download_source(args.url)
        cleanup = True
    else:
        parser.error("pass --download or --source")

    try:
        records = convert(load_source(source_path))
        args.out.write_text(
            json.dumps(records, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        summarize(records)
        print(f"wrote {args.out} ({args.out.stat().st_size / 1_048_576:.1f} MB)")
    finally:
        if cleanup:
            source_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
