# tools — Data preparation utilities

Part of [Kalima](../README.md), the empathy-first, zero-hallucination Arabic spiritual companion.

This folder contains small, standard-library-only helpers used to prepare data for the
M1–M3 pipelines. Generated data files are intentionally **not** committed.

## `convert_vandyck.py`

Downloads/converts the Arabic **Smith & Van Dyck (SVD)** Bible into the JSON format
accepted by [`ingest_bible.py`](../ingest_bible.py).

- Source: [getbible.net `arabicsv`](https://api.getbible.net/v2/arabicsv.json) — fully
  diacritized Arabic, KJV versification.
- Output: a JSON list of `{"book_code", "chapter", "verse", "text_diacritized"}` records.
- Validation: exactly **66 books / 31,102 verses**, all `book_code` values matching
  [`books.py`](../books.py), no duplicate verses.

### Usage

From the repository root:

```powershell
# Download from getbible and write ./vandyck.json (≈9 MB)
python tools/convert_vandyck.py --download --out vandyck.json

# Or convert an already-downloaded local source
python tools/convert_vandyck.py --source arabicsv.json --out vandyck.json
```

Options:

| Flag | Meaning |
|---|---|
| `--download` | Download the default getbible source before converting |
| `--source PATH` | Use a local getbible-format JSON instead |
| `--url URL` | Override the source URL used by `--download` |
| `--out PATH` | Output path (default: `vandyck.json` at the repo root) |

The downloaded source is written to a temporary file and deleted after conversion.

### Validate the output

```powershell
python ingest_bible.py vandyck.json --dry-run
# INFO validated 31102 verses
```

The expected sample is `MAT-11-28`:

```text
تَعَالَوْا إِلَيَّ يا جَمِيعَ ٱلْمُتْعَبِينَ وَٱلثَّقِيلِي ٱلْأَحْمَالِ، وَأَنَا أُرِيحُكُمْ.
```

To use it in Colab/NB1, upload it to:

```text
MyDrive/kalima/vandyck.json
```

`vandyck.json` is covered by the root `.gitignore`; do not commit generated datasets.

### Source and license

The getbible metadata describes this digitization as *“Copyrighted; Permission granted
to distribute non-commercially in SWORD format”* (source: `arabicbible.com`, v2.3).
The underlying 1865 Van Dyck translation is public domain, but this digital edition
carries its own terms. Verify permission or use a permissively licensed diacritized
edition before commercial distribution.

An undiacritized alternative is
[`tobias-graf-p/bible-sources/ar_svd.json`](https://raw.githubusercontent.com/tobias-graf-p/bible-sources/master/json/ar_svd.json);
it does **not** meet the project's diacritics requirement.

## Related

- [NB1 — Ingestion & Whisper](../NB1_Ingestion_and_Whisper.ipynb)
- [M2 ingestion pipeline](../ingest_bible.py)
- [Root README](../README.md)
