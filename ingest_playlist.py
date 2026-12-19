"""Zero-download YouTube playlist ingestion for Kalima.

Fetches metadata + Arabic captions only (yt-dlp subtitle download, falling back to
``youtube-transcript-api``): no audio download, no Whisper, no R2 upload. Transcripts
are windowed into ~90-120s chunks, tagged with gemini-3.1-flash-lite via
``tagging.py``, embedded with Jina ``jina-embeddings-v3`` (task retrieval.passage,
1024-d) via ``embed_index.py``, and written to sermons + sermon_chunks with
``audio_url = NULL`` and a YouTube timestamp fallback URL.

Usage:
    python ingest_playlist.py --url <PLAYLIST_OR_VIDEO_URL> --speaker fr_ermia_youssef \
        --speaker-name "أبونا أرميا يوسف" [--limit N]

Env: DATABASE_URL, LLM_API_KEY, JINA_API_KEY (optional LLM_BASE_URL / LLM_MODEL).
"""
from __future__ import annotations

import argparse
import asyncio
import html
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence
from urllib.parse import parse_qs, urlparse

from arabic import normalize_ar
from chunking import Chunk, Segment

log = logging.getLogger("ingest_playlist")

WATCH_URL = "https://www.youtube.com/watch?v="
DEFAULT_TAGGING_MODEL = "gemini-3.1-flash-lite"
ARABIC_LANG = "ar"
ARABIC_ACCEPT_LANGUAGE = "ar,ar-EG;q=0.9,en;q=0.5"
MIN_CHUNK_SEC = 90.0
MAX_CHUNK_SEC = 120.0

_TAG_RE = re.compile(r"<[^>]+>")
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u200e\u200f\ufeff"), None)
_CUE_TIME_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})[\.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})[\.,](\d{3})")


@dataclass(frozen=True, slots=True)
class VideoMeta:
    video_id: str
    title: str
    duration_sec: int = 0


class TranscriptUnavailable(RuntimeError):
    """No Arabic captions found through yt-dlp or youtube-transcript-api."""


def clean_caption_text(text: str) -> str:
    """Strip caption markup/zero-width chars and collapse whitespace."""
    cleaned = _TAG_RE.sub("", html.unescape(text or ""))
    cleaned = cleaned.translate(_ZERO_WIDTH)
    return " ".join(cleaned.split())


def _is_noise_cue(text: str) -> bool:
    return not text or text in {"♪", "♫"} or (text.startswith("[") and text.endswith("]"))


def _dedupe_cues(cues: list[Segment]) -> list[Segment]:
    """Drop exact repeats and rolling auto-caption prefixes (same sentence re-sent)."""
    out: list[Segment] = []
    previous = ""
    for cue in cues:
        text = clean_caption_text(cue.text)
        if _is_noise_cue(text):
            continue
        if previous and text == previous:
            continue
        if previous and text.startswith(previous + " "):
            text = text[len(previous):].strip()
        if not text:
            continue
        out.append(Segment(float(cue.start), float(cue.end), text))
        previous = text if text == previous or not previous else (previous + " " + text).strip()
    return out


def _seconds(hours: str | None, minutes: str, seconds: str, millis: str) -> float:
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000.0


def parse_vtt(text: str) -> list[Segment]:
    """Parse WebVTT/SRT-like captions from yt-dlp into ordered segments."""
    lines = (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cues: list[Segment] = []
    i = 0
    while i < len(lines):
        match = _CUE_TIME_RE.search(lines[i])
        if not match:
            i += 1
            continue
        start = _seconds(match.group(1), match.group(2), match.group(3), match.group(4))
        end = _seconds(match.group(5), match.group(6), match.group(7), match.group(8))
        i += 1
        body: list[str] = []
        while i < len(lines) and lines[i].strip():
            if lines[i].strip().upper() in {"NOTE", "WEBVTT"}:
                break
            body.append(lines[i])
            i += 1
        raw = " ".join(body)
        cleaned = clean_caption_text(raw)
        if cleaned and end > start:
            cues.append(Segment(start, end, cleaned))
    cues.sort(key=lambda cue: cue.start)
    return _dedupe_cues(cues)


def chunk_transcript(segments: Sequence[Segment], *, min_sec: float = MIN_CHUNK_SEC,
                     max_sec: float = MAX_CHUNK_SEC) -> list[Chunk]:
    """Group captions into ~90-120s chunks with exact first-start/last-end timings."""
    if min_sec <= 0 or max_sec < min_sec:
        raise ValueError("need 0 < min_sec <= max_sec")
    ordered = sorted(
        (Segment(float(s.start), float(s.end), clean_caption_text(s.text)) for s in segments
         if s.text and clean_caption_text(s.text) and float(s.end) > float(s.start)),
        key=lambda s: s.start,
    )
    chunks: list[Chunk] = []
    current: list[Segment] = []

    def flush() -> None:
        nonlocal current
        if not current:
            return
        chunks.append(Chunk(
            start_sec=round(current[0].start, 3),
            end_sec=round(max(s.end for s in current), 3),
            text=" ".join(s.text.strip() for s in current).strip(),
        ))
        current = []

    for seg in ordered:
        if current:
            span_if_added = seg.end - current[0].start
            current_span = current[-1].end - current[0].start
            if span_if_added > max_sec and current_span >= min_sec * 0.6:
                flush()
        current.append(seg)
        span = current[-1].end - current[0].start
        if span >= min_sec and re.search(r"[.!?؟…۔]\s*$", current[-1].text):
            flush()
        elif span >= max_sec:
            flush()
    flush()
    return chunks


# ------------------------------------------------------------------------------------
# Caption retrieval (yt-dlp first, youtube-transcript-api fallback)
# ------------------------------------------------------------------------------------
def _default_transcript_api(video_id: str) -> list[Segment]:
    """Return [{start,duration,text}] via youtube-transcript-api (modern or legacy API)."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi  # type: ignore
    except Exception as exc:  # noqa: BLE001 - optional dependency
        raise TranscriptUnavailable("youtube-transcript-api is not installed") from exc
    languages = ["ar", "ar-EG", "ar-SA", "ar-orig"]
    items = None
    api = None
    try:
        api = YouTubeTranscriptApi()
    except Exception:
        api = None
    if api is not None and hasattr(api, "fetch"):
        items = api.fetch(video_id, languages=languages)
    elif hasattr(YouTubeTranscriptApi, "get_transcript"):
        items = YouTubeTranscriptApi.get_transcript(video_id, languages=languages)
    elif api is not None and hasattr(api, "list"):
        fetched = api.list(video_id)
        transcript = fetched.find_transcript(languages)
        items = transcript.fetch()
    if items is None:
        raise TranscriptUnavailable("youtube-transcript-api returned no transcript")
    out: list[Segment] = []
    for item in items:
        if isinstance(item, dict):
            start = float(item.get("start", 0.0))
            duration = float(item.get("duration", 0.0))
            text = str(item.get("text", ""))
        else:
            start = float(getattr(item, "start", 0.0))
            duration = float(getattr(item, "duration", 0.0))
            text = str(getattr(item, "text", ""))
        if text.strip() and duration > 0:
            out.append(Segment(start, start + duration, clean_caption_text(text)))
    return _dedupe_cues(out)


def _find_caption_file(video_id: str, video_dir: Path) -> Path | None:
    candidates = sorted(
        [*video_dir.glob(f"{video_id}*.vtt"), *video_dir.glob(f"{video_id}*.srt")],
        key=lambda p: (0 if ".ar" in p.name.lower() else 1, p.name),
    )
    return candidates[0] if candidates else None


def arabic_metadata_options() -> dict:
    """yt-dlp options that request original Arabic titles/metadata, not auto-translations."""
    return {
        "extractor_args": {"youtube": {"lang": [ARABIC_LANG]}},
        "http_headers": {"Accept-Language": ARABIC_ACCEPT_LANGUAGE},
    }


def fetch_arabic_captions(video_id: str, webpage_url: str, work_dir: str | Path, *,
                          runner: Callable[..., subprocess.CompletedProcess] | None = None,
                          transcript_api: Callable[[str], list[Segment]] | None = None,
                          yt_dlp_command: str | None = None, timeout: int = 300) -> list[Segment]:
    """Download only Arabic subtitles with yt-dlp, falling back to transcript API."""
    video_dir = Path(work_dir) / video_id
    video_dir.mkdir(parents=True, exist_ok=True)
    cached = _find_caption_file(video_id, video_dir)
    if cached is not None:
        parsed = parse_vtt(cached.read_text(encoding="utf-8", errors="replace"))
        if parsed:
            return parsed
    exe = yt_dlp_command or shutil.which("yt-dlp") or sys.executable
    command = [exe]
    if not yt_dlp_command and not shutil.which("yt-dlp"):
        command += ["-m", "yt_dlp"]
    command += [
        "--skip-download", "--write-auto-sub", "--write-sub", "--sub-langs", "ar,ar-orig",
        "--sub-format", "vtt", "--no-warnings", "--no-playlist",
        "--extractor-args", f"youtube:lang={ARABIC_LANG}",
        "--add-header", f"Accept-Language: {ARABIC_ACCEPT_LANGUAGE}",
        "-o", str(video_dir / "%(id)s"), webpage_url,
    ]
    log.info("fetching Arabic captions for %s via yt-dlp", video_id)
    try:
        completed = (runner or subprocess.run)(command, capture_output=True, text=True,
                                              timeout=timeout, check=False)
        if getattr(completed, "returncode", 1) != 0:
            log.warning("yt-dlp returned %s for %s; trying transcript API",
                        getattr(completed, "returncode", "?"), video_id)
    except Exception as exc:  # noqa: BLE001 - fallback must still run
        log.warning("yt-dlp failed for %s (%s); trying transcript API", video_id, type(exc).__name__)
    caption_file = _find_caption_file(video_id, video_dir)
    if caption_file is not None:
        parsed = parse_vtt(caption_file.read_text(encoding="utf-8", errors="replace"))
        if parsed:
            return parsed
    fetcher = transcript_api or _default_transcript_api
    try:
        fallback = fetcher(video_id)
    except Exception as exc:  # noqa: BLE001 - report a clean unavailable error
        raise TranscriptUnavailable(f"{video_id}: yt-dlp and transcript API both failed: {exc}") from exc
    if not fallback:
        raise TranscriptUnavailable(f"{video_id}: no Arabic transcript available")
    return _dedupe_cues(list(fallback))


# ------------------------------------------------------------------------------------
# Playlist metadata + skip logic
# ------------------------------------------------------------------------------------
def list_videos(url: str, limit: int | None = None, *, extractor=None) -> list[VideoMeta]:
    """Flat playlist extraction: metadata only, never media downloads."""
    if extractor is None:
        try:
            import yt_dlp
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("yt-dlp is required: pip install yt-dlp") from exc
        opts = {"quiet": True, "no_warnings": True, "skip_download": True,
                "extract_flat": "in_playlist", "noplaylist": False,
                **arabic_metadata_options()}
        if limit:
            opts["playlistend"] = int(limit)
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
    else:
        info = extractor(url, limit)
    if not isinstance(info, dict):
        return []
    entries = info.get("entries")
    sources = list(entries) if entries is not None else [info]
    videos: list[VideoMeta] = []
    for entry in sources:
        if not isinstance(entry, dict):
            continue
        video_id = str(entry.get("id") or "").strip()
        if not video_id:
            continue
        videos.append(VideoMeta(
            video_id=video_id,
            title=str(entry.get("title") or video_id).strip() or video_id,
            duration_sec=int(float(entry.get("duration") or 0)),
        ))
        if limit and len(videos) >= limit:
            break
    return videos


def existing_video_ids(conn, video_ids: Iterable[str]) -> set[str]:
    ids = [str(v) for v in video_ids if v]
    if not ids:
        return set()
    with conn.cursor() as cur:
        cur.execute(
            "select youtube_id, source_url from sermons where youtube_id = any(%s) or source_url ilike any(%s)",
            (ids, [f"%{video_id}%" for video_id in ids]),
        )
        found: set[str] = set()
        wanted = set(ids)
        for row in cur.fetchall():
            if not row:
                continue
            if row[0] and str(row[0]) in wanted:
                found.add(str(row[0]))
            if len(row) > 1 and row[1]:
                for video_id in ids:
                    if video_id in str(row[1]):
                        found.add(video_id)
        return found


def should_skip(video_id: str, existing_ids: set[str]) -> bool:
    return str(video_id) in existing_ids


# ------------------------------------------------------------------------------------
# Speaker upsert + schema helpers
# ------------------------------------------------------------------------------------
def ensure_schema(conn) -> None:
    """Apply the tiny idempotent schema changes this pipeline relies on."""
    with conn.cursor() as cur:
        cur.execute("alter table sermons alter column audio_url drop not null")
        cur.execute("alter table commentaries add column if not exists source_url text")
    conn.commit()


def upsert_speaker(conn, slug: str, name_ar: str | None = None) -> int:
    """Return existing speaker id, or insert a new slug with the required Arabic name."""
    slug = (slug or "").strip()
    if not slug:
        raise ValueError("--speaker slug is required")
    name = (name_ar or "").strip()
    with conn.cursor() as cur:
        cur.execute("select id, name_ar from speakers where slug=%s", (slug,))
        row = cur.fetchone()
        if row:
            if name and row[1] != name:
                cur.execute("update speakers set name_ar=%s where id=%s", (name, row[0]))
                conn.commit()
            return int(row[0])
        if not name:
            raise ValueError(f"speaker slug {slug!r} does not exist; pass --speaker-name")
        cur.execute("insert into speakers (name_ar, slug) values (%s, %s) returning id",
                    (name, slug))
        new_id = cur.fetchone()[0]
    conn.commit()
    log.info("created speaker %s (%s) id=%s", slug, name, new_id)
    return int(new_id)


# ------------------------------------------------------------------------------------
# Tagging + embeddings (reuse tagging.py / embed_index.py)
# ------------------------------------------------------------------------------------
async def _tag_async(items: list[dict], known_verses: set[str], ckpt: Path, *,
                     client, model: str, rpm: int, tpm: int, per_request: int,
                     workers: int) -> dict:
    import tagging
    return await tagging.tag_all(
        items, known_verses, ckpt, client=client, model=model,
        rpm=rpm, tpm=tpm, per_request=per_request, workers=workers,
    )


def tag_chunks(chunks: Sequence[Chunk], known_verses: set[str], ckpt: Path, *,
               model: str, client_factory=None, rpm: int = 8, tpm: int = 200_000,
               per_request: int = 2, workers: int = 2) -> list[dict]:
    """Tag chunks with gemini-3.1-flash-lite through tagging.tag_all; all ids or fail."""
    import tagging
    items = [{"id": i, "transcript": chunk.text} for i, chunk in enumerate(chunks, 1)]
    if not items:
        return []
    ckpt = Path(ckpt)
    done = tagging.load_done(ckpt)
    missing = [item["id"] for item in items if item["id"] not in done]
    if missing:
        async def run():
            client = (client_factory or tagging.make_client)()
            try:
                await _tag_async(items, known_verses, ckpt, client=client, model=model,
                                 rpm=rpm, tpm=tpm, per_request=per_request, workers=workers)
            finally:
                close = getattr(client, "close", None)
                if close is not None:
                    await close()
        asyncio.run(run())
        done = tagging.load_done(ckpt)
        missing = [item["id"] for item in items if item["id"] not in done]
    if missing:
        raise RuntimeError(f"tagging incomplete: {len(missing)} chunk(s) have no tags yet")
    return [done[item["id"]] for item in items]


def embed_chunks(embedder, texts: Sequence[str], *, batch_size: int = 100) -> list[tuple[float, ...]]:
    import embed_index
    vectors: list[tuple[float, ...]] = []
    for start in range(0, len(texts), max(1, batch_size)):
        batch = list(texts[start:start + max(1, batch_size)])
        vectors.extend(embedder.batch_embed(batch, task=embed_index.TASK_DOCUMENT))
    return vectors


# ------------------------------------------------------------------------------------
# DB save
# ------------------------------------------------------------------------------------
def save_playlist_sermon(conn, *, speaker_id: int, meta: VideoMeta, chunks: Sequence[Chunk],
                         tags: Sequence[dict], vectors: Sequence[Sequence[float]]) -> int:
    """Transactional sermon + chunks write; audio_url stays NULL (YouTube fallback)."""
    import embed_index
    if not (len(chunks) == len(tags) == len(vectors)):
        raise ValueError("chunks, tags and vectors must have the same length")
    duration = int(meta.duration_sec or 0) or int(round(chunks[-1].end_sec)) if chunks else int(meta.duration_sec or 0)
    duration = max(1, duration)
    source_url = f"{WATCH_URL}{meta.video_id}"
    title = (meta.title or meta.video_id).strip() or meta.video_id
    with conn.cursor() as cur:
        cur.execute(
            "insert into sermons (speaker_id, title, audio_url, duration_sec, source_url, youtube_id, language, transcript_status) "
            "values (%s, %s, NULL, %s, %s, %s, 'ar-EG', 'transcribed') "
            "on conflict (youtube_id) do update set speaker_id=excluded.speaker_id, title=excluded.title, "
            "audio_url=NULL, duration_sec=excluded.duration_sec, source_url=excluded.source_url, "
            "transcript_status='transcribed' returning id",
            (int(speaker_id), title, duration, source_url, meta.video_id),
        )
        sermon_id = int(cur.fetchone()[0])
        cur.execute("delete from sermon_chunks where sermon_id=%s", (sermon_id,))
        rows = []
        for chunk, tag, vector in zip(chunks, tags, vectors):
            rows.append((
                sermon_id, chunk.start_sec, chunk.end_sec, chunk.text, normalize_ar(chunk.text),
                list(tag.get("emotion_tags") or []), list(tag.get("topic_tags") or []),
                list(tag.get("linked_verse_ids") or []), embed_index.vector_literal(vector),
            ))
        cur.executemany(
            "insert into sermon_chunks (sermon_id, start_sec, end_sec, transcript, transcript_normalized, "
            "emotion_tags, topic_tags, linked_verse_ids, embedding) "
            "values (%s, %s, %s, %s, %s, %s, %s, %s, %s::halfvec)", rows)
    conn.commit()
    return sermon_id


# ------------------------------------------------------------------------------------
# Orchestration + CLI
# ------------------------------------------------------------------------------------
def ingest_playlist(url: str, speaker_slug: str, speaker_name: str | None = None, *, limit: int | None = None,
                    work_dir: str | Path | None = None, dsn: str | None = None,
                    caption_fetcher=fetch_arabic_captions, embedder=None,
                    tag_model: str = DEFAULT_TAGGING_MODEL, client_factory=None) -> dict:
    import embed_index
    import psycopg
    import tagging
    dsn = dsn or os.environ.get("DATABASE_URL")
    if not dsn:
        raise RuntimeError("DATABASE_URL is not set")
    work = Path(work_dir or os.environ.get("KALIMA_PLAYLIST_WORK") or "work/playlist")
    work.mkdir(parents=True, exist_ok=True)
    report: dict = {"ok": [], "skipped": [], "failed": []}
    with psycopg.connect(dsn) as conn:
        ensure_schema(conn)
        speaker_id = upsert_speaker(conn, speaker_slug, speaker_name)
        videos = list_videos(url, limit)
        existing = existing_video_ids(conn, [video.video_id for video in videos])
        known_verses = tagging.fetch_verse_ids(dsn)
        owned_embedder = embedder is None
        if embedder is None:
            embedder = embed_index.make_embedder(os.environ.get("JINA_API_KEY"), batch_size=100)
        try:
            for meta in videos:
                if should_skip(meta.video_id, existing):
                    log.info("skip existing video %s", meta.video_id)
                    report["skipped"].append(meta.video_id)
                    continue
                try:
                    webpage_url = f"{WATCH_URL}{meta.video_id}"
                    segments = caption_fetcher(meta.video_id, webpage_url, work)
                    chunks = chunk_transcript(segments)
                    if not chunks:
                        raise TranscriptUnavailable(f"{meta.video_id}: transcript produced no chunks")
                    ckpt = work / meta.video_id / "tags.jsonl"
                    tags = tag_chunks(chunks, known_verses, ckpt, model=tag_model,
                                      client_factory=client_factory)
                    vectors = embed_chunks(embedder, [chunk.text for chunk in chunks],
                                           batch_size=getattr(embedder, "batch_size", 100))
                    sermon_id = save_playlist_sermon(
                        conn, speaker_id=speaker_id, meta=meta, chunks=chunks, tags=tags, vectors=vectors)
                    report["ok"].append({"video_id": meta.video_id, "sermon_id": sermon_id,
                                         "chunks": len(chunks)})
                    log.info("ingested %s -> sermon %s (%d chunks)", meta.video_id, sermon_id, len(chunks))
                except Exception as exc:  # noqa: BLE001 - one bad video must not stop the playlist
                    log.exception("playlist video %s failed: %s", meta.video_id, exc)
                    report["failed"].append({"video_id": meta.video_id,
                                             "error": f"{type(exc).__name__}: {exc}"[:300]})
        finally:
            if owned_embedder:
                embedder.close()
    report["ok_count"] = len(report["ok"])
    report["skipped_count"] = len(report["skipped"])
    report["failed_count"] = len(report["failed"])
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Zero-download YouTube playlist ingestion")
    parser.add_argument("--url", required=True, help="YouTube playlist or single video URL")
    parser.add_argument("--speaker", required=True, help="speaker slug, e.g. fr_ermia_youssef")
    parser.add_argument("--speaker-name", default=None, help="Arabic speaker name for a new slug")
    parser.add_argument("--limit", type=int, default=None, help="max videos to consider")
    parser.add_argument("--work-dir", default=None, help="cache/checkpoint directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    report = ingest_playlist(args.url, args.speaker, args.speaker_name,
                             limit=args.limit, work_dir=args.work_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not report["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
