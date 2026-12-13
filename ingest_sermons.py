"""Sermon pipeline: yt-dlp -> opus 48k mono -> R2 -> faster-whisper -> chunks -> Supabase.
Env: DATABASE_URL, R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET, R2_PUBLIC_BASE"""
from __future__ import annotations
import json, logging, os
from dataclasses import asdict
from pathlib import Path

from arabic import normalize_ar
from chunking import Chunk, Segment, chunk_segments

log = logging.getLogger("sermons")

# Church vocabulary bias for Whisper. Keep short (the prompt window is ~224 tokens).
CHURCH_TERMS = ("القداس، التناول، أب الاعتراف، المعمودية، الكتاب المقدس، أبونا بولس جورج، "
                "الكنيسة القبطية الأرثوذكسية، التوبة، الصوم الكبير، الإنجيل، المزمور، المسيح، العذراء مريم")
INITIAL_PROMPT = "عظة كنسية بالعامية المصرية عن الحياة مع الله. كلمات: " + CHURCH_TERMS


def download_audio(url: str, out_dir: Path) -> dict:
    import yt_dlp
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "opus"}],
        "postprocessor_args": {"ffmpeg": ["-ac", "1", "-b:a", "48k"]},
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    path = out_dir / f"{info['id']}.opus"
    if not path.exists():
        raise FileNotFoundError(path)
    return {"youtube_id": info["id"], "title": info.get("title") or info["id"],
            "duration_sec": int(info.get("duration") or 0), "path": path, "source_url": url}


def transcribe(audio: Path, cache: Path, model=None) -> list[Segment]:
    """Cached on disk so Colab disconnects don't cost a re-transcription."""
    if cache.exists():
        return [Segment(**d) for d in json.loads(cache.read_text(encoding="utf-8"))]
    if model is None:
        from faster_whisper import WhisperModel
        model = WhisperModel("large-v3", device="cuda", compute_type="int8_float16")
    kw = dict(language="ar", beam_size=5, vad_filter=True,
              condition_on_previous_text=False,   # limits looping hallucinations
              initial_prompt=INITIAL_PROMPT)       # NB: with the line above, only guides the 1st window
    try:
        segs, _ = model.transcribe(str(audio), hotwords=CHURCH_TERMS, **kw)  # hotwords apply to every window
    except TypeError:  # older faster-whisper without `hotwords`
        log.warning("faster-whisper lacks hotwords; upgrade it for better church-term accuracy")
        segs, _ = model.transcribe(str(audio), **kw)
    out = [Segment(s.start, s.end, s.text.strip()) for s in segs if s.text.strip()]
    cache.write_text(json.dumps([asdict(s) for s in out], ensure_ascii=False), encoding="utf-8")
    return out


def upload_r2(path: Path, key: str) -> str:
    import boto3
    s3 = boto3.client("s3", endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
                      aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                      aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"], region_name="auto")
    s3.upload_file(str(path), os.environ["R2_BUCKET"], key, ExtraArgs={"ContentType": "audio/ogg"})
    return f"{os.environ['R2_PUBLIC_BASE'].rstrip('/')}/{key}"


def save_sermon(meta: dict, audio_url: str, chunks: list[Chunk], speaker_slug: str, dsn: str) -> int:
    import psycopg
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("select id from speakers where slug=%s", (speaker_slug,))
        row = cur.fetchone()
        if not row:
            raise LookupError(f"speaker slug not found: {speaker_slug} (run 002_sources.sql)")
        cur.execute(
            "insert into sermons (speaker_id,title,audio_url,duration_sec,source_url,youtube_id,transcript_status) "
            "values (%s,%s,%s,%s,%s,%s,'transcribed') on conflict (youtube_id) do update set "
            "title=excluded.title, audio_url=excluded.audio_url, duration_sec=excluded.duration_sec, "
            "transcript_status='transcribed' returning id",
            (row[0], meta["title"], audio_url, max(meta["duration_sec"], 1), meta["source_url"], meta["youtube_id"]))
        sid = cur.fetchone()[0]
        cur.execute("delete from sermon_chunks where sermon_id=%s", (sid,))  # idempotent re-runs
        cur.executemany(
            "insert into sermon_chunks (sermon_id,start_sec,end_sec,transcript,transcript_normalized) "
            "values (%s,%s,%s,%s,%s)",
            [(sid, c.start_sec, c.end_sec, c.text, normalize_ar(c.text)) for c in chunks])
        conn.commit()
    return sid


def ingest(url: str, speaker_slug: str, work: Path, model=None) -> int:
    meta = download_audio(url, work / "audio")
    segs = transcribe(meta["path"], work / "transcripts" / f"{meta['youtube_id']}.json", model)
    chunks = chunk_segments(segs)
    audio_url = upload_r2(meta["path"], f"sermons/{speaker_slug}/{meta['youtube_id']}.opus")
    sid = save_sermon(meta, audio_url, chunks, speaker_slug, os.environ["DATABASE_URL"])
    log.info("sermon %s: %d segments -> %d chunks", sid, len(segs), len(chunks))
    return sid
