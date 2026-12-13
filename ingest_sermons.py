"""Sermon pipeline: local audio or yt-dlp -> 48 kbps mono Opus -> R2 -> faster-whisper -> chunks -> Supabase.

Preferred path when YouTube blocks Colab IPs: download on your PC with
`yt-dlp -f bestaudio --write-info-json -o "%(id)s.%(ext)s" URL`,
put the `.webm`/`.opus`/`.mp3`/`.m4a` + matching `.info.json` in
`MyDrive/kalima/audio_in/`, then call
`ingest_local(audio_dir, speaker_slug, work_dir, whisper_model)`.

Env: DATABASE_URL, R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY,
     R2_BUCKET, R2_PUBLIC_BASE
"""
from __future__ import annotations
import json, logging, os, subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from arabic import normalize_ar
from chunking import Chunk, Segment, chunk_segments

log = logging.getLogger("sermons")

# Church/Coptic vocabulary bias for Whisper. Keep short (the prompt window is ~224 tokens).
CHURCH_TERMS = ("القداس الإلهي، التناول، أب الاعتراف، المعمودية، الكتاب المقدس، أبونا بولس جورج، "
                "الكنيسة القبطية الأرثوذكسية، التوبة، الصوم الكبير، الإنجيل، المزمور، المسيح، "
                "العذراء مريم، الأجبية، الإبركسيس، الكاثوليكون، القطمارس، السنكسار، الشماس، "
                "التسبحة، الألحان، اللحن الكنسي، البابا، الأسقف، القمص، الكاهن")
INITIAL_PROMPT = "عظة كنسية بالعامية المصرية عن الحياة مع الله. كلمات: " + CHURCH_TERMS

AUDIO_EXTENSIONS = (".webm", ".opus", ".mp3", ".m4a")
INFO_SUFFIX = ".info.json"
CONTENT_TYPES = {
    ".webm": "audio/webm",
    ".opus": "audio/ogg",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
}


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
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps([asdict(s) for s in out], ensure_ascii=False), encoding="utf-8")
    return out


def content_type_for(path: Path) -> str:
    """Pick the R2 Content-Type from the original audio extension."""
    return CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")


def transcode_to_opus(source: Path, destination: Path) -> Path:
    """Convert any input to 48 kbps mono Ogg Opus with ffmpeg (yt-dlp-equivalent)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source),
        "-vn", "-ac", "1", "-ar", "48000",
        "-c:a", "libopus", "-b:a", "48k",
        "-f", "ogg", str(destination),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except FileNotFoundError as error:
        raise RuntimeError("ffmpeg not found; install ffmpeg before local ingestion") from error
    if result.returncode != 0:
        tail = (result.stderr or "").strip()[-800:]
        raise RuntimeError(f"ffmpeg failed for {source.name}: {tail}")
    if not destination.exists() or destination.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg produced no output for {source.name}")
    return destination


def upload_r2(path: Path, key: str, content_type: str | None = None) -> str:
    import boto3
    s3 = boto3.client("s3", endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
                      aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                      aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"], region_name="auto")
    s3.upload_file(str(path), os.environ["R2_BUCKET"], key,
                   ExtraArgs={"ContentType": content_type or content_type_for(path)})
    return f"{os.environ['R2_PUBLIC_BASE'].rstrip('/')}/{key}"


@dataclass(frozen=True, slots=True)
class LocalEpisode:
    """One audio file from `audio_in/` and its yt-dlp `.info.json`, if present."""

    audio: Path
    info: dict | None

    @property
    def youtube_id(self) -> str | None:
        if not self.info:
            return None
        value = self.info.get("id")
        return str(value).strip() if value else None


def _read_info(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        log.warning("cannot read %s: %s", path.name, error)
        return None
    return data if isinstance(data, dict) else None


def find_local_episodes(audio_dir: str | Path) -> list[LocalEpisode]:
    """Pair audio files in `audio_dir` with their `*.info.json` by stem or yt-dlp id.

    Matching works for either `-o "%(id)s.%(ext)s"` (identical stems) or the
    default `<title> [<id>].<ext>` naming (the id is found inside the stem).
    """
    directory = Path(audio_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"audio directory not found: {directory}")

    info_by_stem: dict[str, dict] = {}
    info_by_id: dict[str, dict] = {}
    for info_path in sorted(directory.iterdir()):
        if not info_path.is_file() or not info_path.name.lower().endswith(INFO_SUFFIX):
            continue
        info = _read_info(info_path)
        if info is None:
            continue
        stem = info_path.name[: -len(INFO_SUFFIX)]
        info_by_stem[stem] = info
        youtube_id = str(info.get("id", "")).strip()
        if youtube_id:
            info_by_id[youtube_id] = info

    episodes: list[LocalEpisode] = []
    for audio in sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    ):
        info = info_by_stem.get(audio.stem)
        if info is None:
            info = next(
                (candidate for youtube_id, candidate in info_by_id.items() if youtube_id in audio.stem),
                None,
            )
        episodes.append(LocalEpisode(audio=audio, info=info))
    return episodes


def episode_meta(episode: LocalEpisode) -> dict:
    """Turn yt-dlp info into the fields `save_sermon` expects."""
    if episode.info is None:
        raise ValueError(f"missing matching .info.json for {episode.audio.name}")
    info = episode.info
    youtube_id = str(info.get("id") or "").strip()
    if not youtube_id:
        raise ValueError(f"{episode.audio.name}: .info.json has no id")
    title = str(info.get("title") or episode.audio.stem).strip() or episode.audio.stem
    source_url = info.get("webpage_url") or info.get("original_url")
    try:
        duration_sec = int(float(info.get("duration") or 0))
    except (TypeError, ValueError):
        duration_sec = 0
    return {
        "youtube_id": youtube_id,
        "title": title,
        "source_url": source_url,
        "duration_sec": duration_sec,
    }


def ingest_local(audio_dir: str | Path, speaker_slug: str, work_dir: str | Path,
                 whisper_model=None) -> dict:
    """Ingest PC-downloaded sermon audio (no yt-dlp), idempotently.

    For each `.webm`/`.opus`/`.mp3`/`.m4a` plus `.info.json` pair:
      1. read metadata (id/title/webpage_url/duration),
      2. transcode to 48 kbps mono Opus with ffmpeg,
      3. transcribe the Opus with the cached faster-whisper wrapper (church prompt),
      4. semantically chunk (300-450 words) with timestamps,
      5. upload the normalized Opus to R2,
      6. upsert `sermons` by `youtube_id` and replace its chunks.

    Returns `{"ok": [...], "failed": [...], "ok_count": n, "failed_count": n}`.
    Missing info JSON or a bad file is recorded in `failed` without stopping the batch.
    """
    directory = Path(audio_dir)
    work = Path(work_dir)
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        raise RuntimeError("DATABASE_URL is not set")
    episodes = find_local_episodes(directory)
    if not episodes:
        raise FileNotFoundError(
            f"no {'/'.join(AUDIO_EXTENSIONS)} files in {directory}"
        )
    work.mkdir(parents=True, exist_ok=True)
    (work / "transcripts").mkdir(parents=True, exist_ok=True)
    (work / "audio").mkdir(parents=True, exist_ok=True)

    report: dict = {"ok": [], "failed": []}
    for episode in episodes:
        try:
            meta = episode_meta(episode)
            opus_path = work / "audio" / f"{meta['youtube_id']}.opus"
            transcode_to_opus(episode.audio, opus_path)
            cache = work / "transcripts" / f"{meta['youtube_id']}.json"
            segments = transcribe(opus_path, cache, whisper_model)
            chunks = chunk_segments(segments)
            if not chunks:
                raise ValueError("no speech recognized")
            key = f"sermons/{speaker_slug}/{meta['youtube_id']}.opus"
            audio_url = upload_r2(opus_path, key)
            sermon_id = save_sermon(meta, audio_url, chunks, speaker_slug, dsn)
            entry = {
                "file": episode.audio.name,
                "opus_file": opus_path.name,
                "youtube_id": meta["youtube_id"],
                "sermon_id": sermon_id,
                "chunks": len(chunks),
                "audio_url": audio_url,
            }
            report["ok"].append(entry)
            log.info("local sermon %s: %s -> %s (%d chunks)", sermon_id,
                     episode.audio.name, opus_path.name, len(chunks))
        except Exception as error:  # noqa: BLE001 - one bad file must not abort the batch
            log.error("local ingestion failed for %s: %s", episode.audio.name, error)
            report["failed"].append({
                "file": episode.audio.name,
                "error": f"{type(error).__name__}: {error}",
            })
    report["ok_count"] = len(report["ok"])
    report["failed_count"] = len(report["failed"])
    return report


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
