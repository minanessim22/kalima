"""Helpers for YouTube-backed sermon rows (watch URL + per-chunk timestamp)."""
from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")


def youtube_video_id(value: str | None) -> str | None:
    """Extract a YouTube video id from a watch/youtu.be URL or a raw id."""
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    if "youtu.be/" in text:
        candidate = text.split("youtu.be/", 1)[1].split("?", 1)[0].split("/", 1)[0]
        return candidate or None
    if "youtube.com/" in text or "youtube-nocookie.com/" in text:
        parsed = urlparse(text if "://" in text else "https://" + text)
        if "watch" in parsed.path:
            return (parse_qs(parsed.query).get("v") or [None])[0]
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) >= 2 and parts[0] in {"embed", "shorts", "live", "v"}:
            return parts[1]
        return None
    if _VIDEO_ID_RE.match(text):
        return text
    return None


def youtube_url(source_url: str | None, start_sec: float | None = None) -> str | None:
    """Return a canonical watch URL; chunks get ``&t=<start_sec>s``."""
    video_id = youtube_video_id(source_url)
    if not video_id:
        return None
    base = f"https://www.youtube.com/watch?v={video_id}"
    if start_sec is None:
        return base
    try:
        seconds = max(0, int(float(start_sec)))
    except (TypeError, ValueError):
        seconds = 0
    return f"{base}&t={seconds}s"


__all__ = ["youtube_url", "youtube_video_id"]
