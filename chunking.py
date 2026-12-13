"""Pure, testable semantic chunking of timestamped Whisper segments (300-450 words)."""
from __future__ import annotations
from dataclasses import dataclass

_SENT_END = ("." , "؟", "?", "!", "…", "۔")


@dataclass(frozen=True, slots=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True, slots=True)
class Chunk:
    start_sec: float
    end_sec: float
    text: str


def _mk(segs: list[Segment]) -> Chunk:
    return Chunk(segs[0].start, segs[-1].end, " ".join(s.text.strip() for s in segs))


def chunk_segments(segments: list[Segment], min_words: int = 300, max_words: int = 450) -> list[Chunk]:
    if min_words <= 0 or max_words < min_words:
        raise ValueError("need 0 < min_words <= max_words")
    chunks: list[Chunk] = []
    cur: list[Segment] = []
    n = 0
    for s in segments:
        if not s.text.strip():
            continue
        w = len(s.text.split())
        if cur and n + w > max_words:
            chunks.append(_mk(cur)); cur, n = [], 0
        cur.append(s); n += w
        if n >= min_words and s.text.rstrip().endswith(_SENT_END):
            chunks.append(_mk(cur)); cur, n = [], 0
    if cur:
        if chunks and n < min_words // 2:   # tiny tail: merge into previous chunk
            prev = chunks.pop()
            tail = _mk(cur)
            chunks.append(Chunk(prev.start_sec, tail.end_sec, prev.text + " " + tail.text))
        else:
            chunks.append(_mk(cur))
    return chunks
