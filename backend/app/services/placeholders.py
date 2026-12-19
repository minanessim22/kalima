"""Streaming-safe substitution of model placeholders with verbatim DB text.

The LLM never receives scripture/sermon text and is instructed to reference
retrieved rows only as ``[[VERSE:MAT-11-28]]`` / ``[[SERMON:123]]``. This module
replaces those tokens with the exact stored text (verses) or a factual sermon
pointer (title/speaker/timestamp), and drops unknown or malformed tokens so a
raw placeholder can never reach the user.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from app.models import SermonOut, VerseOut

PLACEHOLDER_RE = re.compile(r"\[\[\s*(VERSE|SERMON)\s*:\s*([A-Za-z0-9_\-]+)\s*\]\]")


def format_verse_inline(verse: VerseOut) -> str:
    text = " ".join(verse.text_diacritized.split())
    return f"«{text}» ({verse.book_name_ar} {verse.chapter}:{verse.verse_num})"


def format_sermon_inline(sermon: SermonOut) -> str:
    minutes, seconds = divmod(max(0, int(sermon.start_sec)), 60)
    speaker = sermon.speaker or "عظة"
    # Noun phrase only. The model adds its own preposition (e.g. «في [[SERMON:id]]»),
    # so never prepend «من»/«لـ» here — that produced «في من عظة» in the past.
    return f"عظة «{sermon.title}» — {speaker}، عند {minutes}:{seconds:02d}"


@dataclass(frozen=True, slots=True)
class PlaceholderResolver:
    verse_text: Mapping[str, str] = field(default_factory=dict)
    sermon_text: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_cards(cls, verses: list[VerseOut], sermons: list[SermonOut]) -> "PlaceholderResolver":
        return cls(
            verse_text={verse.id.upper(): format_verse_inline(verse) for verse in verses},
            sermon_text={str(sermon.chunk_id): format_sermon_inline(sermon) for sermon in sermons},
        )

    def resolve(self, kind: str, key: str) -> str | None:
        if kind == "VERSE":
            return self.verse_text.get(key.strip().upper())
        return self.sermon_text.get(key.strip())

    @property
    def verse_ids(self) -> tuple[str, ...]:
        return tuple(self.verse_text)

    @property
    def sermon_ids(self) -> tuple[str, ...]:
        return tuple(self.sermon_text)


class PlaceholderStream:
    """Incrementally rewrites placeholders in a token stream.

    Holds back a trailing ``[``/``[[...`` fragment until the closing ``]]``
    arrives. Unclosed or over-long fragments are dropped (never shown raw).
    """

    def __init__(self, resolver: PlaceholderResolver, *, max_pending: int = 200):
        self._resolver = resolver
        self._max_pending = max_pending
        self._buffer = ""
        self.dropped: list[str] = []
        self.cited_verse_ids: set[str] = set()
        self.cited_sermon_ids: set[str] = set()
        self.emitted_chars = 0

    def feed(self, delta: str) -> str:
        if not delta:
            return ""
        self._buffer += delta
        text = self._drain(final=False)
        self.emitted_chars += len(text)
        return text

    def flush(self) -> str:
        text = self._drain(final=True)
        self.emitted_chars += len(text)
        return text

    def _drain(self, *, final: bool) -> str:
        parts: list[str] = []
        while True:
            match = PLACEHOLDER_RE.search(self._buffer)
            if match is not None:
                parts.append(self._buffer[: match.start()])
                resolved = self._resolver.resolve(match.group(1), match.group(2))
                if resolved is None:
                    self.dropped.append(f"{match.group(1)}:{match.group(2)}")
                else:
                    parts.append(resolved)
                    if match.group(1) == "VERSE":
                        self.cited_verse_ids.add(match.group(2).strip().upper())
                    else:
                        self.cited_sermon_ids.add(match.group(2).strip())
                self._buffer = self._buffer[match.end():]
                continue

            start = self._buffer.rfind("[[")
            if start == -1:
                if not final and self._buffer.endswith("["):
                    parts.append(self._buffer[:-1])
                    self._buffer = "["
                else:
                    parts.append(self._buffer)
                    self._buffer = ""
                break

            pending = self._buffer[start:]
            if final or len(pending) > self._max_pending:
                parts.append(self._buffer[:start])
                self.dropped.append(pending.strip()[:60])
                self._buffer = ""
                break

            parts.append(self._buffer[:start])
            self._buffer = pending
            break

        return "".join(parts)


def resolve_text(text: str, resolver: PlaceholderResolver) -> tuple[str, list[str]]:
    """Non-streaming helper (tests/fallbacks): returns text plus dropped tokens."""
    stream = PlaceholderStream(resolver)
    output = stream.feed(text) + stream.flush()
    return output, stream.dropped


__all__ = [
    "PLACEHOLDER_RE",
    "PlaceholderResolver",
    "PlaceholderStream",
    "format_sermon_inline",
    "format_verse_inline",
    "resolve_text",
]
