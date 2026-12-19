"""Placeholder resolver tests: streaming splits, unknown ids, malformed tokens."""
from __future__ import annotations

from app.services.placeholders import (
    PlaceholderResolver,
    PlaceholderStream,
    format_sermon_inline,
    format_verse_inline,
    resolve_text,
)
from tests.fakes import VERSE_TEXT, make_sermon, make_verse


def _resolver() -> PlaceholderResolver:
    return PlaceholderResolver.from_cards([make_verse()], [make_sermon()])


def test_format_verse_inline_uses_exact_db_text():
    inline = format_verse_inline(make_verse())
    assert VERSE_TEXT in inline
    assert "متى 11:28" in inline


def test_format_sermon_inline_has_timestamp_speaker_title():
    inline = format_sermon_inline(make_sermon(start_sec=754.0))
    assert "12:34" in inline
    assert "أبونا بولس جورج" in inline
    assert "العظة على الجبل" in inline
    assert inline.startswith("عظة ")
    assert "من عظة" not in inline


def test_streaming_resolves_placeholder_split_at_every_position():
    token = "قبل [[VERSE:MAT-11-28]] بعد"
    expected = f"قبل {format_verse_inline(make_verse())} بعد"
    for split in range(1, len(token)):
        stream = PlaceholderStream(_resolver())
        output = stream.feed(token[:split]) + stream.feed(token[split:]) + stream.flush()
        assert output == expected, f"split={split} output={output!r}"


def test_unknown_placeholder_is_dropped():
    stream = PlaceholderStream(PlaceholderResolver.from_cards([make_verse()], []))
    output = stream.feed("قبل [[VERSE:MRK-99-99]] بعد") + stream.flush()
    assert "MRK" not in output
    assert stream.dropped == ["VERSE:MRK-99-99"]


def test_unclosed_placeholder_never_reaches_the_user():
    stream = PlaceholderStream(PlaceholderResolver.from_cards([make_verse()], []))
    output = stream.feed("نص [[VERSE:MAT-11-28") + stream.flush()
    assert "[[" not in output
    assert output.startswith("نص")
    assert stream.dropped


def test_single_bracket_is_held_between_deltas():
    stream = PlaceholderStream(PlaceholderResolver.from_cards([], []))
    first = stream.feed("مرحبا [")
    second = stream.feed("ك]")
    assert first + second + stream.flush() == "مرحبا [ك]"


def test_resolve_text_mixed_known_and_unknown():
    output, dropped = resolve_text(
        "آية [[VERSE:MAT-11-28]] وعظة [[SERMON:7]] ومجهول [[VERSE:XXX-1-1]]",
        _resolver(),
    )
    assert VERSE_TEXT in output
    assert "12:34" in output
    assert "XXX" not in output
    assert dropped == ["VERSE:XXX-1-1"]


def test_placeholder_stream_records_cited_ids():
    stream = PlaceholderStream(_resolver())
    stream.feed("اقرأ [[VERSE:MAT-11-28]] واسمع [[SERMON:7]]")
    stream.flush()
    assert stream.cited_verse_ids == {"MAT-11-28"}
    assert stream.cited_sermon_ids == {"7"}
