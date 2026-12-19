"""Unit tests for zero-download YouTube playlist ingestion."""
from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import pytest

import ingest_playlist as P
from chunking import Chunk, Segment


class _FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self._rows = []
        self._row = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.conn.log.append((sql, params))
        low = sql.lower()
        if low.startswith("select id, name_ar from speakers"):
            self._row = self.conn.speakers.get(params[0])
        elif low.startswith("insert into speakers"):
            self.conn.next_id += 1
            self._row = (self.conn.next_id,)
            self.conn.speakers[params[1]] = (self.conn.next_id, params[0])
        elif low.startswith("select youtube_id from sermons"):
            self._row = None
        elif low.startswith("insert into sermons"):
            self._row = (self.conn.next_sermon_id,)
        else:
            self._row = None
        return self

    def fetchone(self):
        return self._row

    def fetchall(self):
        return self._rows

    def executemany(self, sql, rows):
        self.conn.log.append((sql, list(rows)))


class _FakeConn:
    def __init__(self):
        self.speakers = {}
        self.next_id = 0
        self.next_sermon_id = 42
        self.log = []
        self.commits = 0

    def cursor(self):
        return _FakeCursor(self)

    def commit(self):
        self.commits += 1


def test_chunk_transcript_uses_time_windows_and_exact_bounds():
    segments = [Segment(i * 5.0, i * 5.0 + 5.0, f"كلمة{i}") for i in range(30)]
    chunks = P.chunk_transcript(segments)
    assert [round(c.start_sec) for c in chunks] == [0, 120]
    assert [round(c.end_sec) for c in chunks] == [120, 150]
    assert chunks[0].end_sec - chunks[0].start_sec == 120.0
    assert chunks[0].text.startswith("كلمة0 ")
    assert "كلمة24" in chunks[1].text
    assert all(c.end_sec > c.start_sec for c in chunks)


def test_chunk_transcript_flushes_at_sentence_boundary_after_min_span():
    segments = [Segment(i * 5.0, i * 5.0 + 5.0, f"جملة{i}.") for i in range(25)]
    chunks = P.chunk_transcript(segments)
    assert chunks[0].start_sec == 0.0 and chunks[0].end_sec == 90.0
    assert chunks[1].start_sec == 90.0
    assert all(c.end_sec - c.start_sec <= P.MAX_CHUNK_SEC for c in chunks)


def test_parse_vtt_dedupes_rolling_captions_and_strips_markup():
    vtt = """WEBVTT

00:00:00.000 --> 00:00:05.000
<v Speaker>مرحبا</v>

00:00:05.000 --> 00:00:10.000
مرحبا بكم

00:00:10.000 --> 00:00:15.000
مرحبا بكم
في العظة

00:00:15.000 --> 00:00:20.000
[موسيقى]
"""
    cues = P.parse_vtt(vtt)
    assert [c.text for c in cues] == ["مرحبا", "بكم", "في العظة"]
    assert cues[0].start == 0.0 and cues[-1].end == 15.0


def test_fetch_captions_uses_yt_dlp_flags_then_transcript_api_fallback(tmp_path):
    video_id = "vid12345678"
    captured = []

    def runner(command, **kwargs):
        captured.extend(command)
        target = tmp_path / video_id
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{video_id}.ar.vtt").write_text(
            "WEBVTT\n\n00:00:00.000 --> 00:00:05.000\nسلام المسيح\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    segments = P.fetch_arabic_captions(video_id, "https://www.youtube.com/watch?v=" + video_id,
                                       tmp_path, runner=runner, yt_dlp_command="yt-dlp")
    assert [s.text for s in segments] == ["سلام المسيح"]
    for flag in ["--skip-download", "--write-auto-sub", "--write-sub", "--sub-langs"]:
        assert flag in captured
    assert captured[captured.index("--sub-langs") + 1].startswith("ar")
    assert captured[0] == "yt-dlp"

    # No subtitle file produced -> youtube-transcript-api fallback
    fallback = P.fetch_arabic_captions("missing99", "https://youtu.be/missing99", tmp_path,
                                       runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""),
                                       yt_dlp_command="yt-dlp",
                                       transcript_api=lambda vid: [Segment(0.0, 4.0, "رجاء")])
    assert fallback[0].text == "رجاء"
    with pytest.raises(P.TranscriptUnavailable):
        P.fetch_arabic_captions("missing99b", "https://youtu.be/missing99b", tmp_path,
                                runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""),
                                yt_dlp_command="yt-dlp", transcript_api=lambda vid: [])


def test_should_skip_and_existing_video_ids():
    assert P.should_skip("abc123XYZ", {"abc123XYZ", "other"}) is True
    assert P.should_skip("new-video", {"abc123XYZ"}) is False
    conn = _FakeConn()
    assert P.existing_video_ids(conn, []) == set()
    assert P.existing_video_ids(conn, ["abc"]) == set()
    assert any("from sermons" in sql and "youtube_id" in sql and "source_url" in sql for sql, _ in conn.log)


def test_upsert_speaker_inserts_new_and_reuses_existing():
    conn = _FakeConn()
    sid = P.upsert_speaker(conn, "fr_ermia_youssef", "أبونا أرميا يوسف")
    assert sid == 1 and conn.speakers["fr_ermia_youssef"][1] == "أبونا أرميا يوسف"
    assert conn.commits == 1
    assert P.upsert_speaker(conn, "fr_ermia_youssef") == 1  # existing slug, name optional
    assert len(conn.speakers) == 1
    assert P.upsert_speaker(conn, "fr_ermia_youssef", "أبونا أرميا يوسف") == 1
    with pytest.raises(ValueError, match="speaker-name"):
        P.upsert_speaker(conn, "new_slug")


def test_list_videos_flattens_entries_and_applies_limit():
    info = {"entries": [
        {"id": "a", "title": "وعظة أولى", "duration": 1200},
        {"id": "b", "title": "وعظة ثانية", "duration": 900},
        {"id": "c", "title": "ثالثة"},
    ]}
    videos = P.list_videos("https://www.youtube.com/playlist?list=x", limit=2, extractor=lambda url, limit: info)
    assert [v.video_id for v in videos] == ["a", "b"]
    assert videos[0].title == "وعظة أولى" and videos[0].duration_sec == 1200
    single = P.list_videos("https://youtu.be/a", extractor=lambda url, limit: {"id": "a", "title": "single"})
    assert single[0].video_id == "a" and single[0].duration_sec == 0


def test_save_playlist_sermon_sets_null_audio_source_url_and_chunk_fields():
    conn = _FakeConn()
    chunk = Chunk(12.0, 100.0, "نص العظة")
    tag = {"emotion_tags": ["hope"], "topic_tags": ["trust_in_god"], "linked_verse_ids": ["PSA-23-1"]}
    vector = [0.0] * 1024
    vector[0] = 1.0
    meta = P.VideoMeta(video_id="abc123XYZ", title="عظة يوتيوب", duration_sec=0)
    sid = P.save_playlist_sermon(conn, speaker_id=1, meta=meta, chunks=[chunk],
                                 tags=[tag], vectors=[vector])
    assert sid == 42 and conn.commits == 1
    insert_sql, params = conn.log[0]
    assert "audio_url" in insert_sql and "NULL" in insert_sql
    assert params[3] == "https://www.youtube.com/watch?v=abc123XYZ"
    assert params[4] == "abc123XYZ" and params[2] == 100  # duration falls back to last chunk end
    chunk_sql, rows = conn.log[-1]
    assert "embedding" in chunk_sql and "halfvec" in chunk_sql
    row = rows[0]
    assert row[3] == "نص العظة" and row[5] == ["hope"] and row[7] == ["PSA-23-1"]
    assert row[8].startswith("[1,")


def test_ensure_schema_makes_audio_nullable_and_adds_commentary_source_url():
    conn = _FakeConn()
    P.ensure_schema(conn)
    sqls = " ".join(sql.lower() for sql, _ in conn.log)
    assert "alter table sermons alter column audio_url drop not null" in sqls
    assert "add column if not exists source_url" in sqls


def test_list_videos_requests_arabic_metadata_locale(monkeypatch):
    captured = {}

    class FakeYDL:
        def __init__(self, opts):
            captured.update(opts)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=False):
            return {"entries": [{"id": "v1", "title": "تأمل بالموسيقى", "duration": 60}]}

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))
    videos = P.list_videos("https://www.youtube.com/playlist?list=PLx", limit=1)
    assert videos[0].title == "تأمل بالموسيقى"
    assert captured["skip_download"] is True
    assert captured["extractor_args"]["youtube"]["lang"] == ["ar"]
    assert captured["http_headers"]["Accept-Language"].startswith("ar")


def test_caption_fetch_passes_arabic_extractor_args_and_accept_language(tmp_path):
    captured = []

    def runner(command, **kwargs):
        captured.extend(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    segments = P.fetch_arabic_captions(
        "vid12345678", "https://www.youtube.com/watch?v=vid12345678", tmp_path,
        runner=runner, yt_dlp_command="yt-dlp",
        transcript_api=lambda vid: [Segment(0.0, 1.0, "نص")],
    )
    assert segments[0].text == "نص"
    assert captured[captured.index("--extractor-args") + 1] == "youtube:lang=ar"
    assert captured[captured.index("--add-header") + 1].startswith("Accept-Language: ar")
