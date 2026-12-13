import json, tempfile, pathlib, pytest
from pathlib import Path
from chunking import Segment, chunk_segments
from ingest_bible import load_and_validate, ValidationError
import ingest_sermons as isr

def test_chunk_bounds():
    segs = [Segment(i*5, i*5+5, " ".join(["كلمة"]*40)) for i in range(40)]
    ch = chunk_segments(segs)
    assert all(len(c.text.split()) <= 450 for c in ch)
    assert all(len(c.text.split()) >= 150 for c in ch)
    assert ch[0].start_sec == 0 and ch[-1].end_sec == 200

def _w(recs):
    p = pathlib.Path(tempfile.mkdtemp()) / "b.json"; p.write_text(json.dumps(recs), encoding="utf-8"); return p

def test_bible_ok_and_dupe():
    ok = [{"book_code":"MAT","chapter":11,"verse":28,"text_diacritized":"تَعَالَوْا إِلَيَّ"}]
    v = load_and_validate(_w(ok))
    assert v[0].id == "MAT-11-28" and v[0].text_normalized == "تعالوا الي"
    with pytest.raises(ValidationError):
        load_and_validate(_w(ok + ok))
    with pytest.raises(ValidationError):
        load_and_validate(_w([{"book_code":"XXX","chapter":1,"verse":1,"text_diacritized":"ا"}]))


def _audio(directory: Path, name: str, info: dict | None = None) -> Path:
    path = directory / name
    path.write_bytes(b"fake audio bytes")
    if info is not None:
        (directory / f"{path.stem}.info.json").write_text(
            json.dumps(info, ensure_ascii=False), encoding="utf-8")
    return path


def test_local_episode_discovery_pairs_by_filename_and_id(tmp_path):
    audio_dir = tmp_path / "audio_in"
    audio_dir.mkdir()
    _audio(audio_dir, "abc123.webm", {
        "id": "abc123", "title": "عظة عن الشغل",
        "webpage_url": "https://www.youtube.com/watch?v=abc123", "duration": 125.4,
    })
    # Default yt-dlp title naming; info file is a different stem but the id is in the title.
    (audio_dir / "Sermon [xyz789].mp3").write_bytes(b"fake audio bytes")
    (audio_dir / "xyz789.info.json").write_text(json.dumps({
        "id": "xyz789", "title": "عظة تانية",
        "webpage_url": "https://youtu.be/xyz789", "duration": "60",
    }, ensure_ascii=False), encoding="utf-8")
    _audio(audio_dir, "orphan.m4a")
    (audio_dir / "notes.txt").write_text("not audio", encoding="utf-8")

    episodes = isr.find_local_episodes(audio_dir)
    by_name = {episode.audio.name: episode for episode in episodes}
    assert set(by_name) == {"abc123.webm", "Sermon [xyz789].mp3", "orphan.m4a"}
    assert by_name["abc123.webm"].info["id"] == "abc123"
    assert by_name["Sermon [xyz789].mp3"].info["id"] == "xyz789"
    assert by_name["orphan.m4a"].info is None


def test_episode_meta_and_content_types(tmp_path):
    episode = isr.LocalEpisode(
        audio=Path("abc123.opus"),
        info={
            "id": "abc123", "title": "عظة", "duration": "125.4",
            "webpage_url": "https://www.youtube.com/watch?v=abc123",
        },
    )
    meta = isr.episode_meta(episode)
    assert meta == {
        "youtube_id": "abc123",
        "title": "عظة",
        "source_url": "https://www.youtube.com/watch?v=abc123",
        "duration_sec": 125,
    }
    assert isr.content_type_for(Path("x.webm")) == "audio/webm"
    assert isr.content_type_for(Path("x.opus")) == "audio/ogg"
    assert isr.content_type_for(Path("x.mp3")) == "audio/mpeg"
    assert isr.content_type_for(Path("x.m4a")) == "audio/mp4"
    assert isr.content_type_for(Path("x.wav")) == "application/octet-stream"
    with pytest.raises(ValueError):
        isr.episode_meta(isr.LocalEpisode(audio=Path("x.opus"), info=None))
    with pytest.raises(ValueError):
        isr.episode_meta(isr.LocalEpisode(audio=Path("x.opus"), info={"title": "no id"}))


def test_transcode_to_opus_uses_48k_mono_opus(monkeypatch, tmp_path):
    source = tmp_path / "input.webm"
    source.write_bytes(b"source bytes")
    destination = tmp_path / "work" / "audio" / "abc123.opus"
    calls: dict = {}

    class Result:
        returncode = 0
        stderr = ""

    def fake_run(command, **kwargs):
        calls["command"] = command
        calls["kwargs"] = kwargs
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"fake opus")
        return Result()

    monkeypatch.setattr(isr.subprocess, "run", fake_run)
    assert isr.transcode_to_opus(source, destination) == destination
    assert destination.read_bytes() == b"fake opus"
    command = calls["command"]
    assert command[0] == "ffmpeg"
    assert command[command.index("-i") + 1] == str(source)
    assert command[command.index("-ac") + 1] == "1"
    assert command[command.index("-ar") + 1] == "48000"
    assert command[command.index("-c:a") + 1] == "libopus"
    assert command[command.index("-b:a") + 1] == "48k"
    assert command[-1] == str(destination)
    assert calls["kwargs"]["capture_output"] is True


def test_transcode_to_opus_reports_ffmpeg_failure(monkeypatch, tmp_path):
    source = tmp_path / "bad.webm"
    source.write_bytes(b"not audio")

    class Result:
        returncode = 1
        stderr = "invalid data found"

    monkeypatch.setattr(isr.subprocess, "run", lambda *args, **kwargs: Result())
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        isr.transcode_to_opus(source, tmp_path / "bad.opus")


def test_ingest_local_orchestrates_metadata_upload_and_save(monkeypatch, tmp_path):
    audio_dir = tmp_path / "audio_in"
    audio_dir.mkdir()
    _audio(audio_dir, "abc123.webm", {
        "id": "abc123", "title": "عظة محلية",
        "webpage_url": "https://www.youtube.com/watch?v=abc123", "duration": 125,
    })
    _audio(audio_dir, "orphan.m4a")  # missing info -> one failed entry
    monkeypatch.setenv("DATABASE_URL", "postgresql://fake:fake@localhost:5432/fake")

    calls: list[tuple] = []
    fake_model = object()

    def fake_transcode(source, destination):
        calls.append(("transcode", source.name, destination.name))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"opus")
        return destination

    def fake_transcribe(audio, cache, model):
        calls.append(("transcribe", audio.name, cache.name, model))
        cache.parent.mkdir(parents=True, exist_ok=True)
        return [Segment(0.0, 5.0, "كلمة"), Segment(5.0, 10.0, "كلمة تانية")]

    def fake_upload(path, key):
        calls.append(("upload", path.name, key))
        return f"https://pub.example/{key}"

    def fake_save(meta, audio_url, chunks, speaker_slug, dsn):
        calls.append(("save", meta, audio_url, len(chunks), speaker_slug, dsn))
        return 77

    monkeypatch.setattr(isr, "transcode_to_opus", fake_transcode)
    monkeypatch.setattr(isr, "transcribe", fake_transcribe)
    monkeypatch.setattr(isr, "upload_r2", fake_upload)
    monkeypatch.setattr(isr, "save_sermon", fake_save)

    report = isr.ingest_local(
        audio_dir, "fr_boulos_george", tmp_path / "work", whisper_model=fake_model)
    assert report["ok_count"] == 1
    assert report["failed_count"] == 1
    assert report["ok"][0]["file"] == "abc123.webm"
    assert report["ok"][0]["opus_file"] == "abc123.opus"
    assert report["ok"][0]["youtube_id"] == "abc123"
    assert report["ok"][0]["sermon_id"] == 77
    assert report["ok"][0]["chunks"] == 1

    transcode_call = next(call for call in calls if call[0] == "transcode")
    assert transcode_call == ("transcode", "abc123.webm", "abc123.opus")
    transcribe_call = next(call for call in calls if call[0] == "transcribe")
    assert transcribe_call[1] == "abc123.opus"
    assert transcribe_call[2] == "abc123.json"
    assert transcribe_call[3] is fake_model
    upload_call = next(call for call in calls if call[0] == "upload")
    assert upload_call == (
        "upload", "abc123.opus", "sermons/fr_boulos_george/abc123.opus")
    save_call = next(call for call in calls if call[0] == "save")
    assert save_call[1]["title"] == "عظة محلية"
    assert save_call[2] == "https://pub.example/sermons/fr_boulos_george/abc123.opus"
    assert save_call[3] == 1
    assert save_call[4] == "fr_boulos_george"


def test_ingest_local_requires_database_and_audio(monkeypatch, tmp_path):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError):
        isr.ingest_local(tmp_path, "fr_boulos_george", tmp_path / "work", whisper_model=None)
    monkeypatch.setenv("DATABASE_URL", "postgresql://fake:fake@localhost:5432/fake")
    with pytest.raises(FileNotFoundError):
        isr.ingest_local(tmp_path, "fr_boulos_george", tmp_path / "work", whisper_model=None)
