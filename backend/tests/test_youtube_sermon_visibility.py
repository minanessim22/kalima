"""Visibility tests: YouTube-only sermons (audio_url NULL) must not be filtered out."""
from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.repository import Repository
from app.services.reranker import NoopReranker
from app.services.retriever import RetrievalService
from tests.fakes import StubRepository, make_services, make_settings
from tests.test_retrieval import FakeEmbedder, FakeRepo


def _youtube_only_row(*, chunk_id: int = 31, start_sec: float = 754.0) -> dict:
    return {
        "chunk_id": chunk_id, "sermon_id": 9, "start_sec": start_sec, "end_sec": start_sec + 90.0,
        "transcript": "تعالوا إلي يا جميع المتعبين وأنا أريحكم.",
        "emotion_tags": ["anxiety"], "topic_tags": ["trust_in_god"],
        "title": "عظة يوتيوب", "speaker": "أبونا أرميا يوسف",
        "audio_url": None, "source_url": "https://www.youtube.com/watch?v=abc123XYZ",
        "youtube_id": "abc123XYZ",
    }


def test_repository_sermon_sql_queries_no_longer_filter_on_audio_url_only():
    from app.services.repository import _FTS_SERMON_SQL, _SERMON_LIST_SQL, _VECTOR_SERMON_SQL
    for sql in (_VECTOR_SERMON_SQL, _FTS_SERMON_SQL, _SERMON_LIST_SQL):
        assert "audio_url <> ''" not in sql
        assert "coalesce(s.audio_url" in sql
        assert "coalesce(s.source_url" in sql
        assert "coalesce(s.youtube_id" in sql


def test_repository_methods_build_playable_sql_for_list_vector_and_fts(monkeypatch):
    repo = Repository(make_settings())
    seen: list[str] = []

    def fake_fetch(sql, params):
        seen.append(sql)
        return []

    monkeypatch.setattr(repo, "_fetch", fake_fetch)
    repo.list_sermons(50)
    repo.search_sermons_vector("[0.1]", 5, ["anxiety"])
    repo.search_sermons_fts("قلق", 5, ["anxiety"])
    assert len(seen) == 3
    for sql in seen:
        assert "audio_url <> ''" not in sql
        assert "coalesce(s.source_url" in sql and "coalesce(s.youtube_id" in sql
        assert "left join speakers" in sql


def test_sermons_endpoint_returns_youtube_only_sermon_alongside_r2_sermon():
    repo = StubRepository(sermon_rows=[
        {"id": 2, "title": "عظة R2", "speaker": "أبونا بولس جورج",
         "audio_url": "https://pub.r2.dev/sermons/a.opus", "duration_sec": 2797,
         "source_url": "https://www.youtube.com/watch?v=2l6PFKO7Koc", "youtube_id": "2l6PFKO7Koc"},
        {"id": 9, "title": "عظة يوتيوب", "speaker": "أبونا أرميا يوسف",
         "audio_url": None, "duration_sec": 987, "source_url": "https://www.youtube.com/watch?v=abc123XYZ",
         "youtube_id": "abc123XYZ"},
    ])
    services = make_services(repository=repo)
    with TestClient(create_app(services.settings, services)) as client:
        response = client.get("/api/v1/sermons", params={"limit": 50})
    assert response.status_code == 200
    body = response.json()
    assert {row["id"] for row in body} == {2, 9}
    youtube_only = next(row for row in body if row["id"] == 9)
    assert youtube_only["audio_url"] is None
    assert youtube_only["youtube_url"] == "https://www.youtube.com/watch?v=abc123XYZ"
    assert youtube_only["speaker"] == "أبونا أرميا يوسف"


def test_chat_retrieval_returns_youtube_only_sermon_with_timestamped_url():
    row = _youtube_only_row()
    settings = make_settings(top_verses=2, top_sermons=2)
    repo = FakeRepo(sermon_vector_rows=[row], sermon_fts_rows=[row])
    service = RetrievalService(repo, FakeEmbedder(), NoopReranker(), settings)
    result = asyncio.run(service.retrieve(query_text="أنا قلقان", emotions=["anxiety"]))
    assert [sermon.chunk_id for sermon in result.sermons] == [31]
    sermon = result.sermons[0]
    assert sermon.audio_url is None
    assert sermon.youtube_url == "https://www.youtube.com/watch?v=abc123XYZ&t=754s"
    assert sermon.speaker == "أبونا أرميا يوسف"
    assert ("sermons_vector", 20, ["anxiety"]) in repo.calls
    assert any(call[0] == "sermons_fts" for call in repo.calls)


def test_chat_retrieval_fts_fallback_also_keeps_youtube_only_sermon():
    row = _youtube_only_row(chunk_id=32, start_sec=1255.7)
    settings = make_settings(top_verses=2, top_sermons=2)
    repo = FakeRepo(sermon_fts_rows=[row], fts_rows=[])
    service = RetrievalService(repo, FakeEmbedder(vector=None), NoopReranker(), settings)
    result = asyncio.run(service.retrieve(query_text="أنا قلقان", emotions=["anxiety"]))
    assert [sermon.chunk_id for sermon in result.sermons] == [32]
    assert result.sermons[0].audio_url is None
    assert result.sermons[0].youtube_url == "https://www.youtube.com/watch?v=abc123XYZ&t=1255s"
    assert not any(call[0] == "sermons_vector" for call in repo.calls)

