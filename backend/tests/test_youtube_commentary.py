"""YouTube timestamp fallback + commentary-aware rerank/prompt tests."""
from __future__ import annotations

import asyncio
import json

import httpx
from fastapi.testclient import TestClient

from app.main import create_app
from app.models import CommentaryOut
from app.services.commentary_context import commentary_excerpt
from app.services.prompting import build_prompt
from app.services.reranker import JinaReranker
from app.services.retriever import RetrievalService, sermon_from_row
from app.services.youtube import youtube_url, youtube_video_id
from tests.fakes import (
    StubRepository,
    make_commentary,
    make_retrieval,
    make_services,
    make_state,
    make_settings,
    make_verse,
)
from tests.test_retrieval import FakeEmbedder, FakeRepo, _verse_row


def test_youtube_video_id_and_timestamped_url_variants():
    assert youtube_video_id("https://www.youtube.com/watch?v=abc123XYZ") == "abc123XYZ"
    assert youtube_video_id("https://youtu.be/abc123XYZ?si=x") == "abc123XYZ"
    assert youtube_video_id("https://www.youtube.com/shorts/abc123XYZ") == "abc123XYZ"
    assert youtube_video_id("https://example.com/no-video") is None
    assert youtube_url("https://www.youtube.com/watch?v=abc123XYZ", 754.9) == (
        "https://www.youtube.com/watch?v=abc123XYZ&t=754s")
    assert youtube_url("https://youtu.be/abc123XYZ", 0) == "https://www.youtube.com/watch?v=abc123XYZ&t=0s"
    assert youtube_url(None, 10) is None


def test_sermon_from_row_allows_null_audio_and_builds_youtube_url():
    row = {
        "chunk_id": 9, "sermon_id": 2, "title": "عظة", "speaker": "أبونا",
        "audio_url": None, "source_url": "https://www.youtube.com/watch?v=abc123XYZ",
        "youtube_id": "abc123XYZ", "start_sec": 754.8, "end_sec": 844.0,
        "transcript": "نص", "emotion_tags": [], "topic_tags": [],
    }
    sermon = sermon_from_row(row, score=0.5)
    assert sermon.audio_url is None
    assert sermon.youtube_url == "https://www.youtube.com/watch?v=abc123XYZ&t=754s"
    r2 = dict(row, audio_url="https://pub.r2.dev/a.opus")
    assert sermon_from_row(r2).audio_url == "https://pub.r2.dev/a.opus"
    assert sermon_from_row(r2).youtube_url == "https://www.youtube.com/watch?v=abc123XYZ&t=754s"


def test_sermons_endpoint_returns_null_audio_and_youtube_url():
    repo = StubRepository(sermon_rows=[{
        "id": 2, "title": "عظة يوتيوب", "speaker": "أبونا أرميا", "audio_url": None,
        "duration_sec": 120, "source_url": None, "youtube_id": "abc123XYZ",
    }])
    services = make_services(repository=repo)
    with TestClient(create_app(services.settings, services)) as client:
        body = client.get("/api/v1/sermons").json()
    assert body[0]["audio_url"] is None
    assert body[0]["youtube_url"] == "https://www.youtube.com/watch?v=abc123XYZ"


def test_commentary_excerpt_is_bounded_and_prefers_first_nonempty():
    verse = make_verse(commentaries=[
        CommentaryOut(father="أ", content="   "),
        CommentaryOut(father="ب", content="كلمة " * 200),
    ])
    excerpt = commentary_excerpt(verse, limit=50)
    assert len(excerpt) <= 51 and excerpt.endswith("…")
    assert commentary_excerpt(make_verse()) == ""


def test_reranker_documents_include_commentary_excerpt():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.9}]})

    verse = make_verse("MAT-11-28", commentaries=[make_commentary()])

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            reranker = JinaReranker(make_settings(rerank_enabled=True, jina_api_key="j"), client=client)
            return await reranker.rerank("رحمة الله", [verse])

    ordered = asyncio.run(scenario())
    assert ordered[0].id == "MAT-11-28"
    doc = captured["payload"]["documents"][0]
    assert "شرح مختصر للآية" in doc
    assert "التعب هنا هو تعب الروح" in doc


def test_prompt_contains_concise_commentary_but_not_scripture_text():
    verse = make_verse("MAT-11-28", commentaries=[make_commentary()])
    bundle = build_prompt(
        decision="retrieve", message="أنا مدايق", history=[], state=make_state(),
        verses=[verse], sermons=[], temperature=0.5, max_tokens=300,
    )
    combined = bundle.system + "\n" + bundle.user
    assert "[[VERSE:MAT-11-28]]" in combined
    assert "معنى مختصر من تفسير الآباء" in combined
    assert "التعب هنا هو تعب الروح" in combined
    assert verse.text_diacritized not in combined
    assert bundle.verse_ids == ("MAT-11-28",)


class _RecordingReranker:
    enabled = True

    def __init__(self):
        self.calls = []

    def status(self):
        return {"enabled": True, "state": "ok"}

    async def rerank(self, query, candidates):
        self.calls.append((query, list(candidates)))
        return list(reversed(candidates))


def test_retrieval_attaches_commentary_before_reranking():
    settings = make_settings(top_verses=2, rerank_enabled=True, rerank_top_k=20)
    repo = FakeRepo(
        vector_rows=[_verse_row("MAT-11-28"), _verse_row("PSA-23-1", book="المزامير")],
        commentary_rows=[{
            "verse_id": "PSA-23-1", "father": "أبونا تادرس", "source_book": "تفسير",
            "content": "الراعي الصالح يعتني بالخروف الجريح.",
        }],
    )
    reranker = _RecordingReranker()
    service = RetrievalService(repo, FakeEmbedder(), reranker, settings)
    result = asyncio.run(service.retrieve(query_text="أنا خايف"))
    assert reranker.calls, "reranker was not invoked"
    passed = {verse.id: verse for verse in reranker.calls[0][1]}
    assert passed["PSA-23-1"].commentaries[0].content.startswith("الراعي الصالح")
    # reversed order from the fake reranker wins: PSA first, and it keeps its commentary
    assert [verse.id for verse in result.verses] == ["PSA-23-1", "MAT-11-28"]
    assert result.verses[0].commentaries[0].content.startswith("الراعي الصالح")

