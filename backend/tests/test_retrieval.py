"""Retrieval tests: RRF fusion, commentary join, sermon filter fallback, degradation."""
from __future__ import annotations

import asyncio

import httpx
import pytest

from app.services.embedder import Embedder, vector_literal
from app.services.repository import Repository
from app.services.reranker import NoopReranker
from app.services.retriever import RetrievalError, RetrievalService, fts_fallback_query, rrf_fuse
from tests.fakes import make_settings


def _verse_row(verse_id: str, *, book: str = "متى", chapter: int = 11,
               verse_num: int = 28, text: str = "نص الآية", score: float = 0.9) -> dict:
    return {
        "id": verse_id,
        "book_code": verse_id.split("-")[0],
        "chapter": chapter,
        "verse_num": verse_num,
        "text_diacritized": text,
        "book_name_ar": book,
        "score": score,
    }


def _sermon_row(chunk_id: int = 7) -> dict:
    return {
        "chunk_id": chunk_id,
        "sermon_id": 4,
        "start_sec": 754.0,
        "end_sec": 844.0,
        "transcript": "الكلام عن ربنا القريب من المتعبين.",
        "emotion_tags": ["burnout"],
        "topic_tags": ["hope"],
        "title": "العظة على الجبل",
        "audio_url": "https://pub-example.r2.dev/sermons/rafiq/abc.opus",
        "speaker": "أبونا بولس جورج",
        "score": 0.8,
    }


class FakeEmbedder:
    _DEFAULT = object()

    def __init__(self, vector=_DEFAULT):
        self.vector = tuple([0.1] * 1024) if vector is FakeEmbedder._DEFAULT else vector
        self.calls = 0
        self.texts: list[str] = []

    async def encode(self, text: str) -> tuple[float, ...] | None:
        self.calls += 1
        self.texts.append(text)
        return self.vector


class FakeRepo:
    def __init__(self, *, vector_rows=(), fts_rows=(), sermon_vector_rows=(),
                 sermon_fts_rows=(), commentary_rows=(), vector_error=False):
        self.vector_rows = list(vector_rows)
        self.fts_rows = list(fts_rows)
        self.sermon_vector_rows = list(sermon_vector_rows)
        self.sermon_fts_rows = list(sermon_fts_rows)
        self.commentary_rows = list(commentary_rows)
        self.vector_error = vector_error
        self.calls: list[tuple] = []

    def search_verses_vector(self, vector: str, limit: int) -> list[dict]:
        self.calls.append(("verses_vector", limit))
        if self.vector_error:
            raise TimeoutError("simulated vector statement timeout")
        return list(self.vector_rows)

    def search_verses_fts(self, query: str, limit: int) -> list[dict]:
        self.calls.append(("verses_fts", query, limit))
        return list(self.fts_rows)

    def search_sermons_vector(self, vector: str, limit: int, emotions=()) -> list[dict]:
        self.calls.append(("sermons_vector", limit, list(emotions)))
        return list(self.sermon_vector_rows)

    def search_sermons_fts(self, query: str, limit: int, emotions=()) -> list[dict]:
        self.calls.append(("sermons_fts", query, limit, list(emotions)))
        return list(self.sermon_fts_rows)

    def fetch_commentaries(self, verse_ids) -> list[dict]:
        self.calls.append(("commentaries", list(verse_ids)))
        return list(self.commentary_rows)


def test_rrf_fusion_order_is_stable_and_deduplicated():
    hits = rrf_fuse([["a", "b"], ["b", "c"]], k=60)
    assert [hit.key for hit in hits] == ["b", "a", "c"]
    assert len(hits) == 3
    assert rrf_fuse([[], []]) == []


def test_vector_literal_format():
    assert vector_literal((0.5, -1.0)) == "[0.5,-1]"


def test_fts_fallback_query_keeps_content_words_and_drops_fillers():
    query = "انا مدايق من الشغل ومش عارف اعمل ايه"
    assert fts_fallback_query(query) == "مدايق OR الشغل OR عارف OR اعمل"
    assert fts_fallback_query("التعب") == "التعب"
    # No content words: keep the original query rather than emitting an empty tsquery.
    assert fts_fallback_query("من في على") == "من في على"


def test_retrieve_fuses_vector_and_fts_and_joins_commentaries():
    settings = make_settings(top_verses=3, max_commentaries_per_verse=2)
    repo = FakeRepo(
        vector_rows=[_verse_row("MAT-11-28", text="نص متى"),
                     _verse_row("PSA-23-1", book="المزامير", chapter=23, verse_num=1, text="نص مزمور")],
        fts_rows=[_verse_row("PSA-23-1", book="المزامير", chapter=23, verse_num=1, text="نص مزمور"),
                  _verse_row("JHN-3-16")],
        sermon_vector_rows=[_sermon_row(7)],
        sermon_fts_rows=[_sermon_row(7)],
        commentary_rows=[{
            "verse_id": "PSA-23-1",
            "father": "أبونا تادرس يعقوب ملطي",
            "source_book": "تفسير المزامير",
            "content": "الراعي الصالح يعتني بالخروف الجريح.",
        }],
    )
    service = RetrievalService(repo, FakeEmbedder(), NoopReranker(), settings)
    result = asyncio.run(service.retrieve(query_text="مش عارف أعمل إيه", emotions=["burnout"]))

    assert [verse.id for verse in result.verses] == ["PSA-23-1", "MAT-11-28", "JHN-3-16"]
    assert result.verses[0].commentaries[0].father == "أبونا تادرس يعقوب ملطي"
    assert result.verses[1].commentaries == []
    assert result.sermons and result.sermons[0].chunk_id == 7
    assert result.sermons[0].start_sec == 754.0
    assert result.degraded is False
    assert ("sermons_vector", 20, ["burnout"]) in repo.calls
    assert ("commentaries", ["PSA-23-1", "MAT-11-28", "JHN-3-16"]) in repo.calls


def test_embedding_failure_degrades_to_fts_only():
    settings = make_settings(top_verses=2)
    repo = FakeRepo(fts_rows=[_verse_row("MAT-11-28")])
    service = RetrievalService(repo, FakeEmbedder(vector=None), NoopReranker(), settings)
    result = asyncio.run(service.retrieve(query_text="أنا قلقان"))
    assert "embedding_unavailable" in result.reasons
    assert result.degraded is True
    assert not any(call[0] == "verses_vector" for call in repo.calls)
    assert [verse.id for verse in result.verses] == ["MAT-11-28"]


def test_query_expansion_uses_classical_themes_for_embedding():
    settings = make_settings(top_verses=2)
    repo = FakeRepo(vector_rows=[_verse_row("MAT-11-28")], fts_rows=[_verse_row("MAT-11-28")])
    embedder = FakeEmbedder()
    service = RetrievalService(repo, embedder, NoopReranker(), settings)
    asyncio.run(service.retrieve(query_text="غلطت كتير ومش هيسامحني",
                                 emotions=["guilt"], needs=["comfort"]))
    assert embedder.texts == [
        "رحمة الله وغفرانه للتائب محبة الله وقبول الخاطئ، تعزية الله وحنانه للقلب المجروح",
    ]


def test_remote_embedding_timeout_degrades_to_fts_only():
    settings = make_settings(top_verses=2, jina_api_key="jina_test_key", embed_timeout_sec=1.0)
    repo = FakeRepo(fts_rows=[_verse_row("MAT-11-28")])

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated HF timeout", request=request)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            embedder = Embedder(settings, client=client)
            service = RetrievalService(repo, embedder, NoopReranker(), settings)
            return await service.retrieve(query_text=query), embedder

    query = "انا مدايق من الشغل ومش عارف اعمل ايه"
    result, embedder = asyncio.run(scenario())
    assert "embedding_unavailable" in result.reasons
    assert result.degraded is True
    assert not any(call[0] == "verses_vector" for call in repo.calls)
    assert ("verses_fts", "مدايق OR الشغل OR عارف OR اعمل", 20) in repo.calls
    assert ("sermons_fts", "مدايق OR الشغل OR عارف OR اعمل", 20, []) in repo.calls
    assert [verse.id for verse in result.verses] == ["MAT-11-28"]
    assert embedder.status()["state"] == "error"


def test_missing_jina_key_degrades_to_fts_even_when_gemini_chat_key_exists():
    settings = make_settings(top_verses=2, llm_api_key="gemini_chat_only", jina_api_key=None)
    repo = FakeRepo(fts_rows=[_verse_row("MAT-11-28")])
    embedder = Embedder(settings)
    service = RetrievalService(repo, embedder, NoopReranker(), settings)
    result = asyncio.run(service.retrieve(query_text="انا مدايق من الشغل ومش عارف اعمل ايه"))
    assert "embedding_unavailable" in result.reasons
    assert result.degraded is True
    assert not any(call[0] == "verses_vector" for call in repo.calls)
    assert ("verses_fts", "مدايق OR الشغل OR عارف OR اعمل", 20) in repo.calls
    assert [verse.id for verse in result.verses] == ["MAT-11-28"]
    assert embedder.status()["provider"] == "jina"
    assert embedder.status()["state"] == "error"
    assert embedder.status()["error"] == "JINA_API_KEY is not configured"


def test_vector_db_timeout_or_missing_hnsw_degrades_to_fts_only():
    settings = make_settings(top_verses=2)
    repo = FakeRepo(vector_error=True, fts_rows=[_verse_row("MAT-11-28")],
                    sermon_vector_rows=[_sermon_row(7)], sermon_fts_rows=[_sermon_row(8)])
    embedder = FakeEmbedder()
    service = RetrievalService(repo, embedder, NoopReranker(), settings)
    result = asyncio.run(service.retrieve(
        query_text="انا مدايق من الشغل ومش عارف اعمل ايه", emotions=["burnout"]))
    assert embedder.calls == 1
    assert "vector_search_failed" in result.reasons
    assert "embedding_unavailable" not in result.reasons
    assert result.degraded is True
    assert ("verses_vector", 20) in repo.calls
    assert not any(call[0] == "sermons_vector" for call in repo.calls)
    assert ("verses_fts", "مدايق OR الشغل OR عارف OR اعمل", 20) in repo.calls
    assert [verse.id for verse in result.verses] == ["MAT-11-28"]
    assert [sermon.chunk_id for sermon in result.sermons] == [8]


def test_embedder_exception_degrades_to_fts_only():
    class ExplodingEmbedder:
        async def encode(self, text: str):
            raise RuntimeError("unexpected transport failure")

    settings = make_settings(top_verses=2)
    repo = FakeRepo(fts_rows=[_verse_row("MAT-11-28")])
    service = RetrievalService(repo, ExplodingEmbedder(), NoopReranker(), settings)
    result = asyncio.run(service.retrieve(query_text="أنا قلقان"))
    assert "embedding_unavailable" in result.reasons
    assert result.degraded is True
    assert not any(call[0] == "verses_vector" for call in repo.calls)
    assert [verse.id for verse in result.verses] == ["MAT-11-28"]


def test_sermon_emotion_filter_falls_back_when_empty():
    settings = make_settings(top_sermons=2)
    row = _sermon_row(11)

    class EmotionAwareRepo(FakeRepo):
        def search_sermons_vector(self, vector, limit, emotions=()):
            self.calls.append(("sermons_vector", limit, list(emotions)))
            return [] if emotions else [row]

        def search_sermons_fts(self, query, limit, emotions=()):
            self.calls.append(("sermons_fts", query, limit, list(emotions)))
            return [] if emotions else [row]

    repo = EmotionAwareRepo()
    service = RetrievalService(repo, FakeEmbedder(), NoopReranker(), settings)
    result = asyncio.run(service.retrieve(query_text="قلقان", emotions=["anxiety"]))
    assert "emotion_filter_fallback" in result.reasons
    assert [sermon.chunk_id for sermon in result.sermons] == [11]


def test_missing_database_configuration_raises():
    settings = make_settings(database_url="")
    service = RetrievalService(FakeRepo(), FakeEmbedder(), NoopReranker(), settings)
    with pytest.raises(RetrievalError):
        asyncio.run(service.retrieve(query_text="أنا مدايق"))


def test_repository_without_dsn_raises_unavailable():
    settings = make_settings(database_url="")
    with pytest.raises(Exception):
        Repository(settings).search_verses_fts("قلق", 5)


def test_sermon_list_sql_uses_valid_and_clauses(monkeypatch):
    repo = Repository(make_settings())
    captured: dict = {}

    def fake_fetch(sql: str, params):
        captured["sql"] = sql
        captured["params"] = list(params)
        return []

    monkeypatch.setattr(repo, "_fetch", fake_fetch)
    repo.list_sermons(10, emotion="burnout", topic="hope")

    assert captured["sql"].count("and exists") == 2
    assert "audio_url <> ''" not in captured["sql"]
    assert "coalesce(s.source_url" in captured["sql"] and "coalesce(s.youtube_id" in captured["sql"]
    assert captured["params"] == ["burnout", "hope", 10]


def test_sermon_fts_sql_parameter_order_matches_placeholders(monkeypatch):
    repo = Repository(make_settings())
    captured: list[tuple[str, list]] = []

    def fake_fetch(sql: str, params):
        captured.append((sql, list(params)))
        return []

    monkeypatch.setattr(repo, "_fetch", fake_fetch)
    repo.search_sermons_fts("قلقان", 5)
    repo.search_sermons_fts("قلقان", 5, ["anxiety", "grief"])

    sql_plain, params_plain = captured[0]
    assert sql_plain.count("%s") == len(params_plain) == 3
    assert params_plain == ["قلقان", "قلقان", 5]
    sql_filtered, params_filtered = captured[1]
    assert sql_filtered.count("%s") == len(params_filtered) == 4
    assert params_filtered == ["قلقان", "قلقان", ["anxiety", "grief"], 5]
