"""Deterministic fakes: the tests never touch Postgres, Hugging Face or an LLM API."""
from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable
from typing import Any

from app.config import Settings
from app.models import (
    ChatRequest,
    CommentaryOut,
    CrisisHitOut,
    CrisisInfoOut,
    DetectedStateOut,
    EmotionScoreOut,
    SermonOut,
    VerseOut,
)
from app.services.container import Services
from app.services.embedder import Embedder
from app.services.llm import DeterministicResponder
from app.services.repository import RepositoryError
from app.services.reranker import NoopReranker
from app.services.retriever import RetrievalResult
from app.services.sessions import SessionStore

VERSE_TEXT = "تَعَالَوْا إِلَيَّ يَا جَمِيعَ الْمُتْعَبِينَ وَالثَّقِيلِي الْأَحْمَالِ وَأَنَا أُرِيحُكُمْ"
FAKE_DSN = "postgresql://fake:fake@localhost:5432/fake"


def make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = dict(
        database_url=FAKE_DSN,
        llm_api_key=None,
        api_key=None,
        rate_limit_chat_per_min=0,
        warmup_on_start=False,
        rerank_enabled=False,
        hf_token=None,
        jina_api_key=None,
        hf_emotion_repo_id="",
        llm_model="gemini-3.1-flash-lite",
        log_level="WARNING",
    )
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def make_verse(
    verse_id: str = "MAT-11-28",
    *,
    text: str = VERSE_TEXT,
    book_name: str = "متى",
    chapter: int = 11,
    verse_num: int = 28,
    commentaries: list[CommentaryOut] | None = None,
) -> VerseOut:
    return VerseOut(
        id=verse_id,
        book_code=verse_id.split("-")[0],
        book_name_ar=book_name,
        chapter=chapter,
        verse_num=verse_num,
        text_diacritized=text,
        score=0.91,
        commentaries=commentaries or [],
    )


def make_commentary(father: str = "أبونا تادرس يعقوب ملطي") -> CommentaryOut:
    return CommentaryOut(father=father, source_book="تفسير إنجيل متى",
                         content="التعب هنا هو تعب الروح والجسد معًا، والدعوة موجهة لكل من يحمل ثقلًا.")


def make_sermon(chunk_id: int = 7, *, start_sec: float = 754.0,
                title: str = "العظة على الجبل") -> SermonOut:
    return SermonOut(
        chunk_id=chunk_id,
        sermon_id=4,
        title=title,
        speaker="أبونا بولس جورج",
        audio_url="https://pub-example.r2.dev/sermons/rafiq/abc.opus",
        start_sec=start_sec,
        end_sec=start_sec + 90.0,
        transcript_excerpt="الكلام هنا عن إن ربنا قريب من المتعبين ومش بيسيب اللي بيدعوه.",
        emotion_tags=["burnout", "anxiety"],
        topic_tags=["hope", "trust_in_god"],
        score=0.77,
    )


def make_state(
    *,
    emotion: str = "burnout",
    prob: float = 0.91,
    needs: tuple[tuple[str, float], ...] = (("comfort", 0.8),),
    crisis: str = "none",
    is_broad: bool = False,
    source: str = "model",
) -> DetectedStateOut:
    hits = []
    if crisis == "critical":
        hits = [CrisisHitOut(phrase="مش عايز اعيش", level="critical")]
    elif crisis == "elevated":
        hits = [CrisisHitOut(phrase="مفيش امل", level="elevated")]
    return DetectedStateOut(
        emotions=[EmotionScoreOut(label=emotion, prob=prob)] if emotion else [],
        needs=[EmotionScoreOut(label=label, prob=value) for label, value in needs],
        primary_emotion=emotion or None,
        crisis=CrisisInfoOut(level=crisis, hits=hits),  # type: ignore[arg-type]
        is_broad=is_broad,
        source=source,  # type: ignore[arg-type]
    )


def make_retrieval(
    *,
    verses: list[VerseOut] | None = None,
    sermons: list[SermonOut] | None = None,
    degraded: bool = False,
    reasons: list[str] | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        verses=[make_verse(commentaries=[make_commentary()])] if verses is None else verses,
        sermons=[make_sermon()] if sermons is None else sermons,
        query="أنا مدايق من الشغل",
        degraded=degraded,
        reasons=reasons or [],
    )


class FakeEmotionService:
    def __init__(self, state: DetectedStateOut | None = None):
        self.state = state or make_state()
        self.calls: list[str] = []

    async def classify(self, text: str) -> DetectedStateOut:
        self.calls.append(text)
        return self.state.model_copy(deep=True)

    async def warmup(self) -> None:
        return None

    def status(self) -> dict:
        return {"source": "model", "loaded": True, "error": None}


class FakeRetriever:
    def __init__(self, result: RetrievalResult | None = None):
        self.result = result if result is not None else make_retrieval()
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None

    async def retrieve(self, *, query_text: str, emotions=(), needs=()) -> RetrievalResult:
        self.calls.append({"query": query_text, "emotions": list(emotions), "needs": list(needs)})
        if self.error is not None:
            raise self.error
        return self.result


class FakeLLM:
    name = "fake-llm"

    def __init__(self, deltas: list[str] | None = None, error: Exception | None = None):
        self.deltas = deltas if deltas is not None else [
            "أنا سامعك. ", "[[VERSE:MAT-11-28]]", " ", "[[SERMON:7]]", " خد نفس واتكلم براحتك."
        ]
        self.error = error
        self.calls = 0

    def available(self) -> bool:
        return True

    async def stream(self, bundle):
        self.calls += 1
        if self.error is not None:
            raise self.error
        for delta in self.deltas:
            await asyncio.sleep(0)
            yield delta


class StubRepository:
    """Duck-typed repository used by API/graph tests."""

    def __init__(self, *, verse_row: dict | None = None,
                 commentary_rows: list[dict] | None = None,
                 sermon_rows: list[dict] | None = None):
        self.verse_row = verse_row
        self.commentary_rows = commentary_rows or []
        self.sermon_rows = sermon_rows or []
        self.fail = False
        self.closed = False
        self.calls: list[tuple] = []

    def _check(self) -> None:
        if self.fail:
            raise RepositoryError("stub database failure")

    def get_verse(self, verse_id: str) -> dict | None:
        self.calls.append(("get_verse", verse_id))
        self._check()
        return self.verse_row

    def fetch_commentaries(self, verse_ids: list[str]) -> list[dict]:
        self.calls.append(("fetch_commentaries", list(verse_ids)))
        self._check()
        return self.commentary_rows

    def list_sermons(self, limit: int, *, emotion: str | None = None,
                     topic: str | None = None) -> list[dict]:
        self.calls.append(("list_sermons", limit, emotion, topic))
        self._check()
        return self.sermon_rows

    def ping(self) -> bool:
        return not self.fail

    def close(self) -> None:
        self.closed = True


def make_services(
    *,
    settings: Settings | None = None,
    emotion_state: DetectedStateOut | None = None,
    retrieval: RetrievalResult | None = None,
    llm: FakeLLM | None = None,
    repository: StubRepository | None = None,
    sessions: SessionStore | None = None,
    emotions: FakeEmotionService | None = None,
    retriever: FakeRetriever | None = None,
) -> Services:
    settings = settings or make_settings()
    return Services(
        settings=settings,
        emotions=emotions or FakeEmotionService(emotion_state),
        retriever=retriever or FakeRetriever(retrieval),
        llm=llm or FakeLLM(),
        fallback_llm=DeterministicResponder(),
        sessions=sessions or SessionStore(ttl_sec=60, max_turns=8, max_sessions=100),
        repository=repository or StubRepository(),
        embedder=Embedder(settings),
        reranker=NoopReranker(),
    )


async def collect_events(services: Services, message: str, *,
                         session_id: str | None = None) -> list[dict]:
    request = ChatRequest(message=message, session_id=session_id)
    return [event async for event in services.orchestrator.stream(request, request_id="test-request")]


def run_events(services: Services, message: str, *,
               session_id: str | None = None) -> list[dict]:
    return asyncio.run(collect_events(services, message, session_id=session_id))


def text_of(events: Iterable[dict]) -> str:
    return "".join(str(event.get("delta", "")) for event in events if event.get("type") == "text")


def metadata_of(events: list[dict]) -> dict:
    metadata = [event for event in events if event.get("type") == "metadata"]
    assert metadata, f"no metadata event in {[e.get('type') for e in events]}"
    return metadata[-1]


def parse_sse_lines(lines: Iterable[str]) -> list[dict]:
    events: list[dict] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            events.append(json.loads(line[5:].strip()))
    return events


def parse_sse_text(body: str) -> list[dict]:
    return parse_sse_lines(body.splitlines())
