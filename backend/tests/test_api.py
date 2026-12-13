"""API tests: SSE contract, auth, rate limit, validation, reader endpoints."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.main import create_app
from tests.fakes import (
    VERSE_TEXT,
    StubRepository,
    make_services,
    make_settings,
    parse_sse_lines,
)

CHAT_URL = "/api/v1/chat/stream"
CHAT_BODY = {"message": "أنا مدايق من الشغل ومش عارف أعمل إيه", "session_id": "s1"}


def _app(services=None, **overrides):
    settings = make_settings(**overrides)
    services = services or make_services(settings=settings)
    return create_app(settings, services)


def test_healthz_reports_features():
    with TestClient(_app()) as client:
        response = client.get("/healthz")
        assert response.status_code == 200
        body = response.json()
        assert body["version"] == "0.5.0"
        assert set(body["features"]) == {"emotion", "embeddings", "reranker", "llm", "database"}
        assert body["config"]["db_configured"] is True


def test_chat_sse_contract_status_text_metadata():
    with TestClient(_app()) as client:
        with client.stream("POST", CHAT_URL, json=CHAT_BODY) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            lines = list(response.iter_lines())
        events = parse_sse_lines(lines)

    assert events[0]["type"] == "status"
    assert events[-1]["type"] == "metadata"
    assert events[-1]["decision"] == "retrieve"
    text = "".join(event.get("delta", "") for event in events if event["type"] == "text")
    assert VERSE_TEXT in text
    assert events[-1]["verses"][0]["text_diacritized"] == VERSE_TEXT
    assert events[-1]["sermons"][0]["start_sec"] == 754.0


@pytest.mark.parametrize("payload", [
    {},
    {"message": ""},
    {"message": "   "},
    {"message": "أنا مدايق", "session_id": "bad id!"},
    {"message": "x" * 2001},
])
def test_chat_validation(payload):
    with TestClient(_app()) as client:
        response = client.post(CHAT_URL, json=payload)
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"


def test_api_key_enforcement():
    settings = make_settings(api_key=SecretStr("s3cret"))
    services = make_services(settings=settings)
    with TestClient(create_app(settings, services)) as client:
        assert client.post(CHAT_URL, json=CHAT_BODY).status_code == 401
        assert client.post(CHAT_URL, json=CHAT_BODY,
                           headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.post(CHAT_URL, json=CHAT_BODY,
                           headers={"X-API-Key": "s3cret"}).status_code == 200


def test_rate_limit_returns_429_after_budget():
    settings = make_settings(rate_limit_chat_per_min=1)
    services = make_services(settings=settings)
    with TestClient(create_app(settings, services)) as client:
        assert client.post(CHAT_URL, json=CHAT_BODY).status_code == 200
        response = client.post(CHAT_URL, json=CHAT_BODY)
    assert response.status_code == 429
    assert response.json()["detail"]["code"] == "rate_limited"


def test_verse_endpoint_returns_verse_and_commentaries():
    repo = StubRepository(
        verse_row={
            "id": "MAT-11-28", "book_code": "MAT", "chapter": 11, "verse_num": 28,
            "text_diacritized": VERSE_TEXT, "book_name_ar": "متى",
        },
        commentary_rows=[{
            "verse_id": "MAT-11-28",
            "father": "أبونا تادرس يعقوب ملطي",
            "source_book": "تفسير إنجيل متى",
            "content": "التعب هنا تعب الروح والجسد.",
        }],
    )
    services = make_services(repository=repo)
    with TestClient(create_app(services.settings, services)) as client:
        response = client.get("/api/v1/verses/mat-11-28")
        assert response.status_code == 200
        body = response.json()
        assert body["id"] == "MAT-11-28"
        assert body["text_diacritized"] == VERSE_TEXT
        assert body["commentaries"][0]["father"] == "أبونا تادرس يعقوب ملطي"

        assert client.get("/api/v1/verses/BAD").status_code == 422
        repo.verse_row = None
        assert client.get("/api/v1/verses/MAT-1-1").status_code == 404


def test_verse_endpoint_database_failure_returns_503():
    repo = StubRepository(verse_row={"id": "MAT-11-28"})
    repo.fail = True
    services = make_services(repository=repo)
    with TestClient(create_app(services.settings, services)) as client:
        assert client.get("/api/v1/verses/MAT-11-28").status_code == 503


def test_sermons_endpoint_filters_and_validation():
    repo = StubRepository(sermon_rows=[{
        "id": 4, "title": "العظة على الجبل", "speaker": "أبونا بولس جورج",
        "audio_url": "https://pub-example.r2.dev/sermons/rafiq/abc.opus",
        "duration_sec": 1800, "source_url": None,
    }])
    services = make_services(repository=repo)
    with TestClient(create_app(services.settings, services)) as client:
        response = client.get("/api/v1/sermons", params={"limit": 5, "emotion": "burnout"})
        assert response.status_code == 200
        assert response.json()[0]["id"] == 4

        assert client.get("/api/v1/sermons", params={"emotion": "joy"}).status_code == 422
        repo.fail = True
        assert client.get("/api/v1/sermons").status_code == 503


def test_root_lists_service_endpoints():
    with TestClient(_app()) as client:
        body = client.get("/").json()
    assert body["chat_stream"] == "POST /api/v1/chat/stream"
    assert body["docs"] == "/docs"
