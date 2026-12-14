"""Gemini remote embedder: response shape, auth, caching, errors and FTS fallback."""
from __future__ import annotations

import asyncio
import json
import math

import httpx
import pytest

from app.config import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GEMINI_API_BASE_URL,
    Settings,
)
from app.services.embedder import EXPECTED_DIM, EXPECTED_MODEL, Embedder, parse_embedding
from tests.fakes import make_settings


def _unit_rows() -> tuple[list[float], list[float]]:
    first = [0.0] * 1024
    first[0] = 3.0
    first[1] = 4.0
    second = [0.0] * 1024
    second[2] = 1.0
    return first, second


def _assert_unit(vector: tuple[float, ...]) -> None:
    assert len(vector) == 1024
    assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_parse_embedding_accepts_gemini_response_and_normalizes():
    first, _ = _unit_rows()
    for payload in ({"embedding": {"values": first}}, {"embedding": first}, first,
                    {"embeddings": [{"values": first}]}):
        vector = parse_embedding(payload)
        assert vector[0] == pytest.approx(0.6, abs=1e-9)
        assert vector[1] == pytest.approx(0.8, abs=1e-9)
        assert vector[2] == 0.0
        _assert_unit(vector)


def test_parse_embedding_rejects_bad_payloads():
    with pytest.raises(ValueError, match="dim"):
        parse_embedding({"embedding": {"values": [0.1] * 768}})
    with pytest.raises(ValueError, match="NaN|infinity"):
        parse_embedding({"embedding": {"values": [float("nan")] * 1024}})
    with pytest.raises(ValueError, match="error"):
        parse_embedding({"error": {"code": 429, "message": "quota exceeded"}})
    with pytest.raises(ValueError, match="zero|norm"):
        parse_embedding({"embedding": {"values": [0.0] * 1024}})
    with pytest.raises(ValueError, match="no values"):
        parse_embedding({"unexpected": True})


def test_remote_embedder_posts_expected_gemini_request_and_caches():
    captured: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append({"url": str(request.url), "headers": dict(request.headers),
                         "payload": json.loads(request.content)})
        return httpx.Response(200, json={"embedding": {"values": [0.5] * 1024}})

    async def scenario():
        settings = make_settings(llm_api_key="gemini_test_secret")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            embedder = Embedder(settings, client=client)
            await embedder.warmup()
            assert embedder.status()["state"] == "ready"
            first = await embedder.encode("سلام")
            cached = await embedder.encode("سلام")
            second = await embedder.encode("رجاء")
            return settings, embedder, first, cached, second

    settings, embedder, first, cached, second = asyncio.run(scenario())
    assert len(captured) == 2  # identical text served from the in-memory cache
    req = captured[-1]
    assert req["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"
    assert req["headers"].get("x-goog-api-key") == "gemini_test_secret"
    assert "key=" not in req["url"] and "gemini_test_secret" not in req["url"]
    assert req["payload"] == {
        "model": "models/gemini-embedding-001",
        "content": {"parts": [{"text": "رجاء"}]},
        "taskType": "RETRIEVAL_QUERY",
        "outputDimensionality": 1024,
    }
    assert first is not None and cached == first and second is not None
    _assert_unit(first)
    status = embedder.status()
    assert status["provider"] == "gemini" and status["state"] == "ready"
    assert status["model"] == "gemini-embedding-001" and status["dim"] == 1024
    assert "gemini_test_secret" not in str(status)
    assert "gemini_test_secret" not in str(settings.public_dict())
    assert settings.public_dict()["embedding_model"] == "gemini-embedding-001"
    assert settings.public_dict()["embedding_dimensions"] == 1024


def test_remote_timeout_returns_none_and_uses_cooldown():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("simulated timeout", request=request)

    async def scenario():
        settings = make_settings(llm_api_key="gemini_test", embed_timeout_sec=1.5, embed_cooldown_sec=60)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            embedder = Embedder(settings, client=client)
            first = await embedder.encode("قلق")
            second = await embedder.encode("حزن شديد")
            return embedder, first, second

    embedder, first, second = asyncio.run(scenario())
    assert first is None and second is None
    assert calls == 1  # cooldown avoids another timeout on every request
    status = embedder.status()
    assert status["state"] == "error"
    assert "timed out" in status["error"]


def test_remote_http_error_returns_none_with_sanitized_status():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, json={"error": {"code": 402, "status": "FAILED_PRECONDITION",
                                                "message": "Purchase pre-paid credits"}})

    async def scenario():
        settings = make_settings(llm_api_key="gemini_secret", embed_cooldown_sec=0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            embedder = Embedder(settings, client=client)
            vector = await embedder.encode("سلام")
            return embedder, vector

    embedder, vector = asyncio.run(scenario())
    assert vector is None
    status = embedder.status()
    assert status["state"] == "error"
    assert "HTTP 402" in status["error"] and "credits" in status["error"]
    assert "gemini_secret" not in str(status)


def test_missing_gemini_key_or_disabled_makes_no_network_call():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("network must not be called without a key / when disabled")

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            missing = Embedder(make_settings(llm_api_key=None), client=client)
            disabled = Embedder(make_settings(llm_api_key=None, embeddings_enabled=False), client=client)
            assert missing.status()["state"] == "error"
            assert missing.status()["error"] == "LLM_API_KEY is not configured"
            assert missing.status()["provider"] == "gemini"
            assert disabled.status()["state"] == "disabled"
            assert await missing.encode("قلق") is None
            assert await disabled.encode("قلق") is None

    asyncio.run(scenario())


def test_remote_invalid_response_returns_none_without_raising():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embedding": {"values": [0.1] * 768}})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            embedder = Embedder(make_settings(llm_api_key="gemini_test", embed_cooldown_sec=0), client=client)
            return embedder, await embedder.encode("سلام")

    embedder, vector = asyncio.run(scenario())
    assert vector is None
    assert "invalid Gemini embedding response" in embedder.status()["error"]
    assert "dim 768" in embedder.status()["error"]


def test_embedding_defaults_are_gemini_001_1024_without_hf():
    settings = Settings(_env_file=None, llm_api_key="test")
    assert DEFAULT_EMBEDDING_MODEL == EXPECTED_MODEL == "gemini-embedding-001"
    assert DEFAULT_EMBEDDING_DIM == EXPECTED_DIM == 1024
    assert settings.embedding_model == "gemini-embedding-001"
    assert settings.embedding_dimensions == 1024
    assert settings.gemini_api_base_url == DEFAULT_GEMINI_API_BASE_URL
    assert "https://generativelanguage.googleapis.com/v1beta" == DEFAULT_GEMINI_API_BASE_URL
    public = settings.public_dict()
    assert public["embedding_model"] == "gemini-embedding-001"
    assert public["embedding_dimensions"] == 1024
    assert "hf_embedding_url" not in public


def test_stale_bge_model_and_dimension_env_overrides_are_ignored():
    # Existing Render env may still carry the old EMBEDDING_MODEL value.
    settings = Settings(_env_file=None, llm_api_key="test", embedding_model="BAAI/bge-m3",
                        embedding_dimensions=768)
    assert settings.embedding_model == "gemini-embedding-001"
    assert settings.embedding_dimensions == 1024
