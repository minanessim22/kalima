"""Jina remote embedder: OpenAI-style data[0], auth, caching, errors and FTS fallback."""
from __future__ import annotations

import asyncio
import json
import math

import httpx
import pytest

from app.config import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_TASK,
    DEFAULT_JINA_EMBEDDINGS_URL,
    Settings,
)
from app.services.embedder import EXPECTED_DIM, EXPECTED_MODEL, Embedder, parse_embedding
from tests.fakes import make_settings


def _unit_values() -> list[float]:
    values = [0.0] * 1024
    values[0] = 3.0
    values[1] = 4.0
    return values


def _assert_unit(vector: tuple[float, ...]) -> None:
    assert len(vector) == 1024
    assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_parse_embedding_accepts_jina_openai_style_and_normalizes():
    vector = parse_embedding({"data": [{"embedding": _unit_values(), "index": 0}], "model": "jina-embeddings-v3"})
    assert vector[0] == pytest.approx(0.6, abs=1e-9)
    assert vector[1] == pytest.approx(0.8, abs=1e-9)
    assert vector[2] == 0.0
    _assert_unit(vector)


def test_parse_embedding_rejects_bad_payloads():
    with pytest.raises(ValueError, match="dim"):
        parse_embedding({"data": [{"embedding": [0.1] * 768}]})
    with pytest.raises(ValueError, match="NaN|infinity"):
        parse_embedding({"data": [{"embedding": [float("nan")] * 1024}]})
    with pytest.raises(ValueError, match="error"):
        parse_embedding({"error": {"message": "Invalid API key"}})
    with pytest.raises(ValueError, match="zero|norm"):
        parse_embedding({"data": [{"embedding": [0.0] * 1024}]})
    with pytest.raises(ValueError, match="no data"):
        parse_embedding({"unexpected": True})
    with pytest.raises(ValueError, match="not an object"):
        parse_embedding([])


def test_remote_embedder_posts_expected_jina_request_and_caches():
    captured: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append({"url": str(request.url), "headers": dict(request.headers),
                         "payload": json.loads(request.content)})
        return httpx.Response(200, json={"data": [{"embedding": [0.5] * 1024, "index": 0}]})

    async def scenario():
        # LLM_API_KEY is for chat only and must not authenticate embeddings.
        settings = make_settings(llm_api_key="gemini_chat_only", jina_api_key="jina_test_secret")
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
    assert req["url"] == "https://api.jina.ai/v1/embeddings"
    assert req["headers"].get("authorization") == "Bearer jina_test_secret"
    assert "gemini_chat_only" not in json.dumps(req)
    assert req["payload"] == {
        "model": "jina-embeddings-v3",
        "task": "retrieval.query",
        "dimensions": 1024,
        "normalized": True,
        "input": ["رجاء"],
    }
    assert first is not None and cached == first and second is not None
    _assert_unit(first)
    status = embedder.status()
    assert status["provider"] == "jina" and status["state"] == "ready"
    assert status["model"] == "jina-embeddings-v3" and status["dim"] == 1024
    assert status["task"] == "retrieval.query"
    assert "jina_test_secret" not in str(status)
    public = settings.public_dict()
    assert public["embedding_model"] == "jina-embeddings-v3"
    assert public["embedding_dimensions"] == 1024
    assert public["embedding_task"] == "retrieval.query"
    assert public["jina_api_key_configured"] is True
    assert "jina_test_secret" not in str(public) and "gemini_chat_only" not in str(public)


def test_remote_timeout_returns_none_and_uses_cooldown():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("simulated timeout", request=request)

    async def scenario():
        settings = make_settings(jina_api_key="jina_test", embed_timeout_sec=1.5, embed_cooldown_sec=60)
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
        return httpx.Response(429, headers={"Retry-After": "30"}, json={
            "detail": "Rate limit exceeded. Please try again later."})

    async def scenario():
        settings = make_settings(jina_api_key="jina_secret", embed_cooldown_sec=0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            embedder = Embedder(settings, client=client)
            vector = await embedder.encode("سلام")
            return embedder, vector

    embedder, vector = asyncio.run(scenario())
    assert vector is None
    status = embedder.status()
    assert status["state"] == "error"
    assert "HTTP 429" in status["error"] and "Rate limit" in status["error"]
    assert "jina_secret" not in str(status)


def test_missing_jina_key_or_disabled_makes_no_network_call():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("network must not be called without JINA_API_KEY / when disabled")

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            missing = Embedder(make_settings(llm_api_key="gemini_only", jina_api_key=None), client=client)
            disabled = Embedder(make_settings(jina_api_key=None, embeddings_enabled=False), client=client)
            assert missing.status()["state"] == "error"
            assert missing.status()["error"] == "JINA_API_KEY is not configured"
            assert missing.status()["provider"] == "jina"
            assert missing.status()["task"] == "retrieval.query"
            assert disabled.status()["state"] == "disabled"
            assert await missing.encode("قلق") is None
            assert await disabled.encode("قلق") is None

    asyncio.run(scenario())


def test_remote_invalid_response_returns_none_without_raising():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": [0.1] * 768}]})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            embedder = Embedder(make_settings(jina_api_key="jina_test", embed_cooldown_sec=0), client=client)
            return embedder, await embedder.encode("سلام")

    embedder, vector = asyncio.run(scenario())
    assert vector is None
    assert "invalid Jina embedding response" in embedder.status()["error"]
    assert "dim 768" in embedder.status()["error"]


def test_embedding_defaults_are_jina_v3_1024():
    settings = Settings(_env_file=None, llm_api_key="test", jina_api_key="jina_test")
    assert DEFAULT_EMBEDDING_MODEL == EXPECTED_MODEL == "jina-embeddings-v3"
    assert DEFAULT_EMBEDDING_DIM == EXPECTED_DIM == 1024
    assert DEFAULT_EMBEDDING_TASK == "retrieval.query"
    assert settings.embedding_model == "jina-embeddings-v3"
    assert settings.embedding_dimensions == 1024
    assert settings.jina_api_url == DEFAULT_JINA_EMBEDDINGS_URL
    assert "https://api.jina.ai/v1/embeddings" == DEFAULT_JINA_EMBEDDINGS_URL
    public = settings.public_dict()
    assert public["embedding_model"] == "jina-embeddings-v3"
    assert public["embedding_dimensions"] == 1024
    assert public["jina_api_key_configured"] is True
    assert "gemini_api_base_url" not in public


def test_stale_bge_or_gemini_model_and_dimension_env_overrides_are_ignored():
    # Existing Render env may still carry an old EMBEDDING_MODEL value.
    for stale in ("BAAI/bge-m3", "gemini-embedding-001"):
        settings = Settings(_env_file=None, llm_api_key="test", embedding_model=stale,
                            embedding_dimensions=768)
        assert settings.embedding_model == "jina-embeddings-v3"
        assert settings.embedding_dimensions == 1024
