"""Remote HF Inference embedder: shapes, auth, caching, errors and FTS fallback."""
from __future__ import annotations

import asyncio
import json
import math

import httpx
import pytest

from app.config import DEFAULT_HF_EMBEDDING_URL
from app.services.embedder import Embedder, parse_embedding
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


def test_parse_embedding_accepts_flat_batched_and_token_level_shapes():
    first, second = _unit_rows()
    for payload in (first, [first], [first, second], [[first, second]]):
        vector = parse_embedding(payload)
        assert vector[0] == pytest.approx(0.6, abs=1e-9)
        assert vector[1] == pytest.approx(0.8, abs=1e-9)
        assert vector[2] == 0.0
        _assert_unit(vector)


def test_parse_embedding_accepts_openai_style_wrapper_and_rejects_bad_payloads():
    first, _ = _unit_rows()
    assert parse_embedding({"data": [{"embedding": first, "index": 0}]})[0] == pytest.approx(0.6)
    with pytest.raises(ValueError, match="dim"):
        parse_embedding([0.1] * 768)
    with pytest.raises(ValueError, match="NaN|infinity|non-finite|dim"):
        parse_embedding([float("nan")] * 1024)
    with pytest.raises(ValueError, match="error"):
        parse_embedding({"error": "Model is busy"})
    with pytest.raises(ValueError, match="zero|norm"):
        parse_embedding([0.0] * 1024)


def test_remote_embedder_posts_expected_request_and_caches():
    captured: dict = {}
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=[[0.5] * 1024])

    async def scenario():
        settings = make_settings(hf_token="hf_test_secret")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            embedder = Embedder(settings, client=client)
            await embedder.warmup()
            assert embedder.status()["state"] == "ready"
            first = await embedder.encode("سلام")
            cached = await embedder.encode("سلام")
            second = await embedder.encode("رجاء")
            return settings, embedder, first, cached, second

    settings, embedder, first, cached, second = asyncio.run(scenario())
    assert calls == 2  # identical text served from the in-memory cache
    assert captured["url"] == DEFAULT_HF_EMBEDDING_URL
    assert captured["url"] == "https://router.huggingface.co/hf-inference/models/BAAI/bge-m3/pipeline/feature-extraction"
    assert captured["auth"] == "Bearer hf_test_secret"
    assert captured["payload"] == {"inputs": "رجاء", "normalize": True, "truncate": True}
    assert first is not None and cached == first and second is not None
    _assert_unit(first)
    status = embedder.status()
    assert status["provider"] == "huggingface" and status["state"] == "ready"
    assert "hf_test_secret" not in str(status)
    assert "hf_test_secret" not in str(settings.public_dict())
    assert settings.public_dict()["hf_token_configured"] is True


def test_remote_timeout_returns_none_and_uses_cooldown():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("simulated timeout", request=request)

    async def scenario():
        settings = make_settings(hf_token="hf_test", embed_timeout_sec=1.5, embed_cooldown_sec=60)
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
        return httpx.Response(503, json={"error": "Model is currently loading"})

    async def scenario():
        settings = make_settings(hf_token="hf_secret", embed_cooldown_sec=0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            embedder = Embedder(settings, client=client)
            vector = await embedder.encode("سلام")
            return embedder, vector

    embedder, vector = asyncio.run(scenario())
    assert vector is None
    status = embedder.status()
    assert status["state"] == "error"
    assert "HTTP 503" in status["error"] and "loading" in status["error"]
    assert "hf_secret" not in str(status)


def test_missing_hf_token_or_disabled_makes_no_network_call():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("network must not be called without a token / when disabled")

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            missing = Embedder(make_settings(hf_token=None), client=client)
            disabled = Embedder(make_settings(hf_token=None, embeddings_enabled=False), client=client)
            assert missing.status()["state"] == "error"
            assert missing.status()["error"] == "HF_TOKEN is not configured"
            assert disabled.status()["state"] == "disabled"
            assert await missing.encode("قلق") is None
            assert await disabled.encode("قلق") is None

    asyncio.run(scenario())


def test_remote_invalid_response_returns_none_without_raising():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            embedder = Embedder(make_settings(hf_token="hf_test", embed_cooldown_sec=0), client=client)
            return embedder, await embedder.encode("سلام")

    embedder, vector = asyncio.run(scenario())
    assert vector is None
    assert "invalid HF Inference response" in embedder.status()["error"]
