"""Jina reranker: request shape, reordering, fallback, and health status."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.services.reranker import JinaReranker, NoopReranker, build_reranker
from tests.fakes import make_settings, make_verse


def _candidates():
    return [
        make_verse("MAT-11-28", text="تعالوا إلي يا جميع المتعبين"),
        make_verse("PSA-23-1", text="الرب راعي فلا يعوزني شيء"),
        make_verse("JHN-3-16", text="لأنه هكذا أحب الله العالم"),
    ]


def test_build_reranker_uses_jina_when_configured():
    reranker = build_reranker(make_settings(rerank_enabled=True, jina_api_key="jina_key"))
    assert isinstance(reranker, JinaReranker)
    assert reranker.enabled is True
    assert reranker.status()["state"] == "ok"
    assert reranker.status()["model"] == "jina-reranker-v2-base-multilingual"
    asyncio.run(reranker.aclose())


def test_build_reranker_disables_without_key_or_flag():
    assert isinstance(build_reranker(make_settings(rerank_enabled=True, jina_api_key=None)), NoopReranker)
    assert isinstance(build_reranker(make_settings(rerank_enabled=False, jina_api_key="jina_key")), NoopReranker)
    assert build_reranker(make_settings()).status()["state"] == "disabled"


def test_jina_reranker_posts_and_reorders_by_relevance():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append({"url": str(request.url), "headers": dict(request.headers),
                         "payload": json.loads(request.content)})
        return httpx.Response(200, json={"results": [
            {"index": 2, "relevance_score": 0.99},
            {"index": 0, "relevance_score": 0.31},
            {"index": 1, "relevance_score": 0.12},
        ]})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            reranker = JinaReranker(make_settings(rerank_enabled=True, jina_api_key="jina_secret"),
                                    client=client)
            ordered = await reranker.rerank("رحمة الله وغفرانه للتائب", _candidates())
            return reranker, ordered

    reranker, ordered = asyncio.run(scenario())
    assert [verse.id for verse in ordered] == ["JHN-3-16", "MAT-11-28", "PSA-23-1"]
    assert captured[0]["url"] == "https://api.jina.ai/v1/rerank"
    assert captured[0]["headers"].get("authorization") == "Bearer jina_secret"
    payload = captured[0]["payload"]
    assert payload["model"] == "jina-reranker-v2-base-multilingual"
    assert payload["query"] == "رحمة الله وغفرانه للتائب"
    assert payload["top_n"] == 3
    assert len(payload["documents"]) == 3
    assert reranker.status()["state"] == "ok"
    assert "jina_secret" not in json.dumps(reranker.status())


def test_jina_reranker_falls_back_on_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"detail": "Rate limit exceeded"})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            reranker = JinaReranker(make_settings(rerank_enabled=True, jina_api_key="jina_key"),
                                    client=client)
            ordered = await reranker.rerank("query", _candidates())
            return reranker, ordered

    reranker, ordered = asyncio.run(scenario())
    assert [verse.id for verse in ordered] == ["MAT-11-28", "PSA-23-1", "JHN-3-16"]  # RRF order kept
    assert reranker.status()["state"] == "ok"  # graceful: still available for next request
    assert "429" in reranker.status()["error"]


def test_jina_reranker_missing_results_falls_back():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            reranker = JinaReranker(make_settings(rerank_enabled=True, jina_api_key="jina_key"),
                                    client=client)
            return reranker, await reranker.rerank("q", _candidates())

    reranker, ordered = asyncio.run(scenario())
    assert [verse.id for verse in ordered] == ["MAT-11-28", "PSA-23-1", "JHN-3-16"]
    assert "no results" in reranker.status()["error"]

