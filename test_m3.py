import asyncio, json, sys, types, pytest
import httpx
from pathlib import Path
import tagging as T
import embed_index as E

KNOWN = {"MAT-11-28", "PSA-23-1"}

def test_parse_drops_hallucinations():
    raw = json.dumps({"results": [{"id": 1, "emotion_tags": ["burnout", "bogus"], "topic_tags": ["hope", "x"],
                                   "verse_refs": ["MAT-11-28", "MAT-99-99", "junk"]}]})
    r = T.parse_results("```json\n" + raw + "\n```", {1}, KNOWN)[1]
    assert r["emotion_tags"] == ["burnout"] and r["topic_tags"] == ["hope"]
    assert r["linked_verse_ids"] == ["MAT-11-28"] and set(r["dropped_refs"]) == {"MAT-99-99", "junk"}

def test_missing_id_raises():
    with pytest.raises(ValueError):
        T.parse_results(json.dumps({"results": []}), {1}, KNOWN)


def test_parse_accepts_top_level_list_response():
    # gemini-3.1-flash-lite returned a bare JSON array instead of {"results": [...]}.
    raw = json.dumps([
        {"id": 1, "emotion_tags": ["burnout", "anxiety"], "topic_tags": ["hope"],
         "verse_refs": ["MAT-11-28"]},
        {"id": 2, "emotion_tags": ["gratitude"], "topic_tags": ["prayer"],
         "verse_refs": []},
    ])
    parsed = T.parse_results(raw, {1, 2}, KNOWN)
    assert parsed[1]["emotion_tags"] == ["burnout", "anxiety"]
    assert parsed[1]["topic_tags"] == ["hope"]
    assert parsed[1]["linked_verse_ids"] == ["MAT-11-28"]
    assert parsed[2]["linked_verse_ids"] == []


def test_parse_accepts_items_wrapper():
    raw = json.dumps({"items": [
        {"id": 1, "emotion_tags": ["loneliness"], "topic_tags": ["comfort"],
         "verse_refs": ["PSA-23-1"]},
    ]})
    parsed = T.parse_results(raw, {1}, KNOWN)
    assert parsed[1]["emotion_tags"] == ["loneliness"]
    assert parsed[1]["linked_verse_ids"] == ["PSA-23-1"]

class FakeClient:
    def __init__(self): self.calls = 0; self.chat = self; self.completions = self
    async def create(self, **kw):
        self.calls += 1
        ids = [int(x) for x in __import__("re").findall(r"id=(\d+)", kw["messages"][1]["content"])]
        body = json.dumps({"results": [{"id": i, "emotion_tags": ["anxiety"], "topic_tags": ["hope"],
                                        "verse_refs": ["PSA-23-1"]} for i in ids]})
        class M: content = body
        class C: message = M
        class R: choices = [C]
        return R

def test_checkpoint_resume(tmp_path: Path):
    chunks = [{"id": i, "transcript": "نص"} for i in range(1, 6)]
    ck = tmp_path / "ck.jsonl"
    c1 = FakeClient()
    s = asyncio.run(T.tag_all(chunks, KNOWN, ck, client=c1, model="m", rpm=600, tpm=10**7, per_request=2, max_requests=1))
    assert s["ok"] == 2 and len(T.load_done(ck)) == 2
    c2 = FakeClient()
    asyncio.run(T.tag_all(chunks, KNOWN, ck, client=c2, model="m", rpm=600, tpm=10**7, per_request=2))
    assert len(T.load_done(ck)) == 5 and c2.calls == 2   # only the 3 remaining chunks (2 requests)


# ----------------------------------------------------------------------------------
# Gemini / OpenAI-compatible configuration and rate-limit handling (offline)
# ----------------------------------------------------------------------------------
def test_llm_config_defaults_to_gemini_and_honours_overrides():
    assert T.llm_config({}) == {
        "base_url": T.DEFAULT_LLM_BASE_URL,
        "model": T.DEFAULT_LLM_MODEL,
    }
    assert T.DEFAULT_LLM_BASE_URL == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert T.DEFAULT_LLM_MODEL == "gemini-2.5-flash"
    assert T.llm_config({"LLM_BASE_URL": "  ", "LLM_MODEL": " "}) == {
        "base_url": T.DEFAULT_LLM_BASE_URL,
        "model": T.DEFAULT_LLM_MODEL,
    }
    assert T.llm_config({"LLM_BASE_URL": "https://example.test/v1", "LLM_MODEL": "other"}) == {
        "base_url": "https://example.test/v1",
        "model": "other",
    }


def test_make_client_uses_gemini_with_only_the_api_key(monkeypatch):
    captured = {}

    class CapturingClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(AsyncOpenAI=CapturingClient))
    monkeypatch.setenv("LLM_API_KEY", "  test-key-from-colab-secret  ")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    T.make_client()
    assert captured == {
        "api_key": "test-key-from-colab-secret",
        "max_retries": 0,
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
    }


def test_make_client_rejects_missing_key_before_sdk_import(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "openai", None)  # any import would now fail
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        T.make_client()


class FakeHTTPError(Exception):
    def __init__(self, message, *, status_code=None, body=None, headers=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.response = types.SimpleNamespace(
            status_code=status_code,
            headers=headers or {},
            text=json.dumps(body, ensure_ascii=False) if body is not None else "",
        )


def _google_quota_error(retry_delay: str, *, daily: bool) -> FakeHTTPError:
    body = [{
        "error": {
            "code": 429,
            "message": "You exceeded your current quota, please check your plan and billing details.",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
                    {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"},
                    *([{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}] if daily else []),
                ]},
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay},
            ],
        }
    }]
    return FakeHTTPError("Error code: 429 - quota exceeded", status_code=429, body=body)


def test_classifier_reads_wrapped_array_daily_quota_and_retry_delay():
    error = _google_quota_error("45706s", daily=True)
    assert T.classify_llm_error(error) == ("daily", 45706.0)


def test_classifier_reads_per_minute_quota_and_header():
    error = _google_quota_error("23s", daily=False)
    assert T.classify_llm_error(error) == ("rate_limit", 23.0)
    header_only = FakeHTTPError("Rate limit", status_code=429, headers={"Retry-After": "17"})
    assert T.classify_llm_error(header_only) == ("rate_limit", 17.0)


def test_classifier_distinguishes_transient_and_fatal_errors():
    class APIConnectionError(Exception):
        pass

    assert T.classify_llm_error(APIConnectionError("network down"))[0] == "transient"
    assert T.classify_llm_error(FakeHTTPError("unavailable", status_code=503))[0] == "transient"
    assert T.classify_llm_error(FakeHTTPError("invalid API key", status_code=401))[0] == "fatal"
    assert T.classify_llm_error(FakeHTTPError("bad model", status_code=404))[0] == "fatal"


def _response(content='{"ok": true}'):
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=content))])


class ScriptedClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class NoopLimiter:
    async def acquire(self, tokens: int) -> None:
        return None


def test_call_llm_retries_minute_limit_with_server_delay(monkeypatch):
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(T.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(T.random, "uniform", lambda a, b: 0.0)
    minute_limit = _google_quota_error("23s", daily=False)
    client = ScriptedClient([minute_limit, _response()])
    result = asyncio.run(T.call_llm(client, "gemini-2.5-flash", NoopLimiter(), "text", 10, max_retries=3))
    assert result == '{"ok": true}' and client.calls == 2
    assert sleeps == [23.0]


def test_call_llm_stops_immediately_on_daily_quota(monkeypatch):
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(T.asyncio, "sleep", fake_sleep)
    client = ScriptedClient([_google_quota_error("45706s", daily=True), _response()])
    with pytest.raises(T.DailyQuotaExhausted):
        asyncio.run(T.call_llm(client, "m", NoopLimiter(), "text", 10, max_retries=3))
    assert client.calls == 1 and sleeps == []


def test_call_llm_does_not_retry_authentication_errors(monkeypatch):
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(T.asyncio, "sleep", fake_sleep)
    client = ScriptedClient([FakeHTTPError("bad key", status_code=401), _response()])
    with pytest.raises(T.FatalLLMError):
        asyncio.run(T.call_llm(client, "m", NoopLimiter(), "text", 10, max_retries=3))
    assert client.calls == 1 and sleeps == []


def test_tag_all_stops_on_daily_quota_and_keeps_checkpoint_empty(tmp_path):
    ck = tmp_path / "ck.jsonl"
    chunks = [{"id": i, "transcript": "نص"} for i in (1, 2, 3, 4)]
    client = ScriptedClient([_google_quota_error("45706s", daily=True)])
    stats = asyncio.run(T.tag_all(chunks, KNOWN, ck, client=client, model="m",
                                   rpm=600, tpm=10**7, per_request=1, workers=1))
    assert stats["daily_quota"] is True and stats["ok"] == 0
    assert client.calls == 1
    assert T.load_done(ck) == {}


# ----------------------------------------------------------------------------------
# Jina jina-embeddings-v3 (1024-d) re-indexing: HTTP, pacing, retries, checkpoint
# ----------------------------------------------------------------------------------
def _jina_vector(first: float = 3.0, extra: float = 0.0) -> list[float]:
    values = [0.0] * 1024
    values[0] = first
    values[1] = 4.0 if first == 3.0 else 0.0
    values[2] = extra
    return values


def test_jina_batch_embed_request_dimensions_normalization_and_index_order():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        items = [
            {"index": i, "embedding": _jina_vector(3.0, float(i))}
            for i in range(len(captured["body"]["input"]))
        ]
        return httpx.Response(200, json={"data": list(reversed(items)), "usage": {"total_tokens": 12}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = E.JinaEmbedder("jina-test-key", rpm=0, tpm=0, client=client)
        vectors = embedder.batch_embed(["الأولى", "الثانية"], task=E.TASK_DOCUMENT)

    assert captured["url"] == "https://api.jina.ai/v1/embeddings"
    assert captured["auth"] == "Bearer jina-test-key"
    assert captured["body"] == {
        "model": "jina-embeddings-v3",
        "task": "retrieval.passage",
        "dimensions": 1024,
        "normalized": True,
        "input": ["الأولى", "الثانية"],
    }
    assert len(vectors) == 2 and len(vectors[0]) == 1024
    # Reversed API order is sorted by index; the first input has extra=0.
    assert vectors[0][0] == pytest.approx(0.6) and vectors[0][1] == pytest.approx(0.8)
    assert vectors[0][2] == 0.0 and vectors[1][2] > 0.0
    assert sum(x * x for x in vectors[0]) == pytest.approx(1.0)


def test_jina_query_uses_retrieval_query_task_and_separate_jina_key(monkeypatch):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"data": [{"embedding": _jina_vector(3.0), "index": 0}]})

    monkeypatch.setenv("JINA_API_KEY", " jina-colab-secret ")
    monkeypatch.setenv("LLM_API_KEY", "gemini-chat-only-secret")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = E.make_embedder(rpm=0, tpm=0, client=client)
        vector = embedder.embed_query("سلام")
    assert captured["url"] == "https://api.jina.ai/v1/embeddings"
    assert captured["auth"] == "Bearer jina-colab-secret"
    assert "gemini-chat-only-secret" not in json.dumps(captured)
    assert captured["body"] == {
        "model": "jina-embeddings-v3",
        "task": "retrieval.query",
        "dimensions": 1024,
        "normalized": True,
        "input": ["سلام"],
    }
    assert len(vector) == 1024
    assert vector[0] == pytest.approx(0.6) and vector[1] == pytest.approx(0.8)


def test_jina_defaults_missing_key_and_oversize_batch_fail_before_network(monkeypatch):
    monkeypatch.delenv("JINA_API_KEY", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "gemini-only")
    with pytest.raises(RuntimeError, match="JINA_API_KEY"):
        E.make_embedder()
    embedder = E.JinaEmbedder("key", rpm=0, tpm=0)
    assert embedder.batch_size == 100 == E.MAX_BATCH_SIZE
    assert E.DEFAULT_RPM == 15.0 and E.DEFAULT_TPM <= 100_000.0
    assert E.EMBEDDING_MODEL == "jina-embeddings-v3" and E.EMBEDDING_DIM == 1024
    assert E.EMBED_ORDER == ("sermon_chunks", "verses")
    with pytest.raises(ValueError, match="at most 100"):
        embedder.batch_embed(["x"] * 101)
    embedder.close()


def test_jina_429_retries_with_retry_after_then_succeeds():
    sleeps = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "23"},
                                  json={"detail": "Rate limit exceeded"})
        return httpx.Response(200, json={"data": [{"embedding": _jina_vector(3.0), "index": 0}],
                                         "usage": {"total_tokens": 4}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = E.JinaEmbedder("key", rpm=0, tpm=0, client=client, sleep=sleeps.append,
                                  rand=lambda a, b: 0.0)
        vectors = embedder.batch_embed(["نص"])
    assert calls == 2 and sleeps == [23.0]
    assert len(vectors) == 1 and vectors[0][0] == pytest.approx(0.6)


def test_jina_rpm_and_adaptive_tpm_pacing_wait_before_next_request():
    now = [0.0]
    sleeps = []
    calls = 0

    def fake_sleep(seconds):
        sleeps.append(round(seconds, 3))
        now[0] += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        count = len(json.loads(request.content)["input"])
        return httpx.Response(200, json={
            "data": [{"embedding": _jina_vector(3.0), "index": i} for i in range(count)],
            "usage": {"total_tokens": 80},
        })

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = E.JinaEmbedder("key", rpm=60, tpm=100, batch_size=2, client=client,
                                  sleep=fake_sleep, rand=lambda a, b: 0.0, clock=lambda: now[0])
        embedder.batch_embed(["a", "b"])
        embedder.batch_embed(["c", "d"])
    assert calls == 2
    # First call: no initial wait. Second: 1s RPM gate, then wait for the 80-token
    # usage to leave the rolling 60s TPM window before sending the next batch.
    assert sleeps[0] == 1.0 and sleeps[1] > 58.0
    assert now[0] >= 60.0


def test_jina_transient_503_exhausts_retries_and_reports_error():
    sleeps = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, headers={"Retry-After": "1"}, json={"detail": "temporarily unavailable"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = E.JinaEmbedder("key", rpm=0, tpm=0, max_retries=2, client=client,
                                  sleep=sleeps.append, rand=lambda a, b: 0.0)
        with pytest.raises(E.EmbeddingError, match="after 3 attempts"):
            embedder.batch_embed(["نص"])
    assert calls == 3 and sleeps == [1.0, 1.0]


def test_jina_daily_quota_stops_without_sleeping_or_retrying():
    sleeps = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": "400"},
                              json={"detail": "Quota exceeded for requests per day."})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = E.JinaEmbedder("key", rpm=0, tpm=0, client=client, sleep=sleeps.append)
        with pytest.raises(E.EmbeddingQuotaExhausted, match="quota"):
            embedder.batch_embed(["نص"])
    assert calls == 1 and sleeps == []


def test_jina_fatal_401_does_not_retry():
    calls = 0
    sleeps = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, json={"detail": "Invalid API key"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = E.JinaEmbedder("bad", rpm=0, tpm=0, client=client, sleep=sleeps.append)
        with pytest.raises(E.EmbeddingError, match="HTTP 401"):
            embedder.embed_query("سلام")
    assert calls == 1 and sleeps == []


def test_jina_bad_dimension_and_missing_data_raise():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"embedding": [0.1] * 768, "index": 0}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        embedder = E.JinaEmbedder("key", rpm=0, tpm=0, client=client)
        with pytest.raises(E.EmbeddingResponseError, match="dimension 768"):
            embedder.batch_embed(["نص"])

    def bad_count(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": []})

    with httpx.Client(transport=httpx.MockTransport(bad_count)) as client:
        embedder = E.JinaEmbedder("key", rpm=0, tpm=0, client=client)
        with pytest.raises(E.EmbeddingResponseError, match="expected 1 embeddings, got 0"):
            embedder.batch_embed(["نص"])


class _FakeResult:
    def __init__(self, rows): self._rows = list(rows)
    def fetchall(self): return list(self._rows)


class _FakeCursor:
    def __init__(self, conn): self.conn = conn
    def __enter__(self): return self
    def __exit__(self, *exc): return False
    def executemany(self, sql, params):
        assert "embedding=%s::halfvec" in sql
        self.conn.pending.extend(params)


class _FakeConn:
    def __init__(self, state):
        self.state = state
        self.pending = []
    def __enter__(self): return self
    def __exit__(self, *exc): return False
    def execute(self, sql, params=None):
        self.state.setdefault("selects", []).append(sql)
        table = "verses" if " from verses " in sql else "sermon_chunks"
        return _FakeResult(self.state[table])
    def cursor(self): return _FakeCursor(self)
    def commit(self):
        self.state.setdefault("committed", []).extend(p[1] for p in self.pending)
        self.pending.clear()


class _FakeJinaEmbedder:
    def __init__(self, *, batch_size=2, fail_at=None):
        self.model = E.EMBEDDING_MODEL
        self.dimensions = E.EMBEDDING_DIM
        self.batch_size = batch_size
        self.fail_at = fail_at
        self.calls = []

    def batch_embed(self, texts, *, task=E.TASK_DOCUMENT):
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise E.EmbeddingQuotaExhausted("daily quota reset pending")
        assert task == "retrieval.passage"
        self.calls.append((list(texts), task))
        vectors = []
        for i, _ in enumerate(texts):
            vec = [0.0] * 1024
            vec[i % 1024] = 1.0
            vectors.append(tuple(vec))
        return vectors


def _fake_state():
    return {"verses": [(1, "one"), (2, "two"), (3, "three"), (4, "four")],
            "sermon_chunks": [(7, "chunk seven")]}


def test_embed_table_overwrites_all_rows_batches_and_resumes(tmp_path):
    state = _fake_state()
    ck = tmp_path / "embedding_checkpoint.jsonl"
    factory = lambda dsn: _FakeConn(state)
    embedder = _FakeJinaEmbedder(batch_size=2)

    stats = E.embed_table("fake-dsn", embedder, "verses", batch=2, checkpoint=ck,
                          connection_factory=factory)
    assert stats == {"table": "verses", "rows": 4, "already_current": 0,
                     "embedded": 4, "remaining": 0}
    assert [len(call[0]) for call in embedder.calls] == [2, 2]
    assert all(call[1] == E.TASK_DOCUMENT for call in embedder.calls)
    assert state["committed"] == [1, 2, 3, 4]
    assert len(state["selects"]) == 1 and "embedding is null" not in state["selects"][0].lower()
    checkpoint = E.load_checkpoint(ck)
    assert set(checkpoint) == {("verses", str(i)) for i in (1, 2, 3, 4)}
    raw = [json.loads(line) for line in ck.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert all(rec["model"] == "jina-embeddings-v3" and rec["dimensions"] == 1024 for rec in raw)

    # A rerun after completion makes zero API calls and skips all rows.
    again = _FakeJinaEmbedder(batch_size=2)
    second = E.embed_table("fake-dsn", again, "verses", batch=2, checkpoint=ck,
                           connection_factory=factory)
    assert second == {"table": "verses", "rows": 4, "already_current": 4,
                      "embedded": 0, "remaining": 0}
    assert again.calls == []


def test_embed_table_quota_stop_keeps_completed_batches_and_changed_text_reembeds(tmp_path):
    state = _fake_state()
    ck = tmp_path / "embedding_checkpoint.jsonl"
    factory = lambda dsn: _FakeConn(state)
    quota_embedder = _FakeJinaEmbedder(batch_size=2, fail_at=1)
    with pytest.raises(E.EmbeddingQuotaExhausted):
        E.embed_table("fake-dsn", quota_embedder, "verses", batch=2, checkpoint=ck,
                      connection_factory=factory)
    assert quota_embedder.calls == [(["one", "two"], E.TASK_DOCUMENT)]
    assert state["committed"] == [1, 2]
    assert set(E.load_checkpoint(ck)) == {("verses", "1"), ("verses", "2")}

    # Quota reset: only remaining rows are sent.
    resumed = _FakeJinaEmbedder(batch_size=2)
    stats = E.embed_table("fake-dsn", resumed, "verses", batch=2, checkpoint=ck,
                          connection_factory=factory)
    assert resumed.calls == [(["three", "four"], E.TASK_DOCUMENT)]
    assert stats["already_current"] == 2 and stats["embedded"] == 2 and stats["remaining"] == 0

    # If normalized text changes, only that row is re-embedded on a later run.
    state["verses"][1] = (2, "two changed")
    changed = _FakeJinaEmbedder(batch_size=2)
    stats = E.embed_table("fake-dsn", changed, "verses", batch=2, checkpoint=ck,
                          connection_factory=factory)
    assert changed.calls == [(["two changed"], E.TASK_DOCUMENT)]
    assert stats == {"table": "verses", "rows": 4, "already_current": 3,
                     "embedded": 1, "remaining": 0}


def test_checkpoint_ignores_bge_gemini_and_wrong_dimension_entries(tmp_path):
    ck = tmp_path / "embedding_checkpoint.jsonl"
    ck.write_text(
        json.dumps({"table": "verses", "id": "1", "model": "BAAI/bge-m3",
                    "dimensions": 1024, "sha256": "old"}) + "\n" +
        json.dumps({"table": "verses", "id": "2", "model": "gemini-embedding-001",
                    "dimensions": 1024, "sha256": "old"}) + "\n" +
        json.dumps({"table": "verses", "id": "3", "model": E.EMBEDDING_MODEL,
                    "dimensions": 768, "sha256": "old"}) + "\n",
        encoding="utf-8",
    )
    assert E.load_checkpoint(ck) == {}


def test_build_hnsw_sets_supabase_safe_memory_and_no_parallel_workers(monkeypatch):
    executed = []

    class FakeConn:
        def __enter__(self): return self
        def __exit__(self, *exc): return False
        def execute(self, sql, params=None): executed.append(sql)

    class FakePsycopg:
        Error = Exception
        @staticmethod
        def connect(*args, **kwargs): return FakeConn()

    monkeypatch.setitem(sys.modules, "psycopg", FakePsycopg)
    E.build_hnsw("fake-dsn")
    assert executed[0] == "set statement_timeout = 0"
    assert executed[1] == "set maintenance_work_mem = '64MB'"
    assert executed[2] == "set max_parallel_maintenance_workers = 0"
    assert all("128MB" not in statement for statement in executed)
    assert executed[3].startswith("create index if not exists verses_hnsw")
    assert executed[4].startswith("create index if not exists chunks_hnsw")
