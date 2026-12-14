import asyncio, json, sys, types, pytest
from pathlib import Path
import tagging as T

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
