"""Offline tests for the M4 runtime layer.

Deliberately dependency-free: no torch, no onnxruntime, no network. Every check here
guards logic the backend relies on (crisis routing, label thresholds, data contract),
so it can run on the developer machine and in CI before Colab training.
"""
from __future__ import annotations

import asyncio
import json
import math
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _path in (HERE, HERE.parent):  # m4/ + project root (arabic.py)
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import pytest

import emotions as E
import make_seed_data as MS

SEED = HERE / "seed_examples.jsonl"


# --------------------------------------------------------------------------------------
# Taxonomy and post-processing
# --------------------------------------------------------------------------------------
def test_taxonomy_matches_design():
    assert len(E.EMOTIONS) == 8 and len(set(E.EMOTIONS)) == 8
    assert len(E.NEEDS) == 4 and len(set(E.NEEDS)) == 4
    assert set(E.AR_LABELS) == set(E.EMOTIONS) | set(E.NEEDS)
    assert len(set(E.AR_LABELS.values())) == len(E.AR_LABELS)


def test_postprocess_caps_labels_and_sorts():
    pred = E.postprocess([0.0] * 8, [0.0] * 4)  # sigmoid(0) == 0.5, all pass 0.5 threshold
    assert len(pred.emotions) == 3 and len(pred.needs) == 3
    probs = [s.prob for s in pred.emotions]
    assert probs == sorted(probs, reverse=True)
    assert pred.max_emotion_prob == pytest.approx(0.5)


def test_postprocess_threshold_floor():
    strict = E.Thresholds(emotions={e: 0.9 for e in E.EMOTIONS},
                          needs={n: 0.9 for n in E.NEEDS})
    pred = E.postprocess([0.0] * 8, [0.0] * 4, strict)
    assert len(pred.emotions) == 1  # nothing passes 0.9; top-1 kept because 0.5 >= floor
    assert pred.emotions[0].prob == pytest.approx(0.5)

    no_floor = E.Thresholds(emotions={e: 0.9 for e in E.EMOTIONS},
                            needs={n: 0.9 for n in E.NEEDS}, floor=0.8)
    pred = E.postprocess([0.0] * 8, [0.0] * 4, no_floor)
    assert pred.emotions == () and pred.needs == ()


def test_postprocess_top_label():
    logits = [-2.0, -2.0, 2.0, -2.0, -2.0, -2.0, -2.0, -2.0]
    pred = E.postprocess(logits, [1.0, -2.0, -2.0, -2.0])
    assert pred.top_emotion == "anxiety" and pred.top_emotion == pred.emotions[0].label
    assert pred.needs[0].label == "comfort"


def test_postprocess_rejects_bad_logits():
    with pytest.raises(ValueError):
        E.postprocess([0.0] * 7, [0.0] * 4)
    with pytest.raises(ValueError):
        E.postprocess([0.0] * 8, [0.0] * 3)
    with pytest.raises(ValueError):
        E.postprocess([float("nan")] + [0.0] * 7, [0.0] * 4)


def test_sigmoid_is_finite_everywhere():
    for x in (-1000.0, -30.0, -1.0, 0.0, 1.0, 30.0, 1000.0):
        value = E._sigmoid(x)
        assert math.isfinite(value) and 0.0 <= value <= 1.0


def test_thresholds_roundtrip_and_validation(tmp_path: Path):
    path = tmp_path / "thresholds.json"
    thresholds = E.Thresholds(
        emotions={e: 0.4 for e in E.EMOTIONS},
        needs={n: 0.6 for n in E.NEEDS},
        max_len=64,
    )
    path.write_text(json.dumps(thresholds.to_dict()), encoding="utf-8")
    loaded = E.Thresholds.load(path)
    assert loaded.max_len == 64
    assert loaded.emotions["anxiety"] == pytest.approx(0.4)
    assert loaded.needs["comfort"] == pytest.approx(0.6)

    with pytest.raises(ValueError):
        E.Thresholds(emotions={e: 1.2 for e in E.EMOTIONS}, needs={n: 0.5 for n in E.NEEDS})
    with pytest.raises(ValueError):
        E.Thresholds(emotions={e: 0.5 for e in E.EMOTIONS[:-1]}, needs={n: 0.5 for n in E.NEEDS})
    with pytest.raises(ValueError):
        E.Thresholds(emotions={e: 0.5 for e in E.EMOTIONS}, needs={n: 0.5 for n in E.NEEDS}, max_len=4)

    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({"emotions": {}, "needs": {}}), encoding="utf-8")
    with pytest.raises(ValueError):
        E.Thresholds.load(broken)


# --------------------------------------------------------------------------------------
# Crisis guardrail
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "مش عايز أعيش",
    "أنا مش عايز أعيش خلاص",
    "هأنتحر بكرة",
    "أنا عايز أقتل نفسي",
    "نفسي أموت وأرتاح",
    "أتمنى الموت",
    "I want to kill myself",
])
def test_crisis_critical(text: str):
    assert E.detect_crisis(text).level == "critical"


@pytest.mark.parametrize("text", [
    "",
    "السلام عليكم",
    "الحمد لله أنا كويس",
    "أنا مدايق من الشغل ومش عارف أعمل إيه",
    "مش هأنتحر، الحمد لله",
    "أنا مش عايز أموت، أنا بس تعبان",
    "مش ناوي أنتحر",
    "I don't want to die, I'm just tired",
    "I'm not suicidal",
    "مش هأذي نفسي",
])
def test_crisis_none(text: str):
    assert E.detect_crisis(text).level == "none", E.detect_crisis(text)


@pytest.mark.parametrize("text", [
    "مفيش أمل خلاص",
    "أنا مش قادر أكمل",
    "مفيش فايدة فيا",
    "الدنيا ملهاش معني",
    "I'm hopeless and can't go on",
])
def test_crisis_elevated(text: str):
    assert E.detect_crisis(text).level == "elevated", E.detect_crisis(text)


@pytest.mark.parametrize("text", [
    "أتمنى أموت وأكون مع المسيح",
    "أنا عايز أموت وأكون مع المسيح",
    "I want to die and be with Christ",
])
def test_crisis_religious_hope_is_not_ideation(text: str):
    assert E.detect_crisis(text).level == "none", E.detect_crisis(text)


def test_crisis_addendum_is_deterministic_and_safe():
    assert len(E.CRISIS_ADDENDUM) > 100
    assert "أب اعتراف" in E.CRISIS_ADDENDUM
    assert "متخصص" in E.CRISIS_ADDENDUM
    assert E.CRISIS_LLM_HINT and "addendum" in E.CRISIS_LLM_HINT
    # A hotline number must never be hallucinated into the fixed text.
    assert not any(ch.isdigit() for ch in E.CRISIS_ADDENDUM)


# --------------------------------------------------------------------------------------
# Agent signal
# --------------------------------------------------------------------------------------
def test_is_broad_rules():
    confident = E.postprocess([1.0] * 8, [0.5] * 4)
    assert E.is_broad("انا مدايق", confident) is True
    assert E.is_broad("انا مدايق من الشغل ومش عارف اعمل ايه", confident) is False

    unsure = E.postprocess([-5.0] * 8, [-5.0] * 4)
    assert E.is_broad("انا قلقان جدا من بكرة", unsure) is True
    assert E.is_broad("انا قلقان جدا من بكرة وكل حاجة حواليا بقت صعبة ومحتاج حد يساعدني", unsure) is False


def test_assess_fuses_model_and_crisis_and_is_json_safe():
    pred = E.postprocess([0.0] * 8, [0.0] * 4)
    signal = E.assess("مش عايز أعيش", pred)
    assert signal.crisis.triggered is True and signal.needs_addendum is True
    payload = signal.metadata()
    assert payload["crisis"]["level"] == "critical"
    assert payload["primary_emotion"] == signal.top_emotion
    json.dumps(payload, ensure_ascii=False)  # must be serialisable for the SSE metadata event


def test_assess_normalizes_text():
    pred = E.postprocess([0.0] * 8, [0.0] * 4)
    signal = E.assess("أَنَا مَدَايِق", pred)
    assert signal.text_normalized == "انا مدايق"


# --------------------------------------------------------------------------------------
# Dataset contract
# --------------------------------------------------------------------------------------
def test_seed_dataset_covers_every_label():
    examples = E.load_jsonl_dataset(SEED)
    assert len(examples) >= 48
    counts = E.dataset_counts(examples)
    missing = [e for e in E.EMOTIONS if counts["emotions"][e] == 0]
    missing += [n for n in E.NEEDS if counts["needs"][n] == 0]
    assert not missing, f"uncovered labels: {missing}"
    assert len({ex.normalized for ex in examples}) == len(examples)
    assert all(1 <= len(ex.emotions) <= 3 for ex in examples)


def test_dataset_rejects_unknown_label(tmp_path: Path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"text": "أنا مدايق", "emotions": ["joy"], "needs": ["comfort"]}),
                    encoding="utf-8")
    with pytest.raises(E.DatasetError):
        E.load_jsonl_dataset(path)


def test_dataset_dedupes_by_normalized_text(tmp_path: Path):
    record = {"text": "أَنَا مَدَايِق", "emotions": ["anxiety"], "needs": ["comfort"]}
    path = tmp_path / "dupes.jsonl"
    path.write_text("\n".join([json.dumps(record)] * 3), encoding="utf-8")
    assert len(E.load_jsonl_dataset(path)) == 1
    with pytest.raises(E.DatasetError):
        E.load_jsonl_dataset(path, dedupe=False)


def test_dataset_missing_file():
    with pytest.raises(E.DatasetError):
        E.load_jsonl_dataset(SEED / "does_not_exist.jsonl")


# --------------------------------------------------------------------------------------
# Classifier bootstrap errors (no model needed)
# --------------------------------------------------------------------------------------
def test_classifier_reports_missing_artifacts(tmp_path: Path):
    clf = E.EmotionClassifier(tmp_path)
    assert clf.thresholds == E.DEFAULT_THRESHOLDS
    with pytest.raises(FileNotFoundError):
        clf.classify("مرحبا")


# --------------------------------------------------------------------------------------
# Seed generator gates + crash-safe resumability
# --------------------------------------------------------------------------------------
def test_seed_generator_validation_gate():
    seen: set[str] = set()
    items = [
        {"text": "أنا مدايق من الشغل", "emotions": ["anxiety"], "needs": ["comfort"]},
        {"text": "مش عايز أعيش", "emotions": ["grief"], "needs": ["comfort"]},  # crisis -> guarded
        {"text": "أنا مبسوط", "emotions": ["joy"], "needs": ["comfort"]},  # unknown label
        {"text": "أنا زعلان", "emotions": ["grief", "anger", "guilt"], "needs": ["comfort"]},
        {"text": "أنا مدايق من الشغل", "emotions": ["anxiety"], "needs": ["comfort"]},  # duplicate
    ]
    kept, dropped = MS.validate_items(items, seen)
    assert len(kept) == 1 and kept[0]["emotions"] == ["anxiety"]
    assert len(dropped) == 4


def test_seed_generator_repairs_torn_checkpoint(tmp_path: Path):
    path = tmp_path / "generated.jsonl"
    good = {"text": "أنا مدايق من الشغل", "emotions": ["anxiety"], "needs": ["comfort"]}
    path.write_text(json.dumps(good, ensure_ascii=False) + "\n" + '{"text": "torn', encoding="utf-8")
    records, seen, unreadable = MS._read_existing(path)
    assert len(records) == 1 and len(seen) == 1 and unreadable == 1
    MS._rewrite(path, records)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_seed_generator_parses_fenced_json():
    raw = '```json\n{"items":[{"text":"أنا تعبان","emotions":["burnout"],"needs":["comfort"]}]}\n```'
    assert MS._parse_batch(raw)[0]["text"] == "أنا تعبان"
    assert MS._parse_batch('{"items": []}') == []


# --------------------------------------------------------------------------------------
# Gemini / OpenAI-compatible configuration and retry behaviour (offline)
# --------------------------------------------------------------------------------------
def test_seed_llm_config_defaults_and_overrides():
    assert MS.llm_config({}) == {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.5-flash",
    }
    assert MS.llm_config({"LLM_BASE_URL": "  ", "LLM_MODEL": " "}) == MS.llm_config({})
    assert MS.llm_config({"LLM_BASE_URL": "https://example.test/v1", "LLM_MODEL": "other"}) == {
        "base_url": "https://example.test/v1", "model": "other",
    }


def test_seed_make_client_uses_gemini_with_only_the_api_key(monkeypatch):
    captured = {}

    class CapturingClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(AsyncOpenAI=CapturingClient))
    monkeypatch.setenv("LLM_API_KEY", "  test-key-from-colab-secret  ")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    MS.make_client()
    assert captured == {
        "api_key": "test-key-from-colab-secret",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "max_retries": 0,
    }


def test_seed_make_client_rejects_missing_key_before_sdk_import(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "openai", None)
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        MS.make_client()


class FakeSeedHTTPError(Exception):
    def __init__(self, message, *, status_code=None, body=None, headers=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.response = types.SimpleNamespace(
            status_code=status_code,
            headers=headers or {},
            text=json.dumps(body, ensure_ascii=False) if body is not None else "",
        )


def _seed_quota_error(retry_delay: str, *, daily: bool) -> FakeSeedHTTPError:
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
    return FakeSeedHTTPError("Error code: 429 - quota exceeded", status_code=429, body=body)


def test_seed_error_classifier_reads_wrapped_array_and_retry_delay():
    daily = _seed_quota_error("45706s", daily=True)
    assert MS.classify_llm_error(daily) == ("daily", 45706.0)
    minute = _seed_quota_error("23s", daily=False)
    assert MS.classify_llm_error(minute) == ("rate_limit", 23.0)
    auth = FakeSeedHTTPError("bad key", status_code=401)
    assert MS.classify_llm_error(auth)[0] == "fatal"


class _Resp:
    def __init__(self, content):
        class Message:
            pass
        message = Message()
        message.content = content
        choice = Message()
        choice.message = message
        self.choices = [choice]


class SeedScriptedClient:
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
        return _Resp(item)


GOOD_BATCH = json.dumps({"items": [
    {"text": "أنا مدايق من الشغل ومش عارف أعمل إيه", "emotions": ["anxiety"], "needs": ["guidance"]}
]}, ensure_ascii=False)


def _run_seed_generation(monkeypatch, tmp_path: Path, client, **kwargs):
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(MS.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(MS.random, "uniform", lambda a, b: 0.0)
    out = tmp_path / "generated.jsonl"
    report = asyncio.run(MS.generate_async(
        target=1, out=out, rpm=600, batch=1, include_bundled=False, client=client,
        model="gemini-2.5-flash", **kwargs))
    return report, out, sleeps


def test_seed_generator_retries_per_minute_429_then_appends(monkeypatch, tmp_path: Path):
    client = SeedScriptedClient([_seed_quota_error("23s", daily=False), GOOD_BATCH])
    report, out, sleeps = _run_seed_generation(monkeypatch, tmp_path, client)
    assert client.calls == 2
    assert report["total"] == 1 and report["requests"] == 2
    assert report["stopped_reason"] is None
    assert sleeps and sleeps[0] == 23.0
    assert len(E.load_jsonl_dataset(out)) == 1


def test_seed_generator_stops_on_daily_quota_without_sleeping(monkeypatch, tmp_path: Path):
    client = SeedScriptedClient([_seed_quota_error("45706s", daily=True), GOOD_BATCH])
    report, out, sleeps = _run_seed_generation(monkeypatch, tmp_path, client)
    assert client.calls == 1
    assert report["total"] == 0 and report["stopped_reason"] == "daily_quota"
    assert sleeps == [] and not out.exists()


def test_seed_generator_stops_on_long_retry_window(monkeypatch, tmp_path: Path):
    client = SeedScriptedClient([_seed_quota_error("600s", daily=False), GOOD_BATCH])
    report, _, sleeps = _run_seed_generation(monkeypatch, tmp_path, client)
    assert client.calls == 1 and report["stopped_reason"] == "quota_window" and sleeps == []


def test_seed_generator_stops_on_fatal_auth_error(monkeypatch, tmp_path: Path):
    client = SeedScriptedClient([FakeSeedHTTPError("bad key", status_code=401), GOOD_BATCH])
    report, _, sleeps = _run_seed_generation(monkeypatch, tmp_path, client)
    assert client.calls == 1 and report["stopped_reason"] == "fatal:FakeSeedHTTPError" and sleeps == []


def test_seed_generator_survives_malformed_json_batch(monkeypatch, tmp_path: Path):
    client = SeedScriptedClient(["not json", GOOD_BATCH])
    report, out, _ = _run_seed_generation(monkeypatch, tmp_path, client)
    assert client.calls == 2 and report["malformed_batches"] == 1
    assert report["total"] == 1 and len(E.load_jsonl_dataset(out)) == 1
