"""EmotionService tests: ONNX injection, missing artifacts, heuristic + crisis fallback."""
from __future__ import annotations

import asyncio

from app.services.emotions import (
    CRISIS_ADDENDUM,
    EmotionService,
    classifier_factory,
    heuristic_detect,
)


class _FakeSignal:
    def metadata(self) -> dict:
        return {
            "text_normalized": "انا مدايق",
            "emotions": [{"label": "anxiety", "prob": 0.88}],
            "needs": [{"label": "reassurance", "prob": 0.71}],
            "primary_emotion": "anxiety",
            "crisis": {"level": "none", "hits": []},
            "is_broad": False,
        }


class _FakeClassifier:
    def __init__(self, *, fail: bool = False):
        self.fail = fail
        self.calls = 0

    def classify(self, text: str) -> _FakeSignal:
        self.calls += 1
        if self.fail:
            raise RuntimeError("onnx session exploded")
        return _FakeSignal()


def test_heuristic_flags_critical_crisis():
    state = heuristic_detect("مش عايز أعيش")
    assert state.crisis.level == "critical"
    assert state.source == "heuristic"
    assert state.crisis.hits and state.crisis.hits[0].level == "critical"


def test_heuristic_emotions_and_broadness():
    state = heuristic_detect("أنا قلقان من الشغل ومش عارف أعمل إيه")
    labels = {emotion.label for emotion in state.emotions}
    assert "anxiety" in labels
    assert state.is_broad is False
    assert heuristic_detect("أنا مدايق").is_broad is True
    assert heuristic_detect("أنا مبسوط وممتن النهاردة").primary_emotion == "gratitude"


def test_missing_onnx_model_falls_back_to_heuristic(tmp_path):
    service = EmotionService(classifier_factory(tmp_path))
    state = asyncio.run(service.classify("أنا قلقان من الشغل"))
    assert state.source == "heuristic"
    assert service.loaded is False
    assert service.status()["error"]


def test_injected_classifier_marks_source_model():
    classifier = _FakeClassifier()
    service = EmotionService(lambda: classifier)
    state = asyncio.run(service.classify("أنا مدايق من الشغل"))
    assert state.source == "model"
    assert state.primary_emotion == "anxiety"
    assert service.loaded is True
    assert classifier.calls == 1


def test_classifier_failure_falls_back_and_keeps_guardrail():
    service = EmotionService(lambda: _FakeClassifier(fail=True))
    state = asyncio.run(service.classify("مش عايز أعيش"))
    assert state.source == "heuristic"
    assert state.crisis.level == "critical"
    assert service.status()["error"].startswith("classify failed")


def test_factory_returning_none_is_handled():
    service = EmotionService(lambda: None)
    state = asyncio.run(service.classify("أنا مدايق"))
    assert state.source == "heuristic"
    assert service.status()["error"] == "classifier factory returned None"


def test_warmup_never_raises():
    def exploding_factory():
        raise OSError("disk gone")

    asyncio.run(EmotionService(exploding_factory).warmup())


def test_artifact_loader_runs_before_classifier_factory():
    events: list[str] = []
    classifier = _FakeClassifier()

    async def loader():
        events.append("download-or-verify-artifacts")

    def factory():
        events.append("load-onnx")
        return classifier

    service = EmotionService(factory, asset_loader=loader)
    state = asyncio.run(service.classify("أنا مدايق من الشغل"))
    assert state.source == "model"
    assert events == ["download-or-verify-artifacts", "load-onnx"]


def test_artifact_loader_failure_uses_heuristic_without_calling_factory():
    def factory():
        raise AssertionError("factory must not run when provisioning failed")

    async def loader():
        raise RuntimeError("HF Model Repo unavailable")

    service = EmotionService(factory, asset_loader=loader)
    state = asyncio.run(service.classify("أشعر بقلق شديد"))
    assert state.source == "heuristic"
    assert service.loaded is False
    assert "HF Model Repo unavailable" in service.status()["error"]


def test_crisis_addendum_mentions_human_help_and_no_numbers():
    assert "أب اعتراف" in CRISIS_ADDENDUM
    assert "متخصص" in CRISIS_ADDENDUM
    assert not any(char.isdigit() for char in CRISIS_ADDENDUM)
