"""EmotionService: wraps the M4 ONNX classifier with a safe heuristic fallback.

The M4 model is the source of truth when its artifacts exist. If the ONNX model
is missing or fails to load, the service falls back to a deterministic Arabic
lexicon plus the M4 crisis rules, and reports `source="heuristic"` so /healthz
and the chat metadata make the degradation visible. The crisis guardrail is
always rule based and independent of the model.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

from arabic import normalize_ar
from emotions import CRISIS_ADDENDUM, EMOTIONS, NEEDS, EmotionClassifier, detect_crisis

from app.models import CrisisHitOut, CrisisInfoOut, DetectedStateOut, EmotionScoreOut

log = logging.getLogger("app.emotions")

# Normalized-form keywords (no hamza/diacritics) matched against normalize_ar output.
_EMOTION_LEXICON: dict[str, tuple[str, ...]] = {
    "burnout": ("تعبان", "مرهق", "ارهاق", "مفيش طاقه", "مفيش طاقة", "مش قادر اكمل",
                "خمول", "منهك", "مستنزف"),
    "grief": ("حزن", "حزين", "زعلان", "فقد", "مات", "ميت", "وحشتني", "فراق", "بكيت", "مكسور"),
    "anxiety": ("قلق", "قلقان", "خايف", "خوف", "توتر", "متوتر", "مضطرب", "رعب", "وسواس"),
    "guilt": ("ذنب", "غلط", "مكسوف", "ندمان", "قصرت", "اسف", "خجلان"),
    "loneliness": ("وحده", "لوحدي", "وحيد", "محدش", "مفيش حد", "مهجور"),
    "anger": ("غضب", "عصبي", "عصبت", "مضايق", "مدايق", "قرف", "مقهور", "ظلم"),
    "confusion": ("مش عارف", "تايه", "محتار", "مش فاهم", "ضايع"),
    "gratitude": ("ممتن", "شاكر", "الحمد لله", "شكرا", "فرحان", "مبسوط", "ربنا كرمني"),
}

_NEED_LEXICON: dict[str, tuple[str, ...]] = {
    "comfort": ("زعلان", "حزين", "تعبان", "وجع", "مكسور", "وحده", "محتاج"),
    "reassurance": ("خايف", "قلقان", "طمني", "طمأنينه", "طمأنينة", "خوف"),
    "guidance": ("اعمل ايه", "محتاج اعرف", "قرار", "محتار", "مش عارف", "اختار"),
    "reflection": ("افكر", "معنى", "ليه", "سلام", "اتامل", "تامل"),
}


def _lexicon_scores(normalized: str, lexicon: dict[str, tuple[str, ...]],
                    labels: tuple[str, ...], *, floor: float = 0.42) -> list[EmotionScoreOut]:
    scored: list[EmotionScoreOut] = []
    for label in labels:
        hits = sum(1 for keyword in lexicon.get(label, ()) if keyword in normalized)
        if hits:
            scored.append(EmotionScoreOut(label=label, prob=min(0.92, floor + 0.14 * hits)))
    scored.sort(key=lambda item: item.prob, reverse=True)
    return scored[:3]


def heuristic_detect(text: str) -> DetectedStateOut:
    """Deterministic fallback used when the ONNX model is unavailable."""
    normalized = normalize_ar(text)
    crisis = detect_crisis(normalized, normalized=normalized)
    emotions = _lexicon_scores(normalized, _EMOTION_LEXICON, EMOTIONS)
    needs = _lexicon_scores(normalized, _NEED_LEXICON, NEEDS)
    words = len(normalized.split())
    broad = words <= 3 or (not emotions and words < 8)
    return DetectedStateOut(
        emotions=emotions,
        needs=needs,
        primary_emotion=emotions[0].label if emotions else None,
        crisis=CrisisInfoOut(
            level=crisis.level,
            hits=[CrisisHitOut(phrase=hit.phrase, level=hit.level) for hit in crisis.hits],
        ),
        is_broad=broad,
        source="heuristic",
    )


class EmotionService:
    """Lazy ONNX classifier with a rule-based fallback; safe to share across requests."""

    def __init__(
        self,
        classifier_factory: Callable[[], EmotionClassifier | None],
        *,
        asset_loader: Callable[[], Awaitable[object]] | None = None,
    ):
        self._factory = classifier_factory
        self._asset_loader = asset_loader
        self._classifier: EmotionClassifier | None = None
        self._attempted = False
        self._error: str | None = None
        self._lock = asyncio.Lock()

    @property
    def loaded(self) -> bool:
        return self._classifier is not None

    def status(self) -> dict:
        return {"source": "onnx-int8" if self.loaded else "heuristic",
                "loaded": self.loaded, "error": self._error}

    async def warmup(self) -> None:
        try:
            await self._ensure_loaded()
        except Exception:  # noqa: BLE001 - warmup must never crash startup
            log.exception("emotion warmup failed; heuristic fallback will be used")

    async def _ensure_loaded(self) -> EmotionClassifier | None:
        if self._attempted:
            return self._classifier
        async with self._lock:
            if self._attempted:
                return self._classifier
            self._attempted = True
            try:
                if self._asset_loader is not None:
                    await self._asset_loader()
                classifier = await asyncio.to_thread(self._factory)
            except Exception as exc:  # noqa: BLE001 - missing artifacts must not crash the app
                self._error = f"{type(exc).__name__}: {exc}"
                log.warning("emotion classifier unavailable (%s); heuristic fallback active", self._error)
                return None
            if classifier is None:
                self._error = "classifier factory returned None"
                log.warning("emotion classifier unavailable; heuristic fallback active")
                return None
            self._classifier = classifier
            log.info("emotion classifier loaded (ONNX INT8)")
        return self._classifier

    async def classify(self, text: str) -> DetectedStateOut:
        classifier = await self._ensure_loaded()
        if classifier is not None:
            try:
                signal = await asyncio.to_thread(classifier.classify, text)
                return DetectedStateOut(**signal.metadata(), source="model")
            except Exception as exc:  # noqa: BLE001 - a bad model call must not drop the guardrail
                self._error = f"classify failed: {type(exc).__name__}: {exc}"
                log.exception("emotion classifier failed; falling back to heuristic")
        return heuristic_detect(text)


def classifier_factory(model_dir: str | Path, *, threads: int = 2) -> Callable[[], EmotionClassifier | None]:
    """Build a factory that loads the M4 artifacts on first use."""
    path = Path(model_dir)

    def factory() -> EmotionClassifier | None:
        if not (path / "model_int8.onnx").exists():
            raise FileNotFoundError(f"M4 ONNX model not found at {path / 'model_int8.onnx'}")
        classifier = EmotionClassifier(path, threads=threads, low_memory=True)
        classifier.warmup()
        return classifier

    return factory


__all__ = ["CRISIS_ADDENDUM", "EmotionService", "classifier_factory", "heuristic_detect"]
