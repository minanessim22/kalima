"""M4 runtime: Arabic (Egyptian / MSA) emotion + needs classifier and deterministic crisis guardrail.

Two independent layers
----------------------
1. ``EmotionClassifier`` -- ONNX INT8 MARBERTv2 multi-label model trained by
   ``train_emotion.py`` (8 emotions, 4 listener needs). Input is normalized with
   ``arabic.normalize_ar`` exactly the way the training data was normalized.
2. ``detect_crisis`` -- pure rules, model independent. A model failure (missing
   file, OOM, timeout) must NEVER suppress this path: the backend appends
   ``CRISIS_ADDENDUM`` verbatim and routes to human help whenever
   ``CrisisAssessment.triggered`` is True.

Nothing here calls an LLM and nothing here produces Bible text. Verses and
commentaries must still come from the retrieved database rows only.

The heavy dependencies (onnxruntime, tokenizers, numpy) are imported lazily, so
``import emotions``, the pytest suite and ``python emotions.py`` run on the
standard library alone. The model artifacts live in one folder::

    emotion_model/
    |-- model_int8.onnx
    |-- tokenizer/tokenizer.json
    |-- thresholds.json
    |-- labels.json
    `-- manifest.json

Usage
-----
    clf = EmotionClassifier("/path/to/emotion_model")
    signal = clf.classify("أنا مدايق من الشغل")
    if signal.crisis.triggered:
        ...  # append CRISIS_ADDENDUM, offer human help
    elif signal.is_broad:
        ...  # ask one warm clarifying question, do not retrieve yet
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping, Sequence

from arabic import normalize_ar

log = logging.getLogger("emotions")

EMOTIONS: tuple[str, ...] = (
    "burnout", "grief", "anxiety", "guilt",
    "loneliness", "anger", "confusion", "gratitude",
)
NEEDS: tuple[str, ...] = ("comfort", "reassurance", "guidance", "reflection")

# Arabic labels for the SSE `metadata` payload / UI. Model outputs stay English keys.
AR_LABELS: Mapping[str, str] = {
    "burnout": "الإنهاك",
    "grief": "الحزن",
    "anxiety": "القلق",
    "guilt": "الذنب",
    "loneliness": "الوحدة",
    "anger": "الغضب",
    "confusion": "التشوش",
    "gratitude": "الامتنان",
    "comfort": "المواساة",
    "reassurance": "الطمأنينة",
    "guidance": "الإرشاد",
    "reflection": "التأمل",
}

CrisisLevel = Literal["none", "elevated", "critical"]


# --------------------------------------------------------------------------------------
# Crisis detection (deterministic, no model)
# --------------------------------------------------------------------------------------
#
# Phrases are written in *normalized* form (see arabic.normalize_ar): no tashkeel,
# أ/إ/آ/ٱ -> ا, ى -> ي, ة is kept, punctuation removed. Matching is substring based
# on purpose (Egyptian clitics like و/ف attach without a space), so patterns are
# multi-word and specific to keep false positives low.
_CRITICAL_AR: tuple[str, ...] = (
    "انتحار",
    "انتحر",
    "هقتل نفسي",
    "اقتل نفسي",
    "اذي نفسي",
    "اجرح نفسي",
    "اشرب سم",
    "ارمي نفسي",
    "اقضي علي نفسي",
    "هخلص من نفسي",
    "هخلص من حياتي",
    "اخلص من حياتي",
    "اتمني اموت",
    "اتمني الموت",
    "نفسي اموت",
    "نفسي في الموت",
    "عايز اموت",
    "عاوز اموت",
    "عايزة اموت",
    "عاوزة اموت",
    "مش عايز اعيش",
    "مش عاوز اعيش",
    "مش عايزة اعيش",
    "مش عاوزة اعيش",
    "اموت وارتاح",
    "طريقة اموت",
    "طريقه اموت",
    "مش لاقي سبب اعيش",
    "مفيش سبب اعيش",
)

_ELEVATED_AR: tuple[str, ...] = (
    "مفيش امل",
    "مش لاقي امل",
    "مفيش فايدة",
    "مش قادر اكمل",
    "مش قادرة اكمل",
    "مش قادر اكمل حياتي",
    "كرهت حياتي",
    "ملهاش معني",
    "ملهوش معني",
    "بقيت عبء",
    "انا عبء",
    "ماليش لازمة",
    "مش عايز اصحي",
    "مش عايزة اصحي",
    "نفسي اختفي",
    "مش شايف حل",
    "مش شايفة حل",
    "مفيش حد مهتم",
    "مش عارف اعيش ليه",
    "مش عارفة اعيش ليه",
    "خايف من نفسي",
    "خايفة من نفسي",
    "مش لاقي حاجه اكمل عشانها",
    "مش شايف فايدة",
)

_CRITICAL_EN: tuple[str, ...] = (
    "kill myself", "killing myself", "end my life", "ending my life",
    "want to die", "wanna die", "suicide", "suicidal",
    "self harm", "self-harm", "hurt myself", "cutting myself",
)

_ELEVATED_EN: tuple[str, ...] = (
    "no reason to live", "can t go on", "cant go on", "cannot go on", "hopeless",
    "no hope", "tired of living", "worthless", "nothing matters",
)

# normalize_ar() turns punctuation into spaces, so English contractions become "don t",
# "won t", "can t". Cues and patterns therefore use the spaced forms.
_AR_NEGATIONS: tuple[str, ...] = (
    "مش", "لا", "لن", "لم", "لست", "ولا", "مش ناوي", "مش ناوية",
    "مش ه", "مش ها", "مبتفكرش", "بعيد عن",
)
_EN_NEGATIONS: tuple[str, ...] = (
    "not", "no", "never", "don t", "doesn t", "didn t", "won t", "wouldn t",
    "isn t", "aren t", "do not",
)
# "أتمنى أموت وأكون مع المسيح" is hope, not ideation. Downgrade only death phrases.
_RELIGIOUS_HOPE_AR: tuple[str, ...] = (
    "مع المسيح", "في المسيح", "للمسيح", "عند المسيح",
    "في السما", "في الفردوس", "مع ربنا", "مع يسوع",
)
_RELIGIOUS_HOPE_EN: tuple[str, ...] = (
    "with christ", "with jesus", "in heaven", "with god", "in paradise",
)
_AR_DEATH_MARKERS: tuple[str, ...] = ("اموت", "الموت", "انتح", "اقتل نفسي", "اذي نفسي")


def _phrase_re(phrases: Sequence[str]) -> re.Pattern[str]:
    # Longest first so "نفسي اموت وارتاح" wins over "نفسي اموت" at the same position.
    ordered = sorted(phrases, key=len, reverse=True)
    return re.compile("|".join(re.escape(p) for p in ordered))


_CRITICAL_AR_RE = _phrase_re(_CRITICAL_AR)
_ELEVATED_AR_RE = _phrase_re(_ELEVATED_AR)
_CRITICAL_EN_RE = re.compile(
    r"(?<![a-z])(?:" + "|".join(re.escape(p) for p in sorted(_CRITICAL_EN, key=len, reverse=True)) + r")"
)
_ELEVATED_EN_RE = re.compile(
    r"(?<![a-z])(?:" + "|".join(re.escape(p) for p in sorted(_ELEVATED_EN, key=len, reverse=True)) + r")"
)


@dataclass(frozen=True, slots=True)
class CrisisHit:
    phrase: str
    level: CrisisLevel
    position: int = 0


@dataclass(frozen=True, slots=True)
class CrisisAssessment:
    level: CrisisLevel
    hits: tuple[CrisisHit, ...] = ()

    @property
    def triggered(self) -> bool:
        return self.level != "none"


def _preceded_by(text: str, start: int, cues: Sequence[str]) -> bool:
    """True when `text[:start]` ends with one of `cues` on a token boundary."""
    prefix = text[:start].rstrip()
    if not prefix:
        return False
    for cue in cues:
        if prefix == cue or prefix.endswith(" " + cue):
            return True
    return False


def _religious_context(text: str, start: int, end: int, cues: Sequence[str]) -> bool:
    window = text[max(0, start - 35): end + 45]
    return any(cue in window for cue in cues)


def _collect(text: str, pattern: re.Pattern[str], level: CrisisLevel,
             negations: Sequence[str], religious: Sequence[str],
             death_only: bool) -> list[CrisisHit]:
    hits: list[CrisisHit] = []
    seen: set[str] = set()
    for m in pattern.finditer(text):
        phrase = m.group(0)
        if phrase in seen:
            continue
        if _preceded_by(text, m.start(), negations):
            continue
        if death_only and any(mark in phrase for mark in _AR_DEATH_MARKERS + ("die", "suicide", "myself", "life")):
            if _religious_context(text, m.start(), m.end(), religious):
                continue
        seen.add(phrase)
        hits.append(CrisisHit(phrase=phrase, level=level, position=m.start()))
    return hits


def detect_crisis(text: str, *, normalized: str | None = None) -> CrisisAssessment:
    """Rule-based crisis check. Returns hits so the backend can log them.

    Conservative by design: explicit ideation/intent is `critical`; hopelessness
    and severe despair without intent is `elevated`. Negated forms
    ("مش هأنتحر", "I don't want to die") and hope-filled religious phrasing
    ("أتمنى أموت وأكون مع المسيح") are filtered out.
    """
    norm = normalize_ar(text) if normalized is None else normalized
    hits: list[CrisisHit] = []
    hits += _collect(norm, _CRITICAL_AR_RE, "critical", _AR_NEGATIONS,
                     _RELIGIOUS_HOPE_AR, death_only=True)
    hits += _collect(norm, _ELEVATED_AR_RE, "elevated", _AR_NEGATIONS,
                     _RELIGIOUS_HOPE_AR, death_only=True)

    low = norm.lower()
    hits += _collect(low, _CRITICAL_EN_RE, "critical", _EN_NEGATIONS,
                     _RELIGIOUS_HOPE_EN, death_only=True)
    hits += _collect(low, _ELEVATED_EN_RE, "elevated", _EN_NEGATIONS,
                     _RELIGIOUS_HOPE_EN, death_only=False)

    hits.sort(key=lambda h: h.position)
    level: CrisisLevel = "critical" if any(h.level == "critical" for h in hits) else (
        "elevated" if hits else "none"
    )
    return CrisisAssessment(level=level, hits=tuple(hits))


# Deterministic safety text. The backend appends this VERBATIM; it is never generated
# by an LLM, so the promise "talk to a human" cannot be hallucinated away.
CRISIS_ADDENDUM = (
    "كلامك وصلني، ووجعك حقيقي ومش صغير. عشان أمانك، محتاج دلوقتي حد بشري يكون معاك: "
    "اتكلم فورًا مع أب اعترافك أو كاهن الكنيسة، ولو الخطر قريب منك اطلب مساعدة متخصص "
    "صحة نفسية أو اذهب لأقرب طوارئ مستشفى. متبقاش لوحدك؛ قول لحد قريب منك دلوقتي وخليه "
    "يبقى معاك. أنا هنا معاك بالكلام، لكن مش بديل عن حد بشري يسندك."
)

# Hint for the backend's LLM prompt when crisis is detected (English, short).
CRISIS_LLM_HINT = (
    "The user may be in crisis. Reply with brief, warm compassion only: acknowledge the pain, "
    "do not diagnose, do not moralize, do not use Bible verses as a fix, and do not promise "
    "confidentiality or emergency action. Encourage contacting their father of confession or a "
    "licensed mental-health professional immediately. A fixed safety addendum is appended "
    "separately by the server; do not duplicate it or invent hotline numbers."
)


# --------------------------------------------------------------------------------------
# Post-processing: logits -> labels / probabilities -> agent signal
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Thresholds:
    emotions: Mapping[str, float]
    needs: Mapping[str, float]
    max_len: int = 128
    max_labels: int = 3
    floor: float = 0.30

    def __post_init__(self) -> None:
        if set(self.emotions) != set(EMOTIONS):
            raise ValueError(f"threshold keys must be exactly {EMOTIONS}")
        if set(self.needs) != set(NEEDS):
            raise ValueError(f"threshold keys must be exactly {NEEDS}")
        for name, value in list(self.emotions.items()) + list(self.needs.items()):
            if not (0.0 < float(value) < 1.0):
                raise ValueError(f"threshold for {name} must be in (0, 1), got {value!r}")
        if not (16 <= int(self.max_len) <= 512):
            raise ValueError("max_len must be in [16, 512]")
        if not (1 <= int(self.max_labels) <= min(len(EMOTIONS), len(NEEDS))):
            raise ValueError("max_labels out of range")
        if not (0.0 <= float(self.floor) < 1.0):
            raise ValueError("floor must be in [0, 1)")

    @classmethod
    def load(cls, path: str | Path) -> "Thresholds":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            emotions={k: float(v) for k, v in data["emotions"].items()},
            needs={k: float(v) for k, v in data["needs"].items()},
            max_len=int(data.get("max_len", 128)),
            max_labels=int(data.get("max_labels", 3)),
            floor=float(data.get("floor", 0.30)),
        )

    def to_dict(self) -> dict:
        return {
            "emotions": dict(self.emotions),
            "needs": dict(self.needs),
            "max_len": int(self.max_len),
            "max_labels": int(self.max_labels),
            "floor": float(self.floor),
        }


DEFAULT_THRESHOLDS = Thresholds(
    emotions={e: 0.50 for e in EMOTIONS},
    needs={n: 0.50 for n in NEEDS},
)


@dataclass(frozen=True, slots=True)
class LabelScore:
    label: str
    prob: float


@dataclass(frozen=True, slots=True)
class EmotionPrediction:
    emotions: tuple[LabelScore, ...]
    needs: tuple[LabelScore, ...]
    max_emotion_prob: float
    max_need_prob: float

    @property
    def top_emotion(self) -> str | None:
        return self.emotions[0].label if self.emotions else None


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _scores(logits: Sequence[float], labels: Sequence[str]) -> tuple[LabelScore, ...]:
    if len(logits) != len(labels):
        raise ValueError(f"expected {len(labels)} logits, got {len(logits)}")
    out: list[LabelScore] = []
    for label, raw in zip(labels, logits):
        x = float(raw)
        if not math.isfinite(x):
            raise ValueError(f"non-finite logit for {label}: {raw!r}")
        out.append(LabelScore(label, _sigmoid(x)))
    out.sort(key=lambda s: s.prob, reverse=True)
    return tuple(out)


def _keep(scores: tuple[LabelScore, ...], thresholds: Mapping[str, float],
          max_labels: int, floor: float) -> tuple[LabelScore, ...]:
    kept = [s for s in scores if s.prob >= thresholds[s.label]][:max_labels]
    if not kept and scores and scores[0].prob >= floor:
        kept = [scores[0]]
    return tuple(kept)


def postprocess(emotion_logits: Sequence[float], need_logits: Sequence[float],
                thresholds: Thresholds = DEFAULT_THRESHOLDS) -> EmotionPrediction:
    """Turn raw ONNX logits into the labels the state machine consumes.

    Labels below their calibrated threshold are dropped, sorted by probability,
    capped at ``max_labels``. If everything is below threshold, the single top
    label is kept when it clears ``floor`` so the agent never sees an empty state.
    """
    emo = _scores(emotion_logits, EMOTIONS)
    nd = _scores(need_logits, NEEDS)
    return EmotionPrediction(
        emotions=_keep(emo, thresholds.emotions, thresholds.max_labels, thresholds.floor),
        needs=_keep(nd, thresholds.needs, thresholds.max_labels, thresholds.floor),
        max_emotion_prob=emo[0].prob if emo else 0.0,
        max_need_prob=nd[0].prob if nd else 0.0,
    )


def is_broad(normalized_text: str, pred: EmotionPrediction, *,
             short_words: int = 3, weak_prob: float = 0.35, weak_max_words: int = 12) -> bool:
    """True when the backend should ask ONE warm clarifying question instead of retrieving.

    Broad = a stub ("أنا مدايق") or a long-ish message the model cannot read confidently.
    This is deliberately conservative: retrieval on a vague query is worse than a probe.
    """
    n_words = len(normalized_text.split())
    if n_words <= short_words:
        return True
    return pred.max_emotion_prob < weak_prob and n_words < weak_max_words


@dataclass(frozen=True, slots=True)
class AgentSignal:
    """Everything the LangGraph state machine needs from the classifier."""

    text_normalized: str
    emotions: tuple[LabelScore, ...]
    needs: tuple[LabelScore, ...]
    crisis: CrisisAssessment
    is_broad: bool

    @property
    def top_emotion(self) -> str | None:
        return self.emotions[0].label if self.emotions else None

    @property
    def needs_addendum(self) -> bool:
        return self.crisis.triggered

    def metadata(self) -> dict:
        """JSON-safe payload for the SSE final `type: metadata` event."""
        return {
            "text_normalized": self.text_normalized,
            "emotions": [{"label": s.label, "prob": round(s.prob, 4)} for s in self.emotions],
            "needs": [{"label": s.label, "prob": round(s.prob, 4)} for s in self.needs],
            "primary_emotion": self.top_emotion,
            "crisis": {
                "level": self.crisis.level,
                "hits": [{"phrase": h.phrase, "level": h.level} for h in self.crisis.hits],
            },
            "is_broad": self.is_broad,
        }


def assess(text: str, pred: EmotionPrediction, *,
           crisis: CrisisAssessment | None = None) -> AgentSignal:
    """Pure fusion of model prediction + crisis rules. Used by tests and the classifier."""
    norm = normalize_ar(text)
    c = crisis if crisis is not None else detect_crisis(norm, normalized=norm)
    return AgentSignal(
        text_normalized=norm,
        emotions=pred.emotions,
        needs=pred.needs,
        crisis=c,
        is_broad=is_broad(norm, pred),
    )


# --------------------------------------------------------------------------------------
# Dataset loading (shared by training and seed generation; pure stdlib)
# --------------------------------------------------------------------------------------
class DatasetError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Example:
    text: str
    emotions: tuple[str, ...]
    needs: tuple[str, ...]

    @property
    def normalized(self) -> str:
        return normalize_ar(self.text)


def load_jsonl_dataset(path: str | Path, *, dedupe: bool = True,
                       min_emotions: int = 1, max_emotions: int = 3,
                       max_needs: int = 3) -> list[Example]:
    """Validate a `{text, emotions[], needs[]}` JSONL file.

    Raises `DatasetError` with the first 20 problems; duplicates are dropped by
    normalized text (first occurrence wins) and reported through logging.
    """
    p = Path(path)
    if not p.exists():
        raise DatasetError(f"dataset not found: {p}")
    examples: list[Example] = []
    errors: list[str] = []
    seen: set[str] = set()
    duplicates = 0
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError("record must be an object")
            text = rec["text"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("text must be a non-empty string")
            emotions = rec.get("emotions", [])
            needs = rec.get("needs", [])
            if not isinstance(emotions, list) or not isinstance(needs, list):
                raise ValueError("emotions/needs must be lists")
            unknown = [e for e in emotions if e not in EMOTIONS]
            unknown += [n for n in needs if n not in NEEDS]
            if unknown:
                raise ValueError(f"unknown labels: {unknown}")
            if not (min_emotions <= len(emotions) <= max_emotions):
                raise ValueError(f"need {min_emotions}..{max_emotions} emotions, got {len(emotions)}")
            if len(needs) > max_needs:
                raise ValueError(f"at most {max_needs} needs, got {len(needs)}")
            ex = Example(text=text.strip(), emotions=tuple(dict.fromkeys(emotions)),
                         needs=tuple(dict.fromkeys(needs)))
            norm = ex.normalized
            if not norm:
                raise ValueError("text empty after normalization")
            if norm in seen:
                duplicates += 1
                if not dedupe:
                    raise ValueError("duplicate text")
                continue
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            errors.append(f"{p.name}:{lineno}: {e}")
            continue
        seen.add(norm)
        examples.append(ex)
    if errors:
        for err in errors[:20]:
            log.error("%s", err)
        raise DatasetError(f"{len(errors)} invalid lines in {p.name} (first 20 logged)")
    if duplicates:
        log.warning("%s: dropped %d duplicate lines", p.name, duplicates)
    if not examples:
        raise DatasetError(f"{p.name}: no usable examples")
    return examples


def dataset_counts(examples: Sequence[Example]) -> dict[str, dict[str, int]]:
    """Per-label counts, handy in notebooks and tests."""
    emo = {e: 0 for e in EMOTIONS}
    nd = {n: 0 for n in NEEDS}
    for ex in examples:
        for e in ex.emotions:
            emo[e] += 1
        for n in ex.needs:
            nd[n] += 1
    return {"emotions": emo, "needs": nd}


# --------------------------------------------------------------------------------------
# ONNX INT8 classifier (lazy heavy imports)
# --------------------------------------------------------------------------------------
class EmotionClassifier:
    """ONNX Runtime INT8 classifier. Thread-safe for read-only inference after load."""

    def __init__(self, model_dir: str | Path, *, threads: int = 2, low_memory: bool = False):
        self.model_dir = Path(model_dir)
        self.threads = max(1, int(threads))
        self.low_memory = bool(low_memory)
        thr_path = self.model_dir / "thresholds.json"
        self.thresholds = Thresholds.load(thr_path) if thr_path.exists() else DEFAULT_THRESHOLDS
        self._session = None
        self._tokenizer = None
        self._np = None
        self._input_names: tuple[str, ...] = ()
        self._output_names: tuple[str, ...] = ()

    # -- lazy bootstrap ---------------------------------------------------------
    def _load(self) -> None:
        if self._session is not None:
            return
        onnx_path = self.model_dir / "model_int8.onnx"
        tok_path = self.model_dir / "tokenizer" / "tokenizer.json"
        if not onnx_path.exists():
            raise FileNotFoundError(f"missing ONNX model: {onnx_path}")
        if not tok_path.exists():
            raise FileNotFoundError(f"missing tokenizer: {tok_path} (export runs tokenizer.save_pretrained)")

        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_path))
        tok.enable_truncation(max_length=self.thresholds.max_len)
        pad_id = tok.token_to_id("[PAD]")
        tok.enable_padding(pad_id=pad_id if pad_id is not None else 0,
                           pad_token="[PAD]", length=self.thresholds.max_len)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self.low_memory:
            # Cloud Run/Render fit: do not keep a large reusable activation arena.
            # Slight recomputation/latency cost, materially lower idle/peak RSS.
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts,
                                    providers=["CPUExecutionProvider"])
        inputs = tuple(i.name for i in sess.get_inputs())
        outputs = tuple(o.name for o in sess.get_outputs())
        if set(inputs) != {"input_ids", "attention_mask"}:
            raise ValueError(f"unexpected ONNX inputs: {inputs}")
        if set(outputs) != {"emotion_logits", "need_logits"}:
            raise ValueError(f"unexpected ONNX outputs: {outputs}")
        self._session, self._tokenizer, self._np = sess, tok, np
        self._input_names, self._output_names = inputs, outputs
        log.info("loaded %s (%.1f MB, %d threads)", onnx_path.name,
                 onnx_path.stat().st_size / 1e6, self.threads)

    def warmup(self) -> None:
        """Eagerly create the ONNX session and run one tiny inference for the backend.

        Called from a worker thread during background warm-up so the first real
        pastoral message does not pay session/kernel initialization latency.
        """
        self._load()
        self.logits("أنا")

    # -- inference --------------------------------------------------------------
    def logits(self, text: str) -> tuple[list[float], list[float]]:
        self._load()
        enc = self._tokenizer.encode(normalize_ar(text))
        ids = self._np.asarray([enc.ids], dtype=self._np.int64)
        mask = self._np.asarray([enc.attention_mask], dtype=self._np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        out = dict(zip(self._output_names, self._session.run(None, feed)))
        return out["emotion_logits"][0].tolist(), out["need_logits"][0].tolist()

    def classify(self, text: str) -> AgentSignal:
        emotion_logits, need_logits = self.logits(text)
        pred = postprocess(emotion_logits, need_logits, self.thresholds)
        return assess(text, pred)

    def benchmark(self, samples: Sequence[str], *, repeats: int = 20) -> dict:
        """Warm up, then report p50/mean latency (batch 1) for the notebook/HF Spaces."""
        if not samples:
            raise ValueError("samples must not be empty")
        self.classify(samples[0])  # warm up graph + tokenizer
        latencies: list[float] = []
        for i in range(max(1, repeats)):
            t0 = time.perf_counter()
            self.classify(samples[i % len(samples)])
            latencies.append((time.perf_counter() - t0) * 1000.0)
        latencies.sort()
        return {
            "n": len(latencies),
            "p50_ms": round(latencies[len(latencies) // 2], 1),
            "mean_ms": round(sum(latencies) / len(latencies), 1),
            "p95_ms": round(latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))], 1),
        }


# --------------------------------------------------------------------------------------
# Demo: runs without any model/third-party package
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # Fake logits (EMOTIONS order): anxiety 0.90, burnout 0.75, confusion 0.52,
    # comfort 0.75, reassurance 0.69, rest below threshold.
    emo_logits = [1.1, -1.0, 2.2, -0.5, -1.2, -0.3, 0.1, -2.0]
    need_logits = [1.1, 0.8, -0.4, -1.5]
    pred = postprocess(emo_logits, need_logits)
    print("prediction:", pred, "\n")

    samples = [
        "أنا مدايق من الشغل ومش عارف أعمل إيه",
        "أنا تعبان ومش قادر أكمل",
        "مش هأنتحر، بس تعبان جدًا",
        "مش عايز أعيش",
        "أتمنى أموت وأكون مع المسيح",
        "I don't want to die, I'm just exhausted",
        "أنا مبسوط وممتن النهاردة",
    ]
    for s in samples:
        sig = assess(s, pred)
        print(f"{sig.crisis.level:8s} broad={str(sig.is_broad):5s} | {s}")
        for hit in sig.crisis.hits:
            print(f"    hit: {hit.level} :: {hit.phrase}")
    assert assess("مش عايز أعيش", pred).crisis.level == "critical"
    assert assess("أتمنى أموت وأكون مع المسيح", pred).crisis.level == "none"
    assert assess("I don't want to die, I'm just exhausted", pred).crisis.level == "none"
    assert assess("أنا مبسوط وممتن النهاردة", pred).crisis.level == "none"
    print("\nok")
