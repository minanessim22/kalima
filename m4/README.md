# Kalima M4 — Emotion Classifier (MARBERTv2 → ONNX INT8)

Part of [Kalima](../README.md). This module supplies the emotion/needs signal and the
deterministic crisis guardrail used by the M5 backend.

This is the missing **NB2** of the three-notebook pipeline.

| Milestone | Artifact | Status |
|---|---|---|
| M1 | `schema.sql`, `arabic.py` | done |
| M2 | `002_sources.sql`, `books.py`, `chunking.py`, `ingest_bible.py`, `ingest_sermons.py`, `test_m2.py`, `NB1_Ingestion_and_Whisper.ipynb` | done |
| M3 | `tagging.py`, `embed_index.py`, `test_m3.py`, `NB3_Tagging_and_Embeddings.ipynb` | done |
| **M4** | **`emotions.py`, `train_emotion.py`, `export_onnx.py`, `make_seed_data.py`, `seed_examples.jsonl`, `test_m4.py`, `NB2_Emotion_MARBERT_ONNX.ipynb`** | **this milestone** |
| M5 | FastAPI + LangGraph empathy state machine (HF Spaces) | done — [backend](../backend/README.md) |
| M6 | Android client (Kotlin / Compose) | done — [android](../android/README.md) |

**Why M4 now:** M5's `ClassifyState` node needs a deterministic emotion/needs classifier and a
crisis guardrail. Nothing in M1–M3 produces them, and a keyword list is not production-grade.

## What it delivers

* Multi-label **8 emotions** (`burnout, grief, anxiety, guilt, loneliness, anger, confusion, gratitude`)
  and **4 needs** (`comfort, reassurance, guidance, reflection`) on Egyptian Arabic + MSA.
* `emotions.py` — runtime used by the backend: ONNX INT8 inference (no torch/transformers),
  per-label thresholds, `is_broad` probe decision, and a **model-independent crisis detector** with a
  verbatim `CRISIS_ADDENDUM` (never LLM-generated, never with invented hotline numbers).
* Training data bootstrapped by an LLM into an append-only, resumable JSONL; the 48 hand-written
  examples in `seed_examples.jsonl` are always included.
* ONNX export with fp32 parity check, dynamic INT8 quantization, INT8 drift report, and CPU latency
  benchmark written to `manifest.json`.
* 53 offline unit tests (`test_m4.py`) — crisis routing, threshold math, data contract, seed-generator
  validation/retries/resume, Gemini config, classifier bootstrap errors. No model or network needed.

## File map

| File | Purpose |
|---|---|
| `emotions.py` | Runtime: taxonomy, normalization, crisis rules, thresholds, `EmotionClassifier`, dataset loader |
| `train_emotion.py` | Fine-tune MARBERTv2 (`[CLS]` → emotion head + need head, BCE), tune thresholds, write artifacts |
| `export_onnx.py` | `torch.onnx.export` (seq 128, dynamic batch) → `onnx.checker` → INT8 quantization → parity + latency |
| `make_seed_data.py` | Generate weak-supervision JSONL from any OpenAI-compatible LLM (Gemini default), resumable |
| `seed_examples.jsonl` | 48 hand-written Egyptian/MSA examples, every label covered |
| `test_m4.py` | Offline pytest suite |
| `NB2_Emotion_MARBERT_ONNX.ipynb` | Colab orchestration: data → train → export → runtime smoke test |

## Run order (Colab)

1. Put this folder at `MyDrive/kalima/m4` (keep the existing `m2/` folder — `arabic.py` is imported from it).
2. Open `NB2_Emotion_MARBERT_ONNX.ipynb` with **Open with → Google Colab**, set **T4 GPU**.
3. Colab → key icon → add only `LLM_API_KEY` (Gemini) with **Notebook access** on. The setup cell
   explicitly sets `LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/` and
   `LLM_MODEL=gemini-2.5-flash`; neither needs to be a secret. Not needed if you only smoke-test
   with the bundled seed.
4. Run cells top to bottom:
   * **Setup** mounts Drive and puts `m2` + `m4` on `sys.path`.
   * **Data** generates ~1200 examples (resumable; roughly 48 requests at 8 RPM). Per-minute 429s
     are retried with server-directed backoff. If the daily quota stops generation early, rerun
     the data cell after the reset and confirm the count is near 1200 before training.
   * **Train + export** — keep the cell alive; ~10–25 min on a T4. Artifacts go to
     `MyDrive/kalima/work/emotion_m4/`, the 650 MB fp32 checkpoints stay on `/content`.
   * **Runtime smoke test** loads the INT8 model and asserts the crisis routing.
5. Optional: hand-label ~100 messages as `work/holdout.jsonl`, then add
   `val_data=WORK / 'holdout.jsonl'` to `TrainConfig` and re-run training for an honest score.
6. Next run [NB3](../NB3_Tagging_and_Embeddings.ipynb) with `tagging.py` + `embed_index.py` in
   `MyDrive/kalima/m3/`; NB3 uses `m2/` for the shared `arabic.py` and `books.py`.

### Local check (no GPU, no model)

```powershell
# From the project root. Both paths are needed: root for arabic.py and m4/ for emotions.py.
$env:PYTHONPATH = "$(Get-Location);$(Get-Location)\m4"
python -m pytest m4\test_m4.py -q
python m4\emotions.py              # demo of crisis routing + post-processing
python m4\make_seed_data.py --dry-run
```

## Backend contract (M5)

```python
from emotions import EmotionClassifier, CRISIS_ADDENDUM, CRISIS_LLM_HINT

clf = EmotionClassifier(os.environ["EMOTION_MODEL_DIR"], threads=1, low_memory=True)  # CPU ONNX Runtime
clf.warmup()  # optional: eagerly create the session + run one tiny inference off the event loop
signal = clf.classify(user_text)

if signal.crisis.triggered:          # critical OR elevated
    prompt_hint = CRISIS_LLM_HINT    # keep the reply short, warm, no verse-as-fix
    # ... stream the compassionate reply, then append CRISIS_ADDENDUM verbatim
elif signal.is_broad:                # stub or low confidence
    ...                              # ask ONE gentle clarifying question, no retrieval
else:
    ...                              # hybrid retrieval on signal.top_emotion / needs

# final SSE event: {"type": "metadata", "detected_state": signal.metadata(), "verses": [...], ...}
```

`signal.metadata()` is JSON-safe and already contains `emotions[]`, `needs[]`, `crisis.level`,
`crisis.hits[]`, `is_broad`. Verses/commentaries must still come from the retrieved DB rows only.

Model directory layout consumed by `EmotionClassifier`:

```
emotion_m4/
├── model_int8.onnx        ~163 MB (measured MARBERTv2 INT8 export; low_memory=True in the backend)
├── tokenizer/tokenizer.json
├── thresholds.json        per-label thresholds tuned on validation
├── labels.json            label order baked into the graph
└── manifest.json          parity, latency, checksums
```

## Known limitations (read before shipping)

* **Export path differs from the brief's "via optimum".** `optimum`'s ONNX exporter targets a single
  `ForSequenceClassification` head; this model has two custom heads (emotion + needs), so the export
  uses `torch.onnx.export` + `onnxruntime.quantization.quantize_dynamic`. The delivered artifact is
  the same ONNX INT8 graph, with an explicit fp32 parity check and INT8 drift metric.
* **Weak labels.** LLM-generated labels are noisy. The training report's macro-F1 is computed on the
  same split used to tune thresholds, so it is optimistic. A hand-labeled holdout is required before
  making accuracy claims.
* **Crisis detection is a heuristic.** The phrase lists cover common Egyptian/MSA ideation and
  despair patterns, with negation and religious-hope filters; they are not a clinical instrument.
  A licensed mental-health professional should review `CRISIS_ADDENDUM` and the phrase lists before
  release. False positives are preferred to false negatives.
* **Thresholds** are per-label and tuned on a small validation split; re-tune after adding data.
* **Latency** in `manifest.json` is measured on the training machine (CPU). Re-measure in the target
  Cloud Run / Render container before locking a latency figure. The backend passes `low_memory=True`
  (sequential ORT execution, no activation arena/memory pattern) and calls `warmup()` during its
  background startup task; the first real request therefore avoids session/kernel initialization.
* MARBERTv2 has a large multilingual token vocabulary; the measured INT8 export is ~163 MB. It is
  loaded once per process at background startup (or auto-downloaded from `HF_EMOTION_REPO_ID`).
