---
title: Kalima Pastoral API
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Kalima Backend (M5) — FastAPI + LangGraph

Part of [Kalima](../README.md). This README covers the M5 API and its HF Spaces deployment.

FastAPI + LangGraph backend for **Kalima**. It turns a
user's Egyptian-Arabic / MSA message into a streaming, grounded pastoral reply:

```
POST /api/v1/chat/stream
  message ──► ClassifyState ──► ProbeOrRetrieve ──► StreamPastoralResponse
               (M4 ONNX)        (broad? probe)        (LLM text + verbatim refs)
                                  (crisis? safety)            │
                                  (else hybrid search)        ▼
                                                       SSE: status*/text*/metadata
```

* **ClassifyState** runs the M4 `EmotionClassifier` (ONNX INT8) or a deterministic
  lexicon fallback. Crisis detection is rule based and always on.
* **ProbeOrRetrieve** asks one warm clarifying question for vague input, takes the
  safety path for severe distress, or runs hybrid search (pgvector + Postgres FTS,
  RRF fusion, optional cross-encoder rerank), then joins the commentaries for the
  chosen verses and the timestamped sermon chunks.
* **StreamPastoralResponse** streams the reply through LangGraph's custom stream
  writer, replaces `[[VERSE:id]]` / `[[SERMON:chunk_id]]` placeholders with the
  **exact database text**, appends the fixed crisis addendum when needed, and emits
  the final `metadata` event.

---

## Zero-hallucination contract

| Guarantee | How it is enforced |
|---|---|
| The LLM never receives scripture, commentary or sermon text | The prompt only lists verse ids + canonical references; tested in `tests/test_prompting.py` |
| Scripture shown to users is verbatim | Inline quotes come from `verses.text_diacritized` rows via placeholders; the `metadata.verses[]` cards carry the same rows |
| No invented verse ids | Unknown `[[VERSE:...]]` placeholders are dropped (and reported in `metadata.meta.dropped_placeholders`) |
| Commentaries are attributed | Deterministic `commentaries JOIN fathers` on the matched `verse_id`; the father name comes from the DB |
| Sermons keep their timestamps | `sermon_chunks.start_sec`/`end_sec` + `sermons.audio_url` only; the client can `seekTo(start_sec * 1000)` |
| Crisis copy is never generated | `CRISIS_ADDENDUM` is a server-side constant appended after the model's reply |
| No diagnosis / no promises | System prompt forbids them; the same rules are unit-tested in `tests/test_prompting.py` |

> Honest caveat: a language model can still quote something from its pretraining
> memory inside its own prose. The prompt forbids it, and the **client contract is
> to render scripture only from `metadata.verses[]`** (never from the free text).
> If you need a hard output filter, add it in `app/graph/agent.py` before `emit()`.

---

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/chat/stream` | SSE pastoral reply (main endpoint) |
| `GET` | `/api/v1/verses/{verse_id}` | One verse + all father commentaries (Bible reader) |
| `GET` | `/api/v1/sermons?emotion=&topic=&limit=` | Sermon browser filtered by M3 tags |
| `GET` | `/healthz` | Liveness + feature status (`?deep=1` also pings the DB) |
| `GET` | `/docs` | OpenAPI/Swagger UI |

### `POST /api/v1/chat/stream`

```http
POST /api/v1/chat/stream
Content-Type: application/json
X-API-Key: <optional, only if API_KEY is set>

{"message": "أنا مدايق من الشغل ومش عارف أعمل إيه", "session_id": "demo-1"}
```

`session_id` is optional (`[A-Za-z0-9_-]{1,64}`). If omitted the server generates one
and returns it in the first `status` event. `message` must be 1–2000 characters.

The response is `text/event-stream`. Every frame is a JSON object on a `data:` line
(heartbeat comments `: ping` may appear; ignore lines starting with `:`):

```text
data: {"type":"status","stage":"thinking","session_id":"demo-1"}

data: {"type":"status","stage":"retrieving"}

data: {"type":"text","delta":"أنا سامعك، واللي بتحس بيه مش صغير. "}

data: {"type":"metadata","decision":"retrieve","state":{...},"verses":[...],"sermons":[...],"safety":{...},"meta":{...}}
```

Event types:

| `type` | Meaning |
|---|---|
| `status` | `thinking` (after input validation) / `retrieving` (before DB search) |
| `text` | A delta of the pastoral reply; append in order |
| `metadata` | **Always last on success.** Structured grounding payload |
| `error` | Terminal failure (`code`, `message_ar`, `retryable`) — no metadata follows |

`metadata` shape (abridged):

```json
{
  "type": "metadata",
  "decision": "retrieve",
  "state": {
    "emotions": [{"label": "burnout", "prob": 0.87}],
    "needs": [{"label": "comfort", "prob": 0.74}],
    "primary_emotion": "burnout",
    "crisis": {"level": "none", "hits": []},
    "is_broad": false,
    "source": "model"
  },
  "verses": [{
    "id": "MAT-11-28", "book_code": "MAT", "book_name_ar": "متى",
    "chapter": 11, "verse_num": 28,
    "text_diacritized": "تَعَالَوْا إِلَيَّ ...",
    "score": 0.031,
    "commentaries": [{"father": "أبونا تادرس يعقوب ملطي", "source_book": "تفسير متى", "content": "..."}]
  }],
  "sermons": [{
    "chunk_id": 123, "sermon_id": 4, "title": "...", "speaker": "أبونا بولس جورج",
    "audio_url": "https://pub-xxxx.r2.dev/sermons/....opus",
    "start_sec": 754.0, "end_sec": 844.0,
    "transcript_excerpt": "...", "emotion_tags": ["burnout"], "topic_tags": ["hope"],
    "score": 0.024
  }],
  "safety": {"crisis_level": "none", "addendum_applied": false, "addendum": null},
  "meta": {
    "request_id": "...", "session_id": "demo-1", "model": "gemini-2.5-flash",
    "emotion_source": "model", "degraded": false, "degraded_reasons": [],
    "dropped_placeholders": [],
    "timings": {"classify_ms": 14.2, "retrieve_ms": 210.5, "first_token_ms": 431.0, "total_ms": 2210.0}
  }
}
```

Behaviour by branch:

* `decision = "probe"` — vague input; one clarifying question, **no** verses.
* `decision = "retrieve"` — grounded reply + verse/sermon cards.
* `decision = "crisis"` — no retrieval; compassionate reply, the deterministic
  `CRISIS_ADDENDUM` is appended to the text and mirrored in `safety.addendum`.

Errors before streaming starts use normal JSON (`401/422/429/503`); errors during
streaming arrive as a terminal `{"type":"error"}` frame.

---

## Configuration

All settings are environment variables (`.env` locally, **Space secrets** on HF).

| Variable | Default | Required | Notes |
|---|---|---|---|
| `DATABASE_URL` | — | yes | Supabase **session pooler** URI, port `5432`, user `postgres.<ref>` |
| `LLM_API_KEY` | — | for neural replies | Gemini AI Studio key (free tier) or any compatible provider |
| `LLM_BASE_URL` | Gemini OpenAI-compat URL | no | e.g. OpenRouter / DashScope / self-hosted Unsloth server |
| `LLM_MODEL` | `gemini-2.5-flash` | no | Switch providers without code changes |
| `EMOTION_MODEL_DIR` | `emotion_model` | no | Folder produced by NB2 (M4). Missing ⇒ heuristic fallback |
| `API_KEY` | — | no | If set, every `/api/v1/*` call needs `X-API-Key` |
| `RERANK_ENABLED` | `false` | no | Cross-encoder rerank; adds ~2.3 GB RAM + latency |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | no | |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | no | Must stay bge-m3: the DB stores 1024-dim bge-m3 `halfvec`s |
| `EMBEDDING_MAX_SEQ_LEN` | `256` | no | Query-side cap; keeps CPU work bounded |
| `TORCH_THREADS` | `2` | no | Match the 2 vCPU free tier |
| `RATE_LIMIT_CHAT_PER_MIN` | `20` | no | Per client IP; `0` disables |
| `CHAT_TIMEOUT_SEC` | `75` | no | Whole graph timeout |
| `LLM_MAX_TOKENS` | `420` | no | Pastoral replies are intentionally short |
| `LOG_LEVEL` | `INFO` | no | User messages are never logged |
| `WARMUP_ON_START` | `true` | no | Background-load the emotion + embedding models |

Full list and defaults: `app/config.py`. A template lives in `.env.example`.

---

## Run locally

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
Copy-Item .env.example .env   # fill DATABASE_URL / LLM_API_KEY
uvicorn app.main:app --reload --port 8000
```

Without `DATABASE_URL` the API still boots: retrieval degrades, replies come from
the deterministic responder, `/healthz` reports `degraded`.

### Tests (no DB, no model, no network)

```powershell
cd backend
pytest -q
```

60 offline tests cover: placeholder streaming/substitution, prompt
zero-hallucination invariants, emotion-service fallbacks, RRF retrieval & commentary
join, all three graph branches, LLM failure fallback, session memory, SSE contract,
API key auth, rate limiting, validation, verse/sermon endpoints and settings.

---

## Deploy to Hugging Face Spaces (Docker, free CPU)

### 0. Prerequisites

* Supabase project loaded (M1 schema, M2 sermons, M3 tags + **embeddings**).
* `emotion_model/` from **NB2** (`work/emotion_m4/`) ready to upload.
* HF account + write token: **Settings → Access Tokens → New token (write)**.
* (Recommended) a strong random `API_KEY`.

### 1. Create the Space

1. <https://huggingface.co/new-space>
2. Name it, choose **Docker** as SDK, template **Blank**, hardware **CPU basic
   (free, 2 vCPU / 16 GB)**, visibility **Public** (or Private).
3. The Space repo URL is `https://huggingface.co/spaces/<user>/<space>`.

### 2. Upload the code

**Option A — web UI (simplest):** open the Space → **Files** → **Add file** →
**Upload files**, then upload everything inside `backend/` (preserve folders:
`app/`, `vendor/`, `emotion_model/`, `Dockerfile`, `requirements.txt`,
`.dockerignore`). Upload the 45 MB `emotion_model/model_int8.onnx` in the same
operation; the UI stores it with LFS automatically.

**Option B — git (repeatable):**

```bash
git clone https://huggingface.co/spaces/<user>/<space>
cd <space>

# copy the backend files into this folder, then:
git lfs install
git lfs track "emotion_model/*.onnx"
cp -r /path/to/backend/app ./
cp -r /path/to/backend/vendor ./
cp -r /path/to/backend/emotion_model ./
cp /path/to/backend/Dockerfile /path/to/backend/requirements.txt /path/to/backend/.dockerignore ./
cp /path/to/backend/README.md ./

git add .gitattributes app vendor emotion_model Dockerfile requirements.txt .dockerignore README.md
git commit -m "M5: FastAPI + LangGraph pastoral API"
git push
```

Never commit `.env` — secrets belong in the Space settings (next step).

### 3. Set secrets

Space → **Settings** → **Variables and secrets**:

| Type | Name | Value |
|---|---|---|
| Secret | `DATABASE_URL` | session-pooler URI (`...pooler.supabase.com:5432/postgres`) |
| Secret | `LLM_API_KEY` | Gemini key |
| Secret | `API_KEY` | optional shared secret for clients |
| Variable | `LLM_MODEL` | `gemini-2.5-flash` (or your Qwen model id) |
| Variable | `LLM_BASE_URL` | only for non-Gemini providers |
| Variable | `RERANK_ENABLED` | `false` (turn on only if latency allows) |

Saving secrets restarts the Space automatically.

### 4. Watch the build

Space → **Logs**. The first build takes roughly **10–25 minutes**: the image
installs CPU torch and pre-downloads `BAAI/bge-m3` (~2.3 GB). Later restarts reuse
the image and only load the weights into RAM (~30–60 s, background warm-up).

### 5. Verify

```bash
curl -s https://<user>-<space>.hf.space/healthz | python -m json.tool
```

Expected after warm-up:

* `features.emotion.status = "ok"` (else `degraded` → model folder missing)
* `features.llm.status = "ok"` (else `degraded` → no `LLM_API_KEY`)
* `features.embeddings.status = "ok"` (else wait, or FTS-only fallback)
* `features.database.status = "ok"` if `DATABASE_URL` is set

### 6. Test the chat stream

**bash / macOS / Linux / Git Bash:**

```bash
curl -N -X POST "https://<user>-<space>.hf.space/api/v1/chat/stream" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"message":"أنا مدايق من الشغل ومش عارف أعمل إيه","session_id":"demo-1"}'
```

**Windows PowerShell** (use `curl.exe`, not the `curl` alias):

```powershell
curl.exe -N -X POST "https://<user>-<space>.hf.space/api/v1/chat/stream" `
  -H "Content-Type: application/json" `
  -H "X-API-Key: $env:API_KEY" `
  -d '{\"message\":\"أنا مدايق من الشغل ومش عارف أعمل إيه\",\"session_id\":\"demo-1\"}'
```

Check:

1. Frames arrive incrementally (`-N` disables buffering) — status → text deltas → metadata.
2. The last frame is `"type":"metadata"`; `verses[0].text_diacritized` matches the
   Supabase `verses` row, commentaries carry a father name, sermons carry `start_sec`.
3. Crisis path: send `{"message":"مش عايز أعيش"}` → `decision:"crisis"`, the reply
   text ends with the safety addendum, `safety.addendum_applied = true`.

**Python client:**

```python
import httpx

with httpx.stream(
    "POST",
    "https://<user>-<space>.hf.space/api/v1/chat/stream",
    json={"message": "أنا مدايق من الشغل", "session_id": "demo-1"},
    headers={"X-API-Key": API_KEY},
    timeout=90,
) as response:
    for line in response.iter_lines():
        if line.startswith("data: "):
            print(line[6:])
```

### 7. Android integration notes

* Use OkHttp **POST** with `Accept: text/event-stream` and read the body line by line;
  Retrofit/EventSource is GET-only, so a plain `OkHttpClient` streaming call is the
  right primitive.
* Append `text` deltas to the chat bubble as they arrive.
* On `metadata`, render the verse cards (with commentary tabs) and sermon cards;
  `audio_url` + `start_sec` feed `ExoPlayer.seekTo((start_sec * 1000).toLong())`.
* Respect `safety.crisis_level` — show the addendum persistently, never as a dismissible toast.
* `meta.degraded = true` means the server fell back (no LLM or no DB); show a subtle banner.

### 8. Update and operate

* `git push` (or web upload) triggers a rebuild; secrets changes restart the Space.
* Free Spaces **sleep after ~48 h of inactivity**; the next request wakes the
  container (cold start ~1–2 min while weights load). Session memory resets on
  restart/redeploy by design (documented limitation).
* Logs are available under the Space **Logs** tab. User message text is never logged;
  each request has an `X-Request-ID` you can correlate.

---

## Performance on HF Spaces free CPU

| Component | RAM | Notes |
|---|---|---|
| `bge-m3` fp32 | ~2.3 GB | pre-baked into the image; loaded once (warm-up) |
| PyTorch CPU runtime | ~0.4–0.6 GB | `TORCH_THREADS=2` |
| MARBERTv2 ONNX INT8 | ~45 MB | M4 artifact |
| FastAPI + uvicorn | ~150 MB | single worker |
| **Total** | **~3.2 GB / 16 GB** | leaves headroom for the OS and bursts |
| `bge-reranker-v2-m3` | +2.3 GB | **off** by default; enable only if retrieval quality needs it |

Expected order of magnitude (free CPU): classify 10–30 ms, query embedding
100–400 ms, DB retrieval 50–200 ms, first LLM token 0.5–3 s depending on provider.

To trade quality for speed: keep `RERANK_ENABLED=false`, lower `TOP_VERSES`, or set
`EMBEDDINGS_ENABLED=false` (FTS-only, no 2.3 GB model — useful for a demo Space).

---

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `401 unauthorized` | `API_KEY` is set; send a matching `X-API-Key` header |
| `429 rate_limited` | Too many chat calls per minute; raise `RATE_LIMIT_CHAT_PER_MIN` or wait |
| `/healthz` `database.status = "degraded"` | `DATABASE_URL` missing, wrong password, or Direct connection. Use the **Session pooler** (port 5432) |
| `decision=retrieve` but no verses, `degraded_reasons` has `retrieval_failed` | DB unreachable from the Space, or `embeddings` column empty (M3 not run) |
| `features.emotion.status = "degraded"` | `emotion_model/` not uploaded, or `EMOTION_MODEL_DIR` wrong. The API still works with the lexicon fallback |
| `features.llm.status = "degraded"` | `LLM_API_KEY` missing → deterministic responder (no neural text) |
| First chat answer takes ~2 min | Space was asleep; container + model warm-up. Subsequent requests are fast |
| SSE frames arrive all at once | A proxy is buffering. We send `X-Accel-Buffering: no` and `Cache-Control: no-cache`; use `curl -N` / OkHttp streaming |
| Build fails downloading torch | Keep the CPU-only index line in the Dockerfile; do not add `--extra-index-url` CUDA wheels |
| Build runs out of time/disk | Set `ARG PRELOAD_EMBEDDER=0` in the Dockerfile (model downloads lazily on first request instead) |
| Space OOM | Keep one uvicorn worker, `RERANK_ENABLED=false`, `TORCH_THREADS=2` |

---

## Project layout

```
backend/
├── app/
│   ├── main.py                 # app factory, middleware, lifespan
│   ├── config.py               # pydantic-settings
│   ├── models.py               # API + metadata models
│   ├── dependencies.py         # services, API key, rate limit
│   ├── orchestrator.py         # session memory + graph -> SSE events
│   ├── graph/                  # LangGraph state + 3 nodes
│   ├── services/               # emotions, retrieval, repository, embedder,
│   │                           #   reranker, llm, prompting, placeholders, sessions
│   └── api/                    # chat (SSE), verses, sermons, health
├── vendor/                     # verbatim copies of M1 arabic.py + M4 emotions.py
├── tests/                      # 60 offline tests (no DB / model / network)
├── emotion_model/              # M4 artifacts (you upload these; ~45 MB)
├── Dockerfile
├── requirements.txt
├── .env.example
└── README.md
```

> **Vendor sync:** `vendor/arabic.py` and `vendor/emotions.py` are byte copies of the
> project's M1 `arabic.py` and M4 `emotions.py`. When M4 changes, copy them again so the
> Space runs the same normalization, taxonomy, thresholds and crisis rules as training.

---

## What M5 deliberately does not do yet

* The M6 client is implemented in [android/README.md](../android/README.md); this README
  covers the API only. Push notifications are not implemented.
* Session memory is process-local TTL (no Redis/Postgres); restarts clear it.
* No output-side scripture-leak filter; the client contract is to render scripture
  only from `metadata.verses[]`.
* Commentaries are returned for the retrieved verses only; no commentary-specific
  embedding search yet.
* No streaming of the LLM's reasoning/tool calls; only pastoral text + metadata.

Android client: [android/README.md](../android/README.md) — SSE chat, Bible reader with
multi-father commentary tabs, mood/topic sermon browser, Room read-through cache, and
Media3 playback that seeks to `start_sec`.
