# Kalima Backend (M5) — Lightweight FastAPI + LangGraph for Cloud Run / Render

Part of [Kalima](../README.md). This README covers the API, the lightweight runtime and exact Cloud Run / Render deployment steps.

FastAPI + LangGraph backend for **Kalima**. It turns an Egyptian-Arabic / MSA message into a streaming, grounded pastoral reply:

```text
POST /api/v1/chat/stream
  message ──► ClassifyState ──► ProbeOrRetrieve ──► StreamPastoralResponse
               (M4 ONNX)        (broad? probe)        (LLM text + verbatim refs)
                                  (crisis? safety)            │
                                  (else hybrid search)        ▼
                                                       SSE: status*/text*/metadata
```

* **ClassifyState** runs the M4 `EmotionClassifier` (ONNX INT8) or a deterministic lexicon fallback. Crisis detection is rule based and always on.
* **ProbeOrRetrieve** asks one warm clarifying question for vague input, takes the safety path for severe distress, or runs hybrid search: **Jina `jina-embeddings-v3` query vector + PostgreSQL FTS**, fused with RRF. It then joins commentaries for chosen verses and timestamped sermon chunks.
* **StreamPastoralResponse** streams through LangGraph, replaces `[[VERSE:id]]` / `[[SERMON:chunk_id]]` placeholders with the exact database text, appends the fixed crisis addendum when needed, and emits the final `metadata` event.

## Lightweight runtime — no local embeddings, no torch

| Component | Runtime |
|---|---|
| Query embedding | Async `httpx` POST to Jina `https://api.jina.ai/v1/embeddings`, body `{model: jina-embeddings-v3, task: retrieval.query, dimensions: 1024, normalized: true, input: [query]}`, authenticated by `Authorization: Bearer <JINA_API_KEY>` |
| Fallback retrieval | If Jina times out / returns 4xx/5xx / bad payload or `JINA_API_KEY` is missing, skip the vector search and use PostgreSQL FTS automatically (`meta.degraded=true`, reason `embedding_unavailable`). If the verse vector SQL itself times out or fails (for example before HNSW indexes are rebuilt), it also degrades to FTS-only with reason `vector_search_failed` instead of dropping the whole retrieval. Both fallbacks broaden the FTS query to content words joined with OR so a full natural-language message still retrieves results. |
| Emotion classifier | ONNX Runtime INT8, local `emotion_model/` or auto-downloaded from a Hugging Face Model Repo |
| Not installed | PyTorch, `sentence-transformers`, any local embedding weights, local cross-encoder reranker |
| Server | Single uvicorn worker, `--port ${PORT:-8080}`, one background warm-up task (eager ONNX session + tiny warm inference, low-memory sequential ORT options, no activation arena) |

**The vector index must be migrated once to Jina.** The 31,102 verse rows and 29 sermon chunks contain 1024-dim vectors from an earlier provider (bge-m3 or Gemini). Jina queries must not be compared with those vectors: run the updated NB3 embedding section to overwrite all 29 chunks first, then all 31,102 verses, with `jina-embeddings-v3` (`task=retrieval.passage`, 1024-d) and rebuild both HNSW indexes. The `halfvec(1024)` columns and indexes are unchanged. Until that re-index completes, set `EMBEDDINGS_ENABLED=false` on Render/Cloud Run so the API uses PostgreSQL FTS only.

See [Re-indexing with Jina](#re-indexing-with-jina) below for the exact runbook and checkpoint details.

### Local footprint check (Windows dev host, not Cloud Run)

Measured with a clean venv containing only this `requirements.txt` (+ pytest), Python 3.14.7, and the real ~163 MB NB2 `model_int8.onnx`:

* first `/healthz` response: **~1.15–1.21 s** from process start; the eager ONNX warm-up finished about **0.9–1.0 s** later in the background;
* working set: **~280–286 MB** after the session was fully warmed, **~317–330 MB after the first inference**, peak **~346–351 MB** during that first inference;
* before the emotion model loaded, the uvicorn process was ~60 MB. With the previous local bge-m3 + torch stack the README estimated ~3.2 GB.

These are Windows working-set numbers, not a Linux container measurement. The Docker image was not built on this machine (no Docker installed), and Cloud Run/Render cold-start latency also includes platform scheduling. `--memory 512Mi` is specified in the Cloud Run guide for headroom; profile the actual Linux image under load if you need a hard <300 MB guarantee. The design removes the multi-gigabyte embedding model and keeps only ONNX INT8 + lightweight Python services in the container.

### Jina embedder contract

```text
POST https://api.jina.ai/v1/embeddings
Authorization: Bearer <JINA_API_KEY>
Content-Type: application/json

{
  "model": "jina-embeddings-v3",
  "task": "retrieval.query",
  "dimensions": 1024,
  "normalized": true,
  "input": ["<normalized Arabic query>"]
}
```

* `JINA_API_KEY` is a Jina AI key used **only** for embeddings. `LLM_API_KEY` remains the Gemini key used **only** for chat. Neither key is shared with the other provider, and neither is logged.
* The response is OpenAI-style: `data[0]["embedding"]` contains the vector. The parser requires exactly 1024 finite values and **L2-normalizes** as a safety check even though `normalized=true` was requested.
* Document vectors from NB3 use `task="retrieval.passage"`; backend queries use `task="retrieval.query"` with the same model and dimensions. Do not mix embedding models in the same column.
* Jina's free tier includes a 10M-token allowance with 100 RPM / 100,000 TPM limits. The re-index client defaults to 15 RPM and 90,000 TPM (rolling 60 s budget) for headroom; live queries are tiny compared with the indexed corpus.
* Successful vectors are cached in a small in-memory LRU (256 queries). After a failure the embedder enters a 30 s cooldown by default, so each chat does not wait for the same timeout again.
* `/healthz` reports `provider: jina`, `model: jina-embeddings-v3`, `dim: 1024`, `task: retrieval.query`, `state: ready|error|disabled` and the Jina endpoint. The key is never logged or included in health output.

### Re-indexing with Jina

1. Upload the current `embed_index.py`, `tagging.py` and `NB3_Tagging_and_Embeddings.ipynb` to `MyDrive/kalima/m3/` (canonical `arabic.py`/`books.py` stay in `m2/`). Put the updated `embed_index.py` on Drive; GitHub changes do not update Drive automatically.
2. On Render, set `EMBEDDINGS_ENABLED=false` and wait for the restart while re-indexing (or simply do not send chat requests). This keeps FTS-only answers instead of comparing Jina queries to old bge-m3/Gemini vectors. Add the separate **`JINA_API_KEY`** env secret (do not reuse `LLM_API_KEY`).
3. Open NB3 in a **CPU** Colab runtime (no GPU needed), add `DATABASE_URL`, `LLM_API_KEY` (Gemini tagging only) and `JINA_API_KEY` (embeddings only) as Colab Secrets with notebook access. The setup now defaults tagging to `gemini-3.1-flash-lite`. The install is only `openai`, `httpx`, `psycopg[binary]` — no torch/sentence-transformers/transformers and no model download.
4. Run the embedding cell. It calls Jina `/v1/embeddings` with up to 100 inputs per request, `task=retrieval.passage`, `dimensions=1024`, `normalized=true`. It embeds **`sermon_chunks` first (29 rows → 1 request)**, then **`verses` (31,102 rows → 312 requests)** — about 313 requests total. Defaults are conservative for Jina's free tier (100 RPM / 100,000 TPM): `rpm=15`, `tpm=90_000`, `batch_size=100`. Both rolling RPM and token-budget pacing are enforced; 429 `Retry-After` + jitter and transient backoff are handled automatically.
5. Progress is written to `MyDrive/kalima/work/embedding_checkpoint.jsonl` only after each DB batch commits. A quota stop (`EmbeddingQuotaExhausted`) or network failure leaves completed batches safe; rerun the same cell after reset. The checkpoint stores model, dimensions, table, id and SHA-256 of text. Old bge-m3/Gemini entries are ignored automatically because their model/dimensions do not match Jina; completed Jina rows are skipped, including after a Colab disconnect. The selection deliberately includes every existing vector; it is not `where embedding is null`.
6. When the cell reports all rows complete, run the HNSW rebuild cell (sets `maintenance_work_mem='64MB'` and `max_parallel_maintenance_workers=0` for Supabase Free) and the Jina smoke-test cell. Then set `EMBEDDINGS_ENABLED=true` on Render and restart/redeploy.

Before switching back on, verify the migration (read-only):

```sql
select count(*) from verses where embedding is not null;                                  -- 31102
select count(*) from sermon_chunks where embedding is not null;                           -- 29
```

Those `not null` counts only prove rows have a vector, not which model produced it. The checkpoint is a file on Google Drive, not in Postgres: inspect `work/embedding_checkpoint.jsonl` or the embedding cell's returned stats. A completed run has 31,131 unique matching checkpoint entries (31,102 verse + 29 chunk rows) for `model=jina-embeddings-v3`, `dimensions=1024`. Re-running the embedding cell after completion makes zero Jina embedding requests; the smoke-test cell confirms query-to-document retrieval works.

## Zero-hallucination contract

| Guarantee | How it is enforced |
|---|---|
| The LLM never receives scripture, commentary or sermon text | The prompt only lists verse ids + canonical references; tested in `tests/test_prompting.py` |
| Scripture shown to users is verbatim | Inline quotes come from `verses.text_diacritized` rows via placeholders; `metadata.verses[]` carries the same rows |
| No invented verse ids | Unknown `[[VERSE:...]]` placeholders are dropped and reported in `metadata.meta.dropped_placeholders` |
| Commentaries are attributed | Deterministic `commentaries JOIN fathers` on the matched `verse_id`; the father name comes from the DB |
| Sermons keep their timestamps | `sermon_chunks.start_sec` / `end_sec` + `sermons.audio_url` only; the client seeks to `start_sec * 1000` |
| Crisis copy is never generated | `CRISIS_ADDENDUM` is a server-side constant appended after the model reply |
| No diagnosis / no promises | System prompt forbids them; unit-tested in `tests/test_prompting.py` |

> Honest caveat: a language model can still quote something from pretraining memory inside its own prose. The prompt forbids it, and the client contract is to render scripture only from `metadata.verses[]`.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/chat/stream` | SSE pastoral reply (main endpoint) |
| `GET` | `/api/v1/verses/{verse_id}` | One verse + all father commentaries (Bible reader) |
| `GET` | `/api/v1/sermons?emotion=&topic=&limit=` | Sermon browser filtered by M3 tags |
| `GET` | `/healthz` | Liveness + feature status (`?deep=1` also pings the DB) |
| `GET` | `/docs` | OpenAPI / Swagger UI |

### `POST /api/v1/chat/stream`

```http
POST /api/v1/chat/stream
Content-Type: application/json
X-API-Key: <optional, only if API_KEY is set>

{"message": "أنا مدايق من الشغل ومش عارف أعمل إيه", "session_id": "demo-1"}
```

`session_id` is optional (`[A-Za-z0-9_-]{1,64}`). `message` must be 1–2000 characters. The response is `text/event-stream`; frames are JSON objects on `data:` lines (`: ping` heartbeats may appear):

```text
data: {"type":"status","stage":"thinking","session_id":"demo-1"}

data: {"type":"status","stage":"retrieving"}

data: {"type":"text","delta":"أنا سامعك، واللي بتحس بيه مش صغير. "}

data: {"type":"metadata","decision":"retrieve","state":{...},"verses":[...],"sermons":[...],"safety":{...},"meta":{...}}
```

| `type` | Meaning |
|---|---|
| `status` | `thinking` (after validation) / `retrieving` (before search) |
| `text` | A delta of the reply; append in order |
| `metadata` | Always last on success; structured grounding payload |
| `error` | Terminal failure (`code`, `message_ar`, `retryable`); no metadata follows |

Abridged `metadata`:

```json
{
  "type": "metadata",
  "decision": "retrieve",
  "state": {"emotions": [{"label": "burnout", "prob": 0.87}], "needs": [{"label": "comfort", "prob": 0.74}], "primary_emotion": "burnout", "crisis": {"level": "none", "hits": []}, "is_broad": false, "source": "model"},
  "verses": [{"id": "MAT-11-28", "book_code": "MAT", "book_name_ar": "متى", "chapter": 11, "verse_num": 28, "text_diacritized": "تَعَالَوْا إِلَيَّ ...", "score": 0.031, "commentaries": [{"father": "...", "source_book": "...", "content": "..."}]}],
  "sermons": [{"chunk_id": 123, "sermon_id": 4, "title": "...", "speaker": "...", "audio_url": "https://...opus", "start_sec": 754.0, "end_sec": 844.0, "transcript_excerpt": "...", "emotion_tags": ["burnout"], "topic_tags": ["hope"], "score": 0.024}],
  "safety": {"crisis_level": "none", "addendum_applied": false, "addendum": null},
  "meta": {
    "request_id": "...", "session_id": "demo-1", "model": "gemini-3.1-flash-lite",
    "emotion_source": "model", "degraded": false, "degraded_reasons": [], "dropped_placeholders": [],
    "timings": {"classify_ms": 14.2, "retrieve_ms": 210.5, "first_token_ms": 431.0, "total_ms": 2210.0}
  }
}
```

* `decision="probe"` — vague input; one clarifying question, no verses.
* `decision="retrieve"` — grounded reply + verse/sermon cards.
* `decision="crisis"` — no retrieval; compassionate reply + deterministic addendum mirrored in `safety.addendum`.
* If remote embeddings fail, `meta.degraded_reasons` includes `embedding_unavailable`; the response still contains FTS matches.

Errors before streaming use JSON (`401/422/429/503`); errors during streaming are a terminal `{"type":"error"}` frame.

## Configuration

All settings are environment variables. Template: [`.env.example`](.env.example).

| Variable | Default | Notes |
|---|---|---|
| `DATABASE_URL` | — | **Required** Supabase session-pooler URI, port `5432`, user `postgres.<ref>` |
| `LLM_API_KEY` | — | Gemini AI Studio key for the chat LLM only (tagging in NB3 too) |
| `LLM_BASE_URL` | Gemini OpenAI-compatible URL | e.g. `https://generativelanguage.googleapis.com/v1beta/openai/` |
| `LLM_MODEL` | `gemini-3.1-flash-lite` | Change for another compatible model |
| `JINA_API_KEY` | — | Jina AI key used **only** for `jina-embeddings-v3` query embeddings; never share with `LLM_API_KEY` |
| `HF_TOKEN` | — | Optional now: only for downloading a **private** HF emotion Model Repo (not used for embeddings) |
| `EMBEDDING_MODEL` | `jina-embeddings-v3` | Must match the model used to build the stored vectors |
| `EMBEDDING_DIMENSIONS` | `1024` | Jina output dimension matching `halfvec(1024)` |
| `JINA_API_URL` | `https://api.jina.ai/v1/embeddings` | Jina embeddings endpoint |
| `EMBEDDINGS_ENABLED` | `true` | Set `false` for FTS-only operation |
| `EMBED_TIMEOUT_SEC` | `8` | Per-request Jina timeout; timeout immediately triggers FTS fallback |
| `EMBED_COOLDOWN_SEC` | `30` | After a remote embed failure, skip HTTP for this long |
| `EMOTION_MODEL_DIR` | `emotion_model` | Folder with NB2 artifacts; downloaded into this dir if missing |
| `HF_EMOTION_REPO_ID` | empty | HF Model Repo (e.g. `<user>/kalima-emotion`) for auto-download |
| `HF_EMOTION_REVISION` | `main` | Branch/tag/commit for model artifacts |
| `HF_EMOTION_TIMEOUT_SEC` | `180` | Download timeout |
| `EMOTION_THREADS` | `1` | ONNX Runtime threads (single vCPU; sequential, no activation arena) |
| `API_KEY` | — | If set, `/api/v1/*` needs `X-API-Key` |
| `RATE_LIMIT_CHAT_PER_MIN` | `20` | Per client IP; `0` disables |
| `CHAT_TIMEOUT_SEC` | `75` | Whole graph timeout |
| `LLM_MAX_TOKENS` | `420` | Short pastoral replies |
| `LOG_LEVEL` | `INFO` | User messages are never logged |
| `WARMUP_ON_START` | `true` | Background-classify readiness: start emotion provisioning/load; does not block port binding |
| `RERANK_ENABLED` | `true` | Master switch for the remote Jina reranker (no local model) |
| `RERANK_MODEL` | `jina-reranker-v2-base-multilingual` | Jina reranker model |
| `RERANK_URL` | `https://api.jina.ai/v1/rerank` | Jina reranker endpoint |
| `RERANK_TIMEOUT_SEC` | `6` | Per-call rerank timeout; on failure RRF order is kept |
| `RERANK_TOP_K` | `20` | Candidate pool re-ranked before truncating to `TOP_VERSES` |

Full definitions: `app/config.py`.

## Emotion model auto-provisioning

On startup the background warm-up calls `EmotionModelProvisioner.ensure_available()` before loading the ONNX classifier. If any required file is missing locally and `HF_EMOTION_REPO_ID` is set, it downloads into `EMOTION_MODEL_DIR` from:

```text
https://huggingface.co/<HF_EMOTION_REPO_ID>/resolve/<HF_EMOTION_REVISION>/<path>
```

Expected files at the **root of the HF Model Repo**:

```text
emotion_model/
├── model_int8.onnx
├── tokenizer/tokenizer.json
├── thresholds.json
└── labels.json
```

* Existing local files are left alone and no network call is made when all four exist.
* Downloads stream to `.part` files and are atomically renamed; interrupted cold starts do not leave truncated valid-looking artifacts.
* A public Model Repo needs no token. For a private repo set `HF_TOKEN` with read access; the same token is reused.
* If both local artifacts and a valid repo are unavailable, `/healthz` reports emotion `degraded` with the reason and chat keeps working using the crisis-safe heuristic fallback.

Create the model repo once (web UI) and upload the **contents of `MyDrive/kalima/work/emotion_m4/`** as its root. Or with the Hugging Face CLI (separate from backend requirements):

```powershell
pip install -U "huggingface_hub[cli]"
hf auth login
hf upload <your-hf-username>/kalima-emotion "<path-to-work\emotion_m4>" --repo-type model
```

## Run locally

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt          # no torch, no sentence-transformers
Copy-Item .env.example .env              # set DATABASE_URL, LLM_API_KEY (Gemini chat), JINA_API_KEY (embeddings)
# optional: set HF_EMOTION_REPO_ID in .env; if private also HF_TOKEN; otherwise put artifacts in .\emotion_model
uvicorn app.main:app --reload --port 8000
```

Without `DATABASE_URL` the API still boots with degraded retrieval. Without `JINA_API_KEY` embeddings are unavailable and retrieval runs FTS-only; without `LLM_API_KEY` there is no neural chat. Without the emotion artifacts it uses the heuristic fallback; `/healthz` makes each degradation visible.

### Tests (offline: no DB, model, or network)

```powershell
cd backend
pytest -q
```

**113 offline tests** cover placeholder streaming/substitution, zero-hallucination prompt invariants, emotion-service fallbacks and artifact provisioning, Jina embedder request/OpenAI-style parsing/normalization/error/caching behavior, separate Jina/Gemini key handling, stale env handling, RRF retrieval and commentary joins, FTS fallback when the embedder times out or raises, when `JINA_API_KEY` is missing, or when the vector SQL times out before HNSW is rebuilt, off-topic short-circuiting, Classical Arabic query expansion, the remote Jina reranker + graceful fallback, commentary-aware reranker/LLM context, nullable audio + timestamped YouTube URLs, cited-first reference ordering, crisis single-card deduplication, graph branches, LLM failure fallback, session memory, SSE contract, API key auth, rate limiting, validation, verse/sermon endpoints and settings. HTTP tests use `httpx.MockTransport`; no live Jina/Gemini call is made.

## Deploy to Google Cloud Run

Prerequisites: a Google Cloud project with billing enabled, `gcloud` (Cloud Shell is easiest), the Supabase data already indexed, and a Hugging Face Model Repo containing the NB2 artifacts (above). Run these commands from Cloud Shell in bash. Replace region `<REGION>` (for example `europe-west1`) and the HF repo id with your values.

### 1. Clone and enable services

```bash
git clone https://github.com/minanessim22/kalima.git
cd kalima/backend
gcloud config set project <PROJECT_ID>
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
```

### 2. Store the required secrets in Secret Manager

`read -s` keeps values out of shell history. If a secret already exists, update it with `gcloud secrets versions add <name> --data-file=-` instead of `create`.

```bash
read -rsp "Supabase session-pooler URL: " DATABASE_URL; echo
printf '%s' "$DATABASE_URL" | gcloud secrets create kalima-database-url --data-file=- --replication-policy=automatic
read -rsp "Gemini API key: " LLM_API_KEY; echo
printf '%s' "$LLM_API_KEY" | gcloud secrets create kalima-llm-api-key --data-file=- --replication-policy=automatic
read -rsp "Jina AI API key: " JINA_API_KEY; echo
printf '%s' "$JINA_API_KEY" | gcloud secrets create kalima-jina-api-key --data-file=- --replication-policy=automatic
```

`LLM_API_KEY` is the Gemini key for chat only. `JINA_API_KEY` is a separate Jina AI key for embeddings only. The old `kalima-hf-token` secret is not required for embeddings; only add an HF token secret if you use a private emotion Model Repo. `HF_EMOTION_REPO_ID` is a non-secret environment variable below.

Allow the Cloud Run runtime service account (Compute Engine default) to read them:

```bash
PROJECT_ID="$(gcloud config get-value project)"
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
RUNTIME_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:${RUNTIME_SA}" --role="roles/secretmanager.secretAccessor" --condition=None
```

If you also want client-key auth, create one more secret:

```bash
read -rsp "Client API key: " CLIENT_API_KEY; echo
printf '%s' "$CLIENT_API_KEY" | gcloud secrets create kalima-api-key --data-file=- --replication-policy=automatic
# then append API_KEY=kalima-api-key:latest to --set-secrets below
```

### 3. Build and deploy from source

Cloud Build uses the slim `backend/Dockerfile`; there is no torch or local embedding model to download. Set memory to **512 MiB** so the process target (<300 MB) has headroom, one CPU, scale-to-zero for cost, and a bounded max instance count.

```bash
gcloud run deploy kalima-api \
  --source . \
  --region <REGION> \
  --platform managed \
  --allow-unauthenticated \
  --port 8080 \
  --cpu 1 \
  --memory 512Mi \
  --concurrency 20 \
  --min-instances 0 \
  --max-instances 3 \
  --timeout 120 \
  --set-env-vars "LLM_MODEL=gemini-3.1-flash-lite,LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/,EMBEDDING_MODEL=jina-embeddings-v3,EMBEDDING_DIMENSIONS=1024,JINA_API_URL=https://api.jina.ai/v1/embeddings,HF_EMOTION_REPO_ID=<your-hf-username>/kalima-emotion,HF_EMOTION_REVISION=main,EMBEDDINGS_ENABLED=true,EMBED_TIMEOUT_SEC=8,RATE_LIMIT_CHAT_PER_MIN=20" \
  --set-secrets "DATABASE_URL=kalima-database-url:latest,LLM_API_KEY=kalima-llm-api-key:latest,JINA_API_KEY=kalima-jina-api-key:latest"
```

`JINA_API_URL` defaults to `https://api.jina.ai/v1/embeddings`; `EMBEDDING_MODEL`/`EMBEDDING_DIMENSIONS` default to `jina-embeddings-v3`/`1024`. They are shown explicitly here so the index contract is visible. If an existing Render/Cloud Run environment still has `EMBEDDING_MODEL=BAAI/bge-m3` or `gemini-embedding-001` (or another dimension), the backend logs a warning and ignores it, always using Jina v3/1024 to match the schema. The container honours Cloud Run's injected `PORT`; the Dockerfile default is `8080`.

Get the URL and verify:

```bash
SERVICE_URL="$(gcloud run services describe kalima-api --region <REGION> --format='value(status.url)')"
echo "$SERVICE_URL"
curl -s "$SERVICE_URL/healthz" | python -m json.tool
curl -s "$SERVICE_URL/healthz?deep=1" | python -m json.tool
```

Expected after warm-up: overall `status="ok"`, `features.emotion.status="ok"` (artifacts downloaded or local), `features.embeddings.detail` shows `provider="jina"`, `model="jina-embeddings-v3"`, `dim=1024`, `task="retrieval.query"`, `features.database.status="ok"`, `features.llm.status="ok"`, and `features.reranker.detail` shows `provider="jina"`, `model="jina-reranker-v2-base-multilingual"`, `state="ok"`. When `JINA_API_KEY` is missing or `RERANK_ENABLED=false`, `features.reranker.status="disabled"` and hybrid RRF order is used.

Redeploy after code/config changes with the same command. Logs:

```bash
gcloud run services logs read kalima-api --region <REGION> --limit 80
```

**Cost/cold-start:** `--min-instances 0` lets Cloud Run scale to zero; `--max-instances 3` caps runaway spend. A platform cold start includes container scheduling, so Google cannot promise <2 s for scale-from-zero; the application itself does no model download/synchronous load before listening. Set a billing budget alert. If you need strict session stickiness for the in-memory session store, use `--max-instances 1`; restarts/redeploys still clear sessions.

## Deploy to Render (Free Tier backup)

Render runs the same Dockerfile. Free instances spin down after inactivity, so the first request thereafter has a platform cold start; after that, query embeddings are remote and no local embedding model is loaded.

### Option A — Dashboard (exact steps)

1. Push this repo to GitHub (already at `minanessim22/kalima`) and make sure `HF_EMOTION_REPO_ID` model repo exists/uploaded.
2. Open <https://dashboard.render.com/> → **New +** → **Web Service** → connect the GitHub repo.
3. Configure: **Name** `kalima-api`; **Region** nearest to Supabase; **Branch** `main`; **Root Directory** `backend`; **Runtime** `Docker`; **Dockerfile Path** `./Dockerfile`; **Instance Type** `Free`; **Health Check Path** `/healthz`; Auto-Deploy **Yes**.
4. Under **Environment** add:

   | Key | Value |
   |---|---|
   | `DATABASE_URL` | Supabase session-pooler URI |
   | `LLM_API_KEY` | Gemini API key for chat/tagging only |
   | `JINA_API_KEY` | separate Jina AI key for embeddings |
   | `HF_TOKEN` | optional: only for a private emotion Model Repo |
   | `HF_EMOTION_REPO_ID` | `<your-hf-username>/kalima-emotion` |
   | `HF_EMOTION_REVISION` | `main` |
   | `LLM_MODEL` | `gemini-3.1-flash-lite` |
   | `LLM_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` |
   | `EMBEDDING_MODEL` | `jina-embeddings-v3` |
   | `EMBEDDING_DIMENSIONS` | `1024` |
   | `JINA_API_URL` | `https://api.jina.ai/v1/embeddings` |
   | `EMBEDDINGS_ENABLED` | `true` |
   | `EMBED_TIMEOUT_SEC` | `8` |
   | `RATE_LIMIT_CHAT_PER_MIN` | `20` |
   | `API_KEY` | optional shared client secret |

   Do **not** set `PORT`: Render injects it and the Dockerfile runs uvicorn on `${PORT:-8080}`. `JINA_API_URL` defaults to `https://api.jina.ai/v1/embeddings`. The existing Render service is `https://kalima-api-kx0j.onrender.com`; after adding `JINA_API_KEY` and redeploying, check that `/healthz?deep=1` reports the Jina metadata below.
5. Click **Create Web Service** / **Deploy**. Watch **Logs** for `Uvicorn running on http://0.0.0.0:<PORT>` and `Application startup complete`. First boot also downloads the emotion artifacts into the ephemeral filesystem if `HF_EMOTION_REPO_ID` is set.
6. Render gives a URL like `https://kalima-api.onrender.com` (the actual slug is shown in the dashboard). Run the health and chat checks below against it.

### Option B — Render Blueprint note

If you prefer infrastructure as code, create a Render Blueprint with `rootDir: backend`, `dockerfilePath: ./Dockerfile`, `healthCheckPath: /healthz`, `plan: free`, and the environment variables above. Secrets still belong in the Render Dashboard or secret store; never commit `.env`.

## Post-deploy verification

Set the deployed URL (Cloud Run or Render):

```bash
BASE="https://<your-service-url>"
curl -s "$BASE/healthz"
curl -s "$BASE/healthz?deep=1"
curl -s "$BASE/openapi.json" | python -c "import sys,json; print(json.load(sys.stdin)['info']['title'])"  # optional sanity check
```

### Health fields

| Field | Meaning |
|---|---|
| `features.embeddings.provider="jina"` | Query provider; `/healthz` also reports `model="jina-embeddings-v3"`, `dim=1024`, `task="retrieval.query"` |
| `features.embeddings.state="ready"` | `JINA_API_KEY` is configured; `status="error"` includes a sanitized reason (missing key, timeout, HTTP 401/429/503, invalid shape) |
| `features.embeddings.detail.endpoint` | Must be `https://api.jina.ai/v1/embeddings` |
| `features.emotion.status="ok"` + `loaded=true` | Local artifacts or model-repo download succeeded |
| `features.llm.status="ok"` | `LLM_API_KEY` present; `model` should be `gemini-3.1-flash-lite` |
| `features.database.status="ok"` | `DATABASE_URL` configured; `?deep=1` also executes a DB ping |
| `features.reranker.status="ok"` | Remote Jina reranker configured and enabled |
| `features.reranker.status="disabled"` | `RERANK_ENABLED=false` or `JINA_API_KEY` missing; hybrid RRF order is used |

`features.embeddings.state="ready"` only means configured; the first chat query performs the actual Jina request. After a Jina failure it changes to `error` with details and FTS continues. After a later success it returns to `ready`. It does not prove the database vectors have been re-indexed with Jina — use the checkpoint and smoke test above for that.

### Test the SSE stream

**bash / macOS / Linux / Git Bash:**

```bash
curl -N -X POST "$BASE/api/v1/chat/stream" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${API_KEY:-}" \
  -d '{"message":"أنا مدايق من الشغل ومش عارف أعمل إيه","session_id":"demo-1"}'
```

**Windows PowerShell 7** (use `curl.exe` and send the body as a UTF-8 file):

```powershell
$base = "https://<your-service-url>"
$json = '{"message":"أنا مدايق من الشغل ومش عارف أعمل إيه","session_id":"demo-1"}'
[IO.File]::WriteAllText("$env:TEMP\kalima_chat.json", $json, [Text.UTF8Encoding]::new($false))
curl.exe -N -sS -X POST "$base/api/v1/chat/stream" -H "Content-Type: application/json" -H "X-API-Key: $env:KALIMA_API_KEY" --data-binary "@$env:TEMP\kalima_chat.json"
```

Drop the `X-API-Key` header if `API_KEY` is not set. Expected: `status` frames → incremental `text` deltas → final `metadata`. Check the last frame:

* `meta.model` is `gemini-3.1-flash-lite` (unless overridden).
* `verses[].text_diacritized` matches Supabase; commentaries carry father names; sermons carry `audio_url` + `start_sec`.
* On healthy Jina embeddings, `meta.degraded_reasons` should not include `embedding_unavailable`. Only judge retrieval quality after the NB3 re-index is complete; during the migration keep `EMBEDDINGS_ENABLED=false`.
* To verify FTS fallback without breaking the deployment, temporarily set `EMBEDDINGS_ENABLED=false` (or remove `JINA_API_KEY`), redeploy, and send the same chat. Expect verse results from PostgreSQL FTS with `meta.degraded=true` and `embedding_unavailable` in `degraded_reasons` (LLM still streams because `LLM_API_KEY` remains). Restore `EMBEDDINGS_ENABLED=true` afterward.
* Crisis check: send `{"message":"مش عايز أعيش"}` → `decision:"crisis"`, `safety.addendum_applied=true`, and the fixed addendum at the end of the pastoral text.

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `healthz` embeddings `error`: `JINA_API_KEY is not configured` | Add `JINA_API_KEY` (Jina AI key, separate from the Gemini `LLM_API_KEY`) to Cloud Run secrets / Render env and redeploy. FTS still works |
| embeddings error `Jina embedding HTTP 400/401/403` | Jina key invalid or lacks embedding access; verify `JINA_API_KEY`. (`HTTP 402` was the retired HF billing path; Jina uses its own free tier.) |
| embeddings error `HTTP 429` | Jina rate/token limit exhausted; the query falls back to FTS and the 30 s cooldown prevents repeated waits. For re-indexing, the checkpoint resumes after the limit resets |
| embeddings error `HTTP 503` or `timed out` | Jina temporarily unavailable. The cooldown uses FTS quickly; retry later |
| embeddings error `invalid Jina embedding response` | Unexpected `data[0].embedding` shape/dimension or non-finite values. Confirm `EMBEDDING_DIMENSIONS=1024` and model `jina-embeddings-v3`; the app still uses FTS |
| vector results look random/unrelated | Check `embed_index.py` was run to completion and the HNSW rebuild + smoke cell succeeded. Old bge-m3/Gemini vectors are incompatible with Jina query vectors; until re-indexed set `EMBEDDINGS_ENABLED=false` |
| emotion degraded with missing artifacts | Upload all four files to HF Model Repo root and set `HF_EMOTION_REPO_ID` (and `HF_TOKEN` if private), or bake them into `backend/emotion_model/` |
| `HF Model Repo denied access` | Private repo: token needs read permission; public repo works without a token |
| Cloud Run service exits immediately | Check logs. Ensure secrets exist and runtime service account has `secretmanager.secretAccessor`; do not hard-code a port—our CMD uses `$PORT` |
| Render routes to wrong port / 502 | Root Directory must be `backend`; leave `PORT` unset so Render's injected value reaches uvicorn |
| `healthz` database degraded | `DATABASE_URL` missing/wrong. Use Supabase **Session pooler** on port `5432`, not the direct IPv6 host |
| `decision=retrieve` with empty verses | Check `meta.degraded_reasons`; a DB outage gives `retrieval_failed`; if M3 embeddings are missing run NB3 embedding cells |
| LLM text is generic/template | `LLM_API_KEY` missing or provider rejected it; `/healthz` llm detail shows deterministic fallback |
| SSE arrives all at once | A proxy buffers; we send `X-Accel-Buffering: no` / `Cache-Control: no-cache`. Use `curl -N` or OkHttp streaming; Cloud Run supports streaming responses but buffering may vary by client/proxy |
| Conversation memory disappears | SessionStore is process-local. Scale-to-zero, Render spin-down, redeploy or multiple Cloud Run instances reset/split it; this is documented behavior |

## Project layout

```text
backend/
├── app/
│   ├── main.py                 # app factory, middleware, lifespan + background warm-up
│   ├── config.py               # pydantic-settings (Gemini 3.1 Flash-Lite default)
│   ├── models.py               # API + metadata models
│   ├── dependencies.py         # services, API key, rate limit
│   ├── orchestrator.py         # session memory + graph -> SSE events
│   ├── graph/                  # LangGraph state + 3 nodes
│   ├── services/               # embedder (remote Jina), reranker (remote Jina), emotion_assets,
│   │                           #   query expansion, retrieval, repository, llm, ...
│   └── api/                    # chat (SSE), verses, sermons, health
├── vendor/                     # verbatim copies of M1 arabic.py + M4 emotions.py
├── tests/                      # 113 offline tests (no DB / model / network)
├── emotion_model/              # M4 artifacts (auto-downloaded if HF_EMOTION_REPO_ID is set)
├── Dockerfile                  # python:3.12-slim, no torch; CMD honours $PORT
├── requirements.txt            # lightweight inference-only dependencies
├── .env.example
└── README.md
```

> **Vendor sync:** `vendor/arabic.py` and `vendor/emotions.py` are byte copies of the project's M1 `arabic.py` and M4 `emotions.py`. Keep them in sync with training.

## Deliberate limits

* Android client: [android/README.md](../android/README.md). Push notifications are not implemented.
* Session memory is process-local TTL (no Redis/Postgres); restarts clear it.
* Reranking is remote (Jina `jina-reranker-v2-base-multilingual`), so no local cross-encoder/torch is loaded and the 512 MB RAM target is preserved. On any reranker failure the hybrid RRF order is used.
* No output-side scripture-leak filter; the client renders scripture only from `metadata.verses[]`.
* Commentaries are returned for retrieved verses only; no commentary-specific embedding search yet.
* No streaming of LLM reasoning/tool calls; only pastoral text + metadata.
