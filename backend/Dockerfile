# syntax=docker/dockerfile:1.7

# Rafiq Pastoral API - HF Spaces (Docker SDK, free CPU basic: 2 vCPU / 16 GB RAM).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence_transformers \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONPATH=/app:/app/vendor

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only torch first: avoids ~2 GB of CUDA wheels that pip would otherwise pull on Linux.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the embedding weights into the image so a restart does not re-download ~2.3 GB.
# Set the build arg to 0 to keep the image small if you prefer a lazy first-request download.
ARG PRELOAD_EMBEDDER=1
RUN if [ "$PRELOAD_EMBEDDER" = "1" ]; then \
        python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3', device='cpu')"; \
    fi

COPY . .

RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=150s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7860/healthz || exit 1

# One worker on purpose: the ONNX classifier, bge-m3 and the in-memory session
# store are per-process; two workers would double RAM and split conversations.
CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "7860", \
     "--workers", "1", \
     "--timeout-keep-alive", "75", \
     "--proxy-headers", \
     "--forwarded-allow-ips", "*"]
