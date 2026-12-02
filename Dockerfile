# GPU image: CUDA 12.4 base, vLLM backend.
# For a CPU-only build, use the same file with BUILD_TARGET=cpu
# (see the cpu stage below) — the Transformers backend runs there.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf_cache \
    MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct \
    BACKEND=vllm \
    PORT=8000

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# vLLM is commented out in requirements.txt for CPU installs; the GPU
# build installs it explicitly so one file serves both targets.
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir "vllm==0.6.4"

COPY app/ ./app/
COPY bench.py .

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s \
    CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["python3", "-m", "app.server"]

# CPU-only stage (no CUDA base, no vLLM): `docker build --target cpu .`
FROM python:3.12-slim AS cpu
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf_cache \
    MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct \
    BACKEND=transformers \
    PORT=8000
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir "torch==2.5.1" \
       --index-url https://download.pytorch.org/whl/cpu \
       --extra-index-url https://pypi.org/simple
COPY app/ ./app/
COPY bench.py .
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s \
    CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["python3", "-m", "app.server"]
