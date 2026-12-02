# Model Serving Benchmark

A small GPU model-serving project: a tiny instruct model
(**Qwen2.5-0.5B-Instruct**, ~0.5B params) behind a FastAPI endpoint, with a
benchmark that reports latency (p50/p95/p99), requests/sec and tokens/sec.

Built to show the serving side of LLM inference for NVIDIA-type roles:
engine choice, API design, and honest, reproducible numbers.

## Architecture

```
client / bench.py ──HTTP──> FastAPI (app/server.py)
                                │  POST /generate   GET /health  GET /info
                                ▼
                        Backend (app/backends.py)
                           ┌──────────────┬──────────────┐
                           │ Transformers │    vLLM      │
                           │ CPU or GPU   │  GPU only    │
                           └──────────────┴──────────────┘
```

* **Transformers backend** — Hugging Face `generate()`, chat-template
  aware. Runs on CPU and GPU. This is the backend that actually runs in
  this sandbox (no GPU here).
* **vLLM backend** — vLLM offline engine (paged attention, continuous
  batching). GPU only; imported lazily and fails loudly when vLLM or CUDA
  is missing instead of pretending to work. Switch with `BACKEND=vllm`.

Both backends share one contract — `(text, prompt_tokens,
completion_tokens, generate_seconds)` — so the API and the benchmark never
care which engine is behind them.

## Run it

### Local (CPU smoke test — what the sandbox does)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install "torch==2.5.1+cpu" \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple
python -m app.server          # listens on :8000
```

### GPU (Docker Compose, vLLM)

Requires an NVIDIA GPU + the NVIDIA Container Toolkit on the host.

```bash
docker compose up --build     # BACKEND=vllm, 1 GPU reserved
```

CPU-only container for a smoke test:

```bash
docker compose -f docker-compose.cpu.yml up --build
```

## Endpoints

| Method | Path        | What it does |
| ------ | ----------- | ------------ |
| GET    | `/health`   | `{"status": "ok", "model", "backend", "device", "uptime_seconds"}` |
| GET    | `/info`     | model id, backend, device, generation defaults |
| POST   | `/generate` | `{"prompt", "max_new_tokens", "temperature"}` → generated text plus `prompt_tokens`, `completion_tokens`, `generate_seconds`, `tokens_per_second` |

```bash
curl -X POST localhost:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "Explain what a GPU does in one sentence.", "max_new_tokens": 32}'
```

## Benchmark

```bash
python bench.py --requests 20 --concurrency 4 --max-new-tokens 32 \
  --output results/bench-transformers-cpu.json
```

`bench.py` fires N requests at `--concurrency` threads against
`/generate` and prints:

* **latency_ms p50 / p95 / p99 / mean** — end-to-end per-request latency
  over HTTP (includes tokenization + generation + JSON).
* **requests_per_second** — completed requests / wall time.
* **tokens_per_second** — total completion tokens / wall time (the
  headline throughput number); `mean_server_tokens_per_second` is the
  average of the per-request server-side generation rates.

Use the same `--prompt`, `--max-new-tokens` and `--concurrency` when
comparing runs — latency scales with output length, and throughput scales
with concurrency up to the hardware's limit.

## Results

All numbers in `results/` come from runs actually executed on this machine.
See [`results/README.md`](results/README.md) for the hardware and the
numbers. The headline, in one line:

> **CPU smoke test only** — this sandbox has no GPU, so the local runs are
> Transformers-on-CPU smoke tests, not GPU serving numbers. They prove the
> API + benchmark work end to end; they do **not** represent vLLM-on-GPU
> throughput. The GPU path (Docker Compose + `BACKEND=vllm`) is provided
> for a GPU host and is **not** benchmarked here.

## vLLM status in this sandbox

vLLM was attempted (`pip install vllm==0.6.4`, 2026-12-02) but is not
installed or runnable here: it requires CUDA, and this sandbox has no GPU
(`nvidia-smi` is not present) and too little free RAM for its CUDA
dependency set. The `VllmBackend` class is implemented and wired into
`app/backends.py`, but it was **not** executed. Do not treat any number in
this repo as a vLLM measurement — there are none.

## Layout

```
app/
  server.py      FastAPI app: /health, /info, /generate
  backends.py    Transformers + vLLM backends, one interface
  config.py      env-based settings (MODEL_ID, BACKEND, PORT, ...)
bench.py         latency/throughput benchmark client
Dockerfile       GPU (vLLM) + CPU (Transformers) stages
docker-compose.yml        GPU path
docker-compose.cpu.yml    CPU smoke-test path
results/         benchmark outputs from runs actually executed
```
