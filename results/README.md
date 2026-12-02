# Benchmark results

Every number here comes from a run actually executed on this machine.
Nothing is estimated, extrapolated, or copied from a GPU run.

## Hardware (all runs)

| Item | Value |
| ---- | ----- |
| CPU | AMD EPYC 9D64, sandbox limited to **4 vCPUs** (`nproc` = 4) |
| RAM | 7.7 GB total |
| GPU | **None** — `nvidia-smi` is not installed; `torch.cuda.is_available()` is False |
| Model | Qwen/Qwen2.5-0.5B-Instruct, float32, Transformers backend |
| Stack | Python 3.12, torch 2.5.1+cpu, transformers 4.46.3, FastAPI + uvicorn |
| Prompt | "Explain what a GPU does in one sentence." (fixed for comparability) |
| Output | 32 new tokens per request, greedy decoding (temperature 0) |
| Date | 2026-12-02 |

## Runs

### `bench-transformers-cpu.json` — 20 requests, concurrency 4 (headline run)

| Metric | Value |
| ------ | ----- |
| latency p50 | **24,194 ms** |
| latency p95 | 25,007 ms |
| latency p99 | 25,159 ms |
| latency mean | 24,118 ms |
| requests/sec | 0.17 |
| tokens/sec (aggregate) | **5.29** |
| mean server tokens/sec | 1.33 |
| completed / errors | 20 / 0 |
| wall time | 121.1 s |

### `bench-transformers-cpu-serial.json` — 10 requests, concurrency 1

| Metric | Value |
| ------ | ----- |
| latency p50 | **6,766 ms** |
| latency p95 | 6,994 ms |
| requests/sec | 0.15 |
| tokens/sec (aggregate) | **4.74** |
| mean server tokens/sec | 4.75 |
| completed / errors | 10 / 0 |
| wall time | 67.6 s |

### `bench-transformers-cpu-contended.json` — first attempt, concurrency 4

Same shape as the headline run (p50 23,786 ms, 5.35 tok/s). Kept for
transparency: it ran while `pip install vllm` was resolving dependencies
in the background. The clean re-run (`bench-transformers-cpu.json`) gives
nearly identical numbers, so the background install was not the cause of
the slowdown — 4-way contention on 4 cores is.

## How to read these numbers

* **These are CPU smoke-test numbers, not GPU serving numbers.** A 0.5B
  model in float32 on 4 shared vCPUs generates ~5 tokens/sec. A GPU
  running vLLM on the same model would be orders of magnitude faster —
  that is the point of the GPU path in `docker-compose.yml`, which is
  provided but **not benchmarked here**.
* **Concurrency does not help on this CPU.** At concurrency 4, aggregate
  throughput (5.29 tok/s) is barely above serial (4.74 tok/s), while
  per-request latency balloons from 6.8 s to 24.2 s: each Transformers
  request already saturates all 4 cores, so parallel requests just queue
  behind each other. On a GPU with continuous batching (vLLM), the
  opposite is true — that is exactly the contrast this project is built
  to demonstrate.
* **Latency is dominated by generation, not HTTP.** The single-request
  probe before the benchmark took 9.7 s for 32 tokens end-to-end; the
  serial p50 of 6.8 s is the same cost once the model is warm.
* **tokens/sec has two meanings here.** `tokens_per_second` is aggregate
  (total completion tokens / wall time) — the throughput headline.
  `mean_server_tokens_per_second` averages the per-request generation
  rate the server reports; under contention it drops (1.33) because each
  request runs slower, while the aggregate stays flat.

## What was NOT run

* **vLLM was not benchmarked.** `pip install vllm==0.6.4` was attempted
  on 2026-12-02 and failed with `OSError: [Errno 28] No space left on
  device` while downloading dependencies (the sandbox `/tmp` is a
  512 MB tmpfs and vLLM pulls gigabytes of CUDA wheels). Even installed,
  vLLM cannot run here — there is no GPU. The `VllmBackend` code is
  implemented but unexecuted; no number in this repo is a vLLM number.
* **No Docker run was executed** in the sandbox (no Docker daemon here);
  the Dockerfile and compose files are provided for a GPU host.
