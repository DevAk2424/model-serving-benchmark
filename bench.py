"""Benchmark the /generate endpoint and report latency/throughput.

Usage:
    python bench.py [--url http://localhost:8000] [--requests 20]
                   [--concurrency 4] [--max-new-tokens 32]
                   [--prompt "Explain what a GPU does in one sentence."]
                   [--output results/bench-<backend>-<device>.json]

Metrics reported (all measured end-to-end over HTTP):
    latency_ms: p50 / p95 / p99 and mean, per request
    requests_per_second: completed requests / wall time
    tokens_per_second: total completion tokens / wall time
    (per-request tokens/sec from the server is also averaged)

The prompt is fixed and tiny by default so runs are comparable; pass
--prompt to change it, and note the change in the results file.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

DEFAULT_PROMPT = "Explain what a GPU does in one sentence."


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] * (1 - frac) + ordered[high] * frac


def one_request(
    client: httpx.Client, url: str, prompt: str, max_new_tokens: int
) -> dict:
    started = time.perf_counter()
    resp = client.post(
        f"{url}/generate",
        json={"prompt": prompt, "max_new_tokens": max_new_tokens},
        timeout=600,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    resp.raise_for_status()
    body = resp.json()
    return {
        "latency_ms": elapsed_ms,
        "prompt_tokens": body["prompt_tokens"],
        "completion_tokens": body["completion_tokens"],
        "server_tokens_per_second": body["tokens_per_second"],
        "text": body["text"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    # trust_env=False: the sandbox sets proxy env vars that break httpx
    # URL parsing, and localhost traffic must not go through a proxy.
    with httpx.Client(trust_env=False) as client:
        health = client.get(f"{args.url}/health", timeout=10).json()
    print(f"server: {health}")

    latencies: list[float] = []
    total_completion_tokens = 0
    server_tps: list[float] = []
    sample_text = ""
    errors = 0

    wall_started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        with httpx.Client(trust_env=False) as client:
            futures = [
                pool.submit(
                    one_request,
                    client,
                    args.url,
                    args.prompt,
                    args.max_new_tokens,
                )
                for _ in range(args.requests)
            ]
            for fut in as_completed(futures):
                try:
                    r = fut.result()
                except Exception as exc:  # noqa: BLE001 - report, don't crash
                    errors += 1
                    print(f"request failed: {exc}", file=sys.stderr)
                    continue
                latencies.append(r["latency_ms"])
                total_completion_tokens += r["completion_tokens"]
                server_tps.append(r["server_tokens_per_second"])
                if not sample_text:
                    sample_text = r["text"]
    wall_seconds = time.perf_counter() - wall_started

    done = len(latencies)
    result = {
        "server": health,
        "config": {
            "url": args.url,
            "requests": args.requests,
            "concurrency": args.concurrency,
            "max_new_tokens": args.max_new_tokens,
            "prompt": args.prompt,
        },
        "completed_requests": done,
        "errors": errors,
        "wall_seconds": round(wall_seconds, 2),
        "latency_ms": {
            "p50": round(percentile(latencies, 50), 1),
            "p95": round(percentile(latencies, 95), 1),
            "p99": round(percentile(latencies, 99), 1),
            "mean": round(statistics.mean(latencies), 1) if latencies else 0.0,
        },
        "requests_per_second": round(done / wall_seconds, 2)
        if wall_seconds
        else 0.0,
        "tokens_per_second": round(total_completion_tokens / wall_seconds, 2)
        if wall_seconds
        else 0.0,
        "mean_server_tokens_per_second": round(statistics.mean(server_tps), 2)
        if server_tps
        else 0.0,
        "total_completion_tokens": total_completion_tokens,
        "sample_output": sample_text.strip(),
    }

    print(json.dumps(result, indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print(f"wrote {args.output}")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
