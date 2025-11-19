#!/usr/bin/env python
import json
import statistics
import time
import os
import sys
import requests

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:30000")
ROUNDS = int(os.environ.get("ROUNDS", "10"))
WARMUP = int(os.environ.get("WARMUP", "2"))
PROMPT = os.environ.get(
    "PROMPT",
    "You are a helpful assistant. Answer briefly: name three prime numbers larger than 90.",
)
MAX_NEW = int(os.environ.get("MAX_NEW", "64"))

def send_one():
    t0 = time.perf_counter()
    resp = requests.post(
        f"{BASE_URL}/generate",
        headers={"Content-Type": "application/json"},
        data=json.dumps({"text": PROMPT, "max_new_tokens": MAX_NEW}),
        timeout=120,
    )
    t1 = time.perf_counter()
    resp.raise_for_status()
    data = resp.json()
    meta = data.get("meta_info", {})
    return {
        "latency_s": t1 - t0,
        "completion_tokens": meta.get("completion_tokens"),
        "prompt_tokens": meta.get("prompt_tokens"),
        "e2e_latency_meta": meta.get("e2e_latency"),
    }

def main():
    # warmup
    for _ in range(WARMUP):
        send_one()

    lats = []
    toks = []
    for _ in range(ROUNDS):
        r = send_one()
        lats.append(r["latency_s"])
        ctok = r["completion_tokens"]
        ptok = r["prompt_tokens"]
        if ctok is not None:
            toks.append(ctok + (ptok or 0))

    def pct(p):
        return statistics.quantiles(lats, n=100, method="inclusive")[p - 1]

    total_time = sum(lats)
    print(f"Base URL: {BASE_URL}")
    print(f"Rounds (excl warmup): {ROUNDS}")
    print(f"Prompt len: {len(PROMPT)} chars, max_new_tokens: {MAX_NEW}")
    print(f"mean latency: {statistics.mean(lats):.3f}s")
    print(f"p50 latency: {statistics.median(lats):.3f}s")
    print(f"p90 latency: {pct(90):.3f}s, p99: {pct(99):.3f}s")
    print(f"throughput: {ROUNDS/total_time:.2f} req/s")
    if toks:
        tok_per_s = sum(toks) / total_time
        print(f"tokens/sec (prompt+completion): {tok_per_s:.1f}")
    else:
        print("tokens/sec: (meta_info missing token counts)")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Benchmark failed: {e}", file=sys.stderr)
        sys.exit(1)
