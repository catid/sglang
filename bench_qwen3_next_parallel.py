#!/usr/bin/env python
"""
Parallel throughput benchmark for Qwen3-Next FP8 on SGLang.

Runs power-of-two concurrent requests (1,2,4,... up to MAX_CONC) with a longer
generation to gauge tokens/sec and req/sec at each level.
"""
import asyncio
import json
import os
import statistics
import time
from typing import Tuple

import aiohttp

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:30000")
ENDPOINT = BASE_URL.rstrip("/") + "/generate"
MAX_CONC = int(os.environ.get("MAX_CONC", "128"))  # set 1024 if you want the full sweep
MAX_NEW = int(os.environ.get("MAX_NEW", "256"))
PROMPT = os.environ.get(
    "PROMPT",
    "You are a helpful assistant. Write three concise bullet points about renewable energy trends in 2025.",
)
REQUESTS_PER_LEVEL = int(os.environ.get("REQUESTS_PER_LEVEL", "4"))  # per concurrency level
TIMEOUT = int(os.environ.get("TIMEOUT", "180"))


def extract_tokens(resp: dict) -> int:
    meta = resp.get("meta_info", {}) if isinstance(resp, dict) else {}
    ctok = meta.get("completion_tokens")
    ptok = meta.get("prompt_tokens")
    if ctok is not None and ptok is not None:
        return ctok + ptok
    text = resp.get("text", "")
    return max(0, len(text) // 4)  # rough fallback


async def one_request(session: aiohttp.ClientSession, payload: dict) -> Tuple[float, int]:
    t0 = time.perf_counter()
    async with session.post(ENDPOINT, json=payload, timeout=TIMEOUT) as r:
        data = await r.json()
    t1 = time.perf_counter()
    tokens = extract_tokens(data)
    return t1 - t0, tokens


async def run_level(conc: int) -> dict:
    payload = {"text": PROMPT, "max_new_tokens": MAX_NEW}
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn) as session:
        tasks = [asyncio.create_task(one_request(session, payload)) for _ in range(conc * REQUESTS_PER_LEVEL)]
        t0 = time.perf_counter()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        t1 = time.perf_counter()

    latencies = []
    tokens = 0
    errors = 0
    for res in results:
        if isinstance(res, Exception):
            errors += 1
            continue
        lat, tok = res
        latencies.append(lat)
        tokens += tok
    wall = t1 - t0
    return {
        "concurrency": conc,
        "requests": len(results),
        "errors": errors,
        "wall_s": wall,
        "req_per_s": (len(results) - errors) / wall if wall > 0 else 0.0,
        "tok_per_s": tokens / wall if wall > 0 else 0.0,
        "lat_mean": statistics.mean(latencies) if latencies else None,
        "lat_p50": statistics.median(latencies) if latencies else None,
        "lat_p90": statistics.quantiles(latencies, n=100, method="inclusive")[89] if len(latencies) >= 10 else None,
        "lat_p99": statistics.quantiles(latencies, n=100, method="inclusive")[98] if len(latencies) >= 100 else None,
    }


async def main():
    conc = 1
    rows = []
    while conc <= MAX_CONC:
        print(f"Running concurrency {conc} ...", flush=True)
        row = await run_level(conc)
        rows.append(row)
        conc *= 2

    print("\nConcurrency,Req,Err,Wall(s),Req/s,Tok/s,Lat_mean,Lat_p50,Lat_p90,Lat_p99")
    for r in rows:
        print(
            f"{r['concurrency']},"
            f"{r['requests']},"
            f"{r['errors']},"
            f"{r['wall_s']:.3f},"
            f"{r['req_per_s']:.2f},"
            f"{r['tok_per_s']:.1f},"
            f"{r['lat_mean']:.3f}" if r['lat_mean'] else "nan" + ","
            f"{r['lat_p50']:.3f}" if r['lat_p50'] else "nan" + ","
            f"{r['lat_p90']:.3f}" if r['lat_p90'] else "nan" + ","
            f"{r['lat_p99']:.3f}" if r['lat_p99'] else "nan"
        )


if __name__ == "__main__":
    asyncio.run(main())
