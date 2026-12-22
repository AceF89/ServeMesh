"""Drive a live deployment (ServeMesh, or any OpenAI-compatible endpoint) with the
benchmark workload rendered as real text, and report SLO attainment.

Each synthetic prompt segment becomes deterministic pseudo-text of about the same
token count, so system prompts and conversation histories repeat exactly and real
engines' prefix caches see the same reuse the simulator models.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import httpx

from .prefix import CHARS_PER_TOKEN
from .stats import quantile
from .types import Priority, Request
from .workload import WorkloadSpec, generate

_WORDS = [
    "alpha", "bravo", "cedar", "delta", "ember", "fjord", "gamma", "harbor", "ion", "jasper",
    "kilo", "lumen", "meadow", "nectar", "orbit", "pixel", "quartz", "river", "sierra", "tango",
    "umber", "vector", "willow", "xenon", "yonder", "zephyr", "anchor", "beacon", "cobalt", "dune",
]


@lru_cache(maxsize=4096)
def segment_text(seg_id: int, tokens: int) -> str:
    rng = random.Random(seg_id)
    target = tokens * CHARS_PER_TOKEN
    words: list[str] = []
    size = 0
    while size < target:
        w = rng.choice(_WORDS)
        words.append(w)
        size += len(w) + 1
    return " ".join(words)[:target]


def messages_for(req: Request) -> list[dict[str, str]]:
    segs = list(req.segments)
    msgs = [{"role": "system", "content": segment_text(*segs[0])}]
    for i, seg in enumerate(segs[1:]):
        msgs.append({"role": "user" if i % 2 == 0 else "assistant",
                     "content": segment_text(*seg)})
    return msgs


@dataclass
class Result:
    priority: Priority
    status: int
    ttft: float | None
    e2e: float | None
    error: str = ""


async def _one(client: httpx.AsyncClient, url: str, key: str, model: str,
               req: Request) -> Result:
    body = {"model": model if req.adapter is None else f"{model}:{req.adapter}",
            "messages": messages_for(req), "max_tokens": req.output_tokens or 128,
            "stream": True}
    headers = {"authorization": f"Bearer {key}",
               "x-priority": req.priority.name.lower()}
    if req.session:
        headers["x-session-id"] = req.session
    start = time.monotonic()
    ttft = None
    try:
        async with client.stream("POST", f"{url}/v1/chat/completions", json=body,
                                 headers=headers) as resp:
            if resp.status_code != 200:
                await resp.aread()
                return Result(req.priority, resp.status_code, None, None,
                              resp.text[:200])
            async for line in resp.aiter_lines():
                if ttft is None and line.startswith("data: {"):
                    chunk: dict[str, Any] = json.loads(line[6:])
                    if any((c.get("delta") or {}).get("content")
                           for c in chunk.get("choices") or ()):
                        ttft = time.monotonic() - start
    except httpx.HTTPError as exc:
        return Result(req.priority, 0, ttft, None, type(exc).__name__)
    return Result(req.priority, 200, ttft, time.monotonic() - start)


async def run(url: str, key: str, model: str, rps: float, duration_s: float,
              seed: int = 1, slo_ttft_s: float = 1.5, concurrency: int = 512,
              batch_rate: float = 0.0) -> dict[str, Any]:
    spec = WorkloadSpec(duration_s=duration_s, rate=rps, model=model, seed=seed,
                        batch_rate=batch_rate, system_prompts=24, system_len=(300, 1200))
    requests = generate(spec)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0),
                                 limits=limits) as client:
        t0 = time.monotonic()
        tasks = []
        for req in requests:
            delay = req.arrival - (time.monotonic() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(_one(client, url.rstrip("/"), key, model, req)))
        results = await asyncio.gather(*tasks)
    inter = [r for r in results if r.priority == Priority.INTERACTIVE]
    ttfts = [r.ttft for r in inter if r.ttft is not None]
    codes: dict[str, int] = {}
    for r in results:
        codes[str(r.status)] = codes.get(str(r.status), 0) + 1
    met = sum(1 for r in inter if r.status == 200 and r.ttft is not None and r.ttft <= slo_ttft_s)
    return {
        "requests": len(results),
        "status_codes": codes,
        "interactive_slo_attainment": round(met / len(inter), 4) if inter else None,
        "ttft_p50_s": round(quantile(ttfts, 0.5), 3) if ttfts else None,
        "ttft_p99_s": round(quantile(ttfts, 0.99), 3) if ttfts else None,
    }
