"""Global token limits: one tenant, three regions, one shared limit.

The store lives in ``us-east`` and demand is skewed toward it, in two scenarios: the
tenant under its limit (0.675x, the normal case) and over it (1.5x). A request reserves
its prompt plus ``max_tokens`` and settles with what it used.
"""
from __future__ import annotations

import asyncio
import random
from collections.abc import Callable
from typing import Any

from ..clock import now, run_virtual
from ..ratelimit import (
    CentralLimiter,
    LeasedLimiter,
    Limit,
    Limiter,
    Link,
    LocalLimiter,
    MemoryBucketStore,
)
from ..stats import quantile

LIMIT = Limit(rate=2000.0, burst=6000.0)
REGIONS = (("us-east", 0.0005, 2100.0), ("eu-west", 0.08, 600.0), ("ap-south", 0.15, 300.0))
DURATION = 240.0
SERVICE_S = 3.0
MAX_TOKENS = 512


SCENARIOS = {"under_limit": 0.45, "over_limit": 1.0}


def _requests(seed: int, scale: float) -> list[tuple[float, str, int, int]]:
    rng = random.Random(seed)
    out = []
    for region, _, demand in REGIONS:
        rate = demand * scale / 450.0  # mean used tokens per request
        t = 0.0
        while True:
            t += rng.expovariate(rate)
            if t >= DURATION:
                break
            prompt = rng.randint(150, 450)
            used = prompt + rng.randint(50, 250)
            out.append((t, region, prompt + MAX_TOKENS, used))
    out.sort()
    return out


Factory = Callable[[MemoryBucketStore, dict[str, Link]], dict[str, Limiter]]


def _run(factory: Factory, settle: bool, scale: float) -> dict[str, Any]:
    async def main() -> dict[str, Any]:
        store = MemoryBucketStore()
        links = {region: Link(store, rtt) for region, rtt, _ in REGIONS}
        limiters = factory(store, links)
        admitted = {r: 0 for r, _, _ in REGIONS}
        wanted = {r: 0 for r, _, _ in REGIONS}
        waits: dict[str, list[float]] = {r: [] for r, _, _ in REGIONS}
        pending: set[asyncio.Task[None]] = set()

        async def one(region: str, reserve: int, used: int) -> None:
            lim = limiters[region]
            t0 = now()
            decision = await lim.acquire("tenant", reserve)
            waits[region].append(now() - t0)
            wanted[region] += used
            if not decision.allowed:
                return
            admitted[region] += used
            await asyncio.sleep(SERVICE_S)
            if settle:
                await lim.settle("tenant", reserve, used)

        reqs = _requests(4, scale)
        base = now()
        for at, region, reserve, used in reqs:
            delay = base + at - now()
            if delay > 0:
                await asyncio.sleep(delay)
            task = asyncio.create_task(one(region, reserve, used))
            pending.add(task)
            task.add_done_callback(pending.discard)
        await asyncio.gather(*pending)
        total = sum(admitted.values())
        calls = sum(link.calls for link in links.values())
        return {
            "admitted_vs_limit": round(total / DURATION / LIMIT.rate, 3),
            "served_share": {r: round(admitted[r] / wanted[r], 3) for r in admitted},
            "store_calls_per_request": round(calls / len(reqs), 3),
            "limit_check_mean_ms": {r: round(sum(w) / len(w) * 1000, 1)
                                    for r, w in waits.items()},
            "limit_check_p50_ms": round(quantile([x for w in waits.values() for x in w],
                                                 0.5) * 1000, 1),
        }

    return run_virtual(main)


def ratelimit() -> dict[str, Any]:
    regions = [r for r, _, _ in REGIONS]
    variants: dict[str, tuple[Factory, bool]] = {
        "local_full_limit": (lambda s, links: {r: LocalLimiter({"tenant": LIMIT})
                                               for r in regions}, True),
        "local_split_limit": (lambda s, links: {r: LocalLimiter({"tenant": LIMIT}, share=1 / 3)
                                                for r in regions}, True),
        "central_no_settle": (lambda s, links: {r: CentralLimiter(links[r], {"tenant": LIMIT})
                                                for r in regions}, False),
        "central": (lambda s, links: {r: CentralLimiter(links[r], {"tenant": LIMIT})
                                      for r in regions}, True),
        "leased": (lambda s, links: {r: LeasedLimiter(links[r], {"tenant": LIMIT},
                                                      lease_tokens=1000, lease_ttl_s=5.0)
                                     for r in regions}, True),
    }
    scenarios = {}
    for label, scale in SCENARIOS.items():
        scenarios[label] = {
            "demand_tokens_per_s": {r: round(d * scale) for r, _, d in REGIONS},
            "rows": {name: _run(f, settle, scale) for name, (f, settle) in variants.items()},
        }
    return {
        "limit_tokens_per_s": LIMIT.rate,
        "store_rtt_ms": {r: rtt * 1000 for r, rtt, _ in REGIONS},
        "scenarios": scenarios,
    }
