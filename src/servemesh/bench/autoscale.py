"""Autoscaling: a 30-minute day with a ramp, a spike and a quiet tail.

New replicas bill from the moment they are requested and serve only after a cold start
(loading weights); removed replicas drain their streams before they stop billing.
"""
from __future__ import annotations

import asyncio
import contextlib
import itertools
from typing import Any

from ..autoscale import Autoscaler, Signals, WorkMeter, make_scale_policy
from ..clock import now, run_virtual
from ..engine import EngineProfile
from ..replica import SimReplica
from ..router import Router, RouterConfig
from ..stats import quantile, summarize
from ..types import Outcome, Priority
from ..workload import WorkloadSpec, generate, piecewise
from .common import replay

DURATION = 1800.0
SPIKE = (900.0, 1020.0)
INTERVAL = 15.0
MIN_REPLICAS, MAX_REPLICAS = 2, 12


def traffic() -> WorkloadSpec:
    rate = piecewise([(0, 6), (600, 20), (SPIKE[0], 20), (SPIKE[0] + 30, 30),
                      (SPIKE[1], 30), (SPIKE[1] + 60, 14), (1500, 14), (DURATION, 5)])
    return WorkloadSpec(duration_s=DURATION, rate=rate, peak_rate=30.0, seed=11,
                        system_prompts=120, system_len=(1000, 4000))


def run_policy(policy: str, requests: list[Any], profile: EngineProfile) -> dict[str, Any]:
    async def main() -> dict[str, Any]:
        router = Router(RouterConfig())
        loop = asyncio.get_running_loop()
        ids = itertools.count()
        replicas: dict[str, SimReplica] = {}
        starting = 0
        billed = 0.0
        peak = 0
        ttfts: list[float] = []

        def collect(o: Outcome) -> None:
            if o.priority == Priority.INTERACTIVE and o.ttft is not None:
                ttfts.append(o.ttft)

        router.on_outcome = collect

        def launch() -> None:
            rep = SimReplica(f"r{next(ids)}", profile=profile)
            replicas[rep.id] = rep
            router.add_replica(rep)

        def ready() -> None:
            nonlocal starting
            starting -= 1
            launch()

        async def retire(rid: str) -> None:
            await router.drain(rid)
            await replicas.pop(rid).close()

        for _ in range(MIN_REPLICAS):
            launch()
        scaler = Autoscaler(make_scale_policy(policy), MIN_REPLICAS, MAX_REPLICAS)
        meter = WorkMeter(profile)
        meter.update(router.stats, INTERVAL)
        last_busy: dict[str, float] = {}

        async def control() -> None:
            nonlocal starting, billed, peak
            while True:
                await asyncio.sleep(INTERVAL)
                billed += (len(router.views) + starting) * INTERVAL
                active = [v for v in router.views.values() if not v.draining]
                busy = []
                for v in active:
                    rep = replicas[v.id]
                    prev = last_busy.get(v.id, rep.engine.stats.busy_s)
                    busy.append(min(1.0, (rep.engine.stats.busy_s - prev) / INTERVAL))
                    last_busy[v.id] = rep.engine.stats.busy_s
                sig = Signals(
                    t=now(), ready=len(active), starting=starting,
                    busy_fraction=sum(busy) / len(busy) if busy else 0.0,
                    queued=router.queue_depth, inflight=router.inflight,
                    work_rate=meter.update(router.stats, INTERVAL),
                    ttft_p90=quantile(ttfts, 0.9) if ttfts else None,
                    slo_ttft_s=router.cfg.slos[Priority.INTERACTIVE].ttft_s,
                )
                ttfts.clear()
                want = scaler.desired(sig)
                have = len(active) + starting
                if want > have:
                    for _ in range(want - have):
                        starting += 1
                        loop.call_later(profile.cold_start_s, ready)
                elif want < have:
                    surplus = min(have - want, len(active) - MIN_REPLICAS)
                    for v in sorted(active, key=lambda v: v.added_at)[len(active) - surplus:]:
                        asyncio.create_task(retire(v.id))
                peak = max(peak, len(router.views) + starting)

        ctl = asyncio.create_task(control())
        outs = await replay(router, requests)
        ctl.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await ctl
        for rep in replicas.values():
            await rep.close()
        s = summarize(outs, DURATION)
        spike = summarize([o for o in outs if SPIKE[0] <= o.arrival < SPIKE[1] + 60], 1.0)
        return {
            "replica_hours": round(billed / 3600, 2),
            "peak_replicas": peak,
            "slo_attainment": round(s["slo_attainment"], 4),
            "spike_attainment": round(spike["slo_attainment"], 4),
            "refused": round(s["refused"], 4),
            "ttft_p99_s": round(s["ttft_p99"], 3),
        }

    return run_virtual(main)


def autoscale() -> dict[str, Any]:
    profile = EngineProfile()
    reqs = generate(traffic())
    rows = {name: run_policy(name, reqs, profile) for name in ("gpu_util", "queue_depth", "slo")}
    return {"duration_s": DURATION, "cold_start_s": profile.cold_start_s,
            "replicas": [MIN_REPLICAS, MAX_REPLICAS], "requests": len(reqs), "rows": rows}
