"""Placement, admission and overload: the same traffic through each routing policy."""
from __future__ import annotations

import math
from typing import Any

from ..router import RouterConfig
from ..stats import summarize
from ..types import Outcome, Priority
from ..workload import RateFn, WorkloadSpec, generate, piecewise
from .common import Cluster, simulate

REPLICAS = 4
DURATION = 300.0


def spec(rate: float | RateFn, **kw: Any) -> WorkloadSpec:
    base: dict[str, Any] = {"duration_s": DURATION, "rate": rate, "seed": 3,
                            "system_prompts": 120, "system_len": (1000, 4000)}
    base.update(kw)
    return WorkloadSpec(**base)


def configs() -> dict[str, RouterConfig]:
    return {
        "round_robin": RouterConfig.baseline("round_robin"),
        "least_outstanding": RouterConfig.baseline("least_outstanding"),
        "p2c": RouterConfig.baseline("p2c"),
        "consistent_hash": RouterConfig.baseline("consistent_hash"),
        "prefix_affinity": RouterConfig.baseline("prefix_affinity"),
        "servemesh_no_queue": RouterConfig(admission=False, router_queue=False, max_attempts=1,
                                           first_token_timeout_floor_s=None),
        "servemesh": RouterConfig(),
    }


def row(outs: list[Outcome], cluster: Cluster, duration: float) -> dict[str, Any]:
    s = summarize(outs, duration)
    everything = summarize(outs, duration, None)
    batch = summarize(outs, duration, Priority.BATCH)
    return {
        "slo_attainment": round(s["slo_attainment"], 4),
        "goodput_rps": round(s["goodput_rps"], 2),
        "ttft_p50_s": round(s["ttft_p50"], 3),
        "ttft_p99_s": round(s["ttft_p99"], 3),
        "tpot_p50_ms": round(s["tpot_p50"] * 1000, 1),
        "prefix_hit": round(everything["prefix_hit"], 3),
        "refused": round(s["refused"], 4),
        "prefill_mtok": round(cluster.prefill_tokens() / 1e6, 2),
        "batch_done": round(batch["served"] / batch["requests"], 3) if batch["requests"] else None,
    }


def placement() -> dict[str, Any]:
    out: dict[str, Any] = {"replicas": REPLICAS, "duration_s": DURATION, "loads": {}}
    for label, rate in (("steady", 20.0), ("heavy", 24.0)):
        reqs = generate(spec(rate))
        rows = {}
        for name, cfg in configs().items():
            outs, cluster = simulate(cfg, reqs, REPLICAS)
            rows[name] = row(outs, cluster, DURATION)
        out["loads"][label] = {"rate_rps": rate, "requests": len(reqs), "rows": rows}
    return out


def index_modes() -> dict[str, Any]:
    reqs = generate(spec(24.0))
    variants = {
        "none": RouterConfig(index_mode="none"),
        "approx_static": RouterConfig(adapt_index=False),
        "approx_adaptive": RouterConfig(),
        "precise_events": RouterConfig(index_mode="precise"),
    }
    rows = {}
    for name, cfg in variants.items():
        outs, cluster = simulate(cfg, reqs, REPLICAS)
        rows[name] = row(outs, cluster, DURATION)
    return {"rate_rps": 24.0, "rows": rows}


SPIKE = (120.0, 180.0)
BASE_RPS, SPIKE_RPS = 16.0, 40.0


def _recovery(outs: list[Outcome], start: float, bin_s: float = 10.0) -> float:
    """Seconds after the spike ends until a 10 s window of arrivals meets the SLO at
    95% again."""
    bins: dict[int, list[bool]] = {}
    for o in outs:
        if o.priority == Priority.INTERACTIVE and o.arrival >= start:
            bins.setdefault(int((o.arrival - start) // bin_s), []).append(o.slo_met)
    for b in sorted(bins):
        vals = bins[b]
        if vals and sum(vals) / len(vals) >= 0.95:
            return b * bin_s
    return math.inf


def overload() -> dict[str, Any]:
    duration = 420.0
    profile = piecewise([(0, BASE_RPS), (SPIKE[0], BASE_RPS), (SPIKE[0] + 1, SPIKE_RPS),
                         (SPIKE[1], SPIKE_RPS), (SPIKE[1] + 1, BASE_RPS), (duration, BASE_RPS)])
    reqs = generate(spec(profile, peak_rate=SPIKE_RPS, duration_s=duration))
    rows = {}
    for name in ("least_outstanding", "prefix_affinity", "servemesh"):
        cfg = configs()[name]
        outs, cluster = simulate(cfg, reqs, REPLICAS)
        spike = [o for o in outs if SPIKE[0] <= o.arrival < SPIKE[1]]
        after = [o for o in outs if SPIKE[1] <= o.arrival < SPIKE[1] + 120]
        r = row(outs, cluster, duration)
        r["spike_attainment"] = round(summarize(spike, SPIKE[1] - SPIKE[0])["slo_attainment"], 4)
        r["after_spike_attainment"] = round(summarize(after, 120)["slo_attainment"], 4)
        rec = _recovery(outs, SPIKE[1])
        r["recovery_s"] = rec if math.isfinite(rec) else None
        rows[name] = r
    return {"requests": len(reqs), "spike": {"from_s": SPIKE[0], "to_s": SPIKE[1],
                                             "rate_rps": SPIKE_RPS, "base_rps": BASE_RPS},
            "rows": rows}
