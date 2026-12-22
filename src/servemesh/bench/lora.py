"""Multi-adapter serving: 24 LoRA adapters over four replicas with eight adapter slots
each, so placement decides whether adapters stay resident or thrash."""
from __future__ import annotations

from typing import Any

from ..engine import EngineProfile
from ..stats import summarize
from ..workload import generate
from .common import simulate
from .routing import DURATION, REPLICAS, configs, row, spec

ADAPTERS, SLOTS, RATE = 24, 8, 14.0


def lora() -> dict[str, Any]:
    profile = EngineProfile(max_loras=SLOTS)
    reqs = generate(spec(RATE, adapters=ADAPTERS, adapter_frac=0.8, seed=5))
    rows = {}
    for name in ("least_outstanding", "consistent_hash", "prefix_affinity", "servemesh"):
        outs, cluster = simulate(configs()[name], reqs, REPLICAS, profile=profile)
        r = row(outs, cluster, DURATION)
        r["adapter_loads"] = cluster.lora_loads()
        r["adapter_load_stall_s"] = round(cluster.lora_loads()
                                          * cluster.replicas[0].profile.lora_load_s, 1)
        s = summarize(outs, DURATION)
        r["ttft_p99_s"] = round(s["ttft_p99"], 3)
        rows[name] = r
    return {"adapters": ADAPTERS, "slots_per_replica": SLOTS, "rate_rps": RATE, "rows": rows}
