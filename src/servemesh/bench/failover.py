"""Replica failures: one replica refuses connections, another hangs without answering."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..router import RouterConfig
from ..workload import generate
from .common import Cluster, simulate
from .routing import DURATION, REPLICAS, row, spec


def _faults(cluster: Cluster) -> list[tuple[float, Callable[[], Any]]]:
    down, hang = cluster.replicas[1], cluster.replicas[2]
    return [
        (60.0, lambda: down.set_fault("down")),
        (180.0, lambda: down.set_fault(None)),
        (120.0, lambda: hang.set_fault("hang")),
        (240.0, lambda: hang.set_fault(None)),
    ]


def failover() -> dict[str, Any]:
    reqs = generate(spec(14.0, seed=9))
    variants = {
        "least_outstanding": RouterConfig.baseline("least_outstanding"),
        "servemesh": RouterConfig(),
    }
    rows = {}
    for name, cfg in variants.items():
        outs, cluster = simulate(cfg, reqs, REPLICAS, events=_faults)
        r = row(outs, cluster, DURATION)
        n = len(outs)
        r["succeeded"] = round(sum(o.status == "ok" for o in outs) / n, 4)
        r["failed_requests"] = sum(o.status in ("failed", "error") for o in outs)
        r["stuck_requests"] = sum(o.status == "ok" and o.ttft is not None and o.ttft > 60
                                  for o in outs)
        r["retried"] = sum(o.attempts > 1 for o in outs)
        rows[name] = r
    return {"faults": ["r1 refuses connections 60-180 s", "r2 hangs 120-240 s"],
            "rate_rps": 14.0, "requests": len(reqs), "rows": rows}
