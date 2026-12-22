"""Run the suites, check the gate, write ``benchmark.json`` and ``benchmark.md``."""
from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .autoscale import autoscale
from .failover import failover
from .lora import lora
from .ratelimit import ratelimit
from .routing import index_modes, overload, placement

SUITES: dict[str, Callable[[], dict[str, Any]]] = {
    "placement": placement,
    "index": index_modes,
    "overload": overload,
    "lora": lora,
    "failover": failover,
    "autoscale": autoscale,
    "ratelimit": ratelimit,
}

BASELINES = ("round_robin", "least_outstanding", "p2c", "consistent_hash", "prefix_affinity")


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def gate(results: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if "placement" in results:
        for load, need in (("steady", 0.98), ("heavy", 0.85)):
            rows = results["placement"]["loads"][load]["rows"]
            ours = rows["servemesh"]["slo_attainment"]
            best = max(rows[b]["slo_attainment"] for b in BASELINES)
            out.append(_check(f"placement/{load}", ours >= need and ours >= best,
                              f"servemesh {ours:.3f} (need >= {need}), best baseline {best:.3f}"))
    if "index" in results:
        rows = results["index"]["rows"]
        a, s = rows["approx_adaptive"], rows["approx_static"]
        out.append(_check("index/adaptive", a["slo_attainment"] > s["slo_attainment"],
                          f"adaptive {a['slo_attainment']:.3f} vs static "
                          f"{s['slo_attainment']:.3f} attainment"))
    if "overload" in results:
        rows = results["overload"]["rows"]
        ours = rows["servemesh"]
        rec = ours["recovery_s"]
        others = [r["recovery_s"] for n, r in rows.items() if n != "servemesh"]
        best = min((r for r in others if r is not None), default=None)
        best_att = max(r["slo_attainment"] for n, r in rows.items() if n != "servemesh")
        out.append(_check("overload/recovery",
                          rec is not None and rec <= 90 and (best is None or rec * 2 <= best)
                          and ours["slo_attainment"] > best_att + 0.2,
                          f"recovers in {rec} s (best baseline {best}); attainment "
                          f"{ours['slo_attainment']:.3f} vs best baseline {best_att:.3f}"))
    if "lora" in results:
        rows = results["lora"]["rows"]
        ours = rows["servemesh"]
        fewest = min(r["adapter_loads"] for n, r in rows.items() if n != "servemesh")
        best_att = max(r["slo_attainment"] for n, r in rows.items() if n != "servemesh")
        out.append(_check("lora/placement", ours["adapter_loads"] <= 0.8 * fewest
                          and ours["slo_attainment"] > best_att,
                          f"{ours['adapter_loads']} adapter loads (fewest baseline {fewest}); "
                          f"attainment {ours['slo_attainment']:.3f} vs {best_att:.3f}"))
    if "failover" in results:
        rows = results["failover"]["rows"]
        ours, lo = rows["servemesh"], rows["least_outstanding"]
        total = results["failover"]["requests"]
        out.append(_check("failover/errors",
                          ours["failed_requests"] <= 0.01 * total and ours["stuck_requests"] == 0,
                          f"{ours['failed_requests']} failed of {total} (baseline "
                          f"{lo['failed_requests']}), {ours['stuck_requests']} stuck"))
    if "autoscale" in results:
        rows = results["autoscale"]["rows"]
        ours, util, queue = rows["slo"], rows["gpu_util"], rows["queue_depth"]
        out.append(_check("autoscale/cost",
                          ours["slo_attainment"] >= 0.98
                          and ours["slo_attainment"] >= queue["slo_attainment"]
                          and ours["replica_hours"] <= 0.5 * util["replica_hours"],
                          f"slo {ours['slo_attainment']:.3f} at {ours['replica_hours']} "
                          f"replica-h; gpu_util {util['replica_hours']} replica-h; queue_depth "
                          f"{queue['slo_attainment']:.3f} at {queue['replica_hours']} replica-h"))
    if "ratelimit" in results:
        sc = results["ratelimit"]["scenarios"]
        over, under = sc["over_limit"]["rows"]["leased"], sc["under_limit"]["rows"]
        out.append(_check("ratelimit/bound", 0.9 <= over["admitted_vs_limit"] <= 1.01,
                          f"leased admits {over['admitted_vs_limit']:.3f}x the limit"))
        out.append(_check("ratelimit/calls",
                          under["leased"]["store_calls_per_request"]
                          <= 0.25 * under["central"]["store_calls_per_request"],
                          f"{under['leased']['store_calls_per_request']} vs "
                          f"{under['central']['store_calls_per_request']} store calls/request"))
    return out


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        if math.isinf(v):
            return "inf"
        return f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) < 1000 else f"{v:,.0f}"
    if isinstance(v, dict):
        return ", ".join(f"{k} {_fmt(x)}" for k, x in v.items())
    return str(v)


def _table(rows: dict[str, dict[str, Any]]) -> str:
    cols: list[str] = []
    for r in rows.values():
        for k in r:
            if k not in cols:
                cols.append(k)
    lines = ["| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, r in rows.items():
        lines.append(f"| {name} | " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
    return "\n".join(lines)


def markdown(report: dict[str, Any]) -> str:
    res = report["results"]
    parts = ["# ServeMesh benchmark", "",
             f"Simulated, deterministic. Took {report['seconds']:.0f} s of wall time.", ""]
    parts += ["## Gate", ""]
    parts += [f"- {'PASS' if g['passed'] else 'FAIL'} `{g['name']}`: {g['detail']}"
              for g in report["gate"]]
    if "placement" in res:
        for load, d in res["placement"]["loads"].items():
            parts += ["", f"## Placement, {load} load ({d['rate_rps']} req/s, "
                      f"{d['requests']} requests, 4 replicas)", "", _table(d["rows"])]
    if "index" in res:
        parts += ["", "## Prefix index (heavy load)", "", _table(res["index"]["rows"])]
    if "overload" in res:
        sp = res["overload"]["spike"]
        parts += ["", f"## Overload spike ({sp['base_rps']:g} -> {sp['rate_rps']:g} -> "
                  f"{sp['base_rps']:g} req/s)", "",
                  _table(res["overload"]["rows"])]
    if "lora" in res:
        lo = res["lora"]
        parts += ["", f"## LoRA adapters ({lo['adapters']} adapters, {lo['slots_per_replica']} "
                  "slots per replica)", "",
                  _table(res["lora"]["rows"])]
    if "failover" in res:
        parts += ["", "## Failover (" + "; ".join(res["failover"]["faults"]) + ")", "",
                  _table(res["failover"]["rows"])]
    if "autoscale" in res:
        parts += ["", "## Autoscaling (30 min, ramp and spike, 90 s cold start)", "",
                  _table(res["autoscale"]["rows"])]
    if "ratelimit" in res:
        for label, d in res["ratelimit"]["scenarios"].items():
            parts += ["", f"## Global rate limit, {label.replace('_', ' ')}", "",
                      _table(d["rows"])]
    return "\n".join(parts) + "\n"


def run_all(out_dir: Path, suites: list[str] | None = None) -> dict[str, Any]:
    names = suites or list(SUITES)
    unknown = set(names) - set(SUITES)
    if unknown:
        raise ValueError(f"unknown suites: {sorted(unknown)}")
    t0 = time.time()
    results = {name: SUITES[name]() for name in names}
    report = {"results": results, "gate": gate(results), "seconds": round(time.time() - t0, 1)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    (out_dir / "benchmark.md").write_text(markdown(report))
    return report
