from __future__ import annotations

import itertools

from servemesh.bench.common import simulate
from servemesh.bench.ratelimit import ratelimit
from servemesh.bench.routing import configs, spec
from servemesh.bench.run import gate, markdown
from servemesh.loadtest import messages_for, segment_text
from servemesh.prefix import blocks_from_text, canonical_prompt, root_hash
from servemesh.stats import quantile, summarize
from servemesh.types import Priority
from servemesh.workload import WorkloadSpec, describe, generate, piecewise


def test_workload_is_deterministic_and_shaped():
    a = generate(WorkloadSpec(duration_s=60, rate=10, seed=1))
    b = generate(WorkloadSpec(duration_s=60, rate=10, seed=1))
    assert [(r.id, r.arrival, r.blocks) for r in a] == [(r.id, r.arrival, r.blocks) for r in b]
    assert all(x.arrival <= y.arrival for x, y in itertools.pairwise(a))
    d = describe(a)
    assert d["batch"] > 0 and d["interactive"] > d["batch"]
    turns = {}
    for r in a:
        if r.session:
            turns.setdefault(r.session, []).append(r)
    multi = next(v for v in turns.values() if len(v) > 1)
    # Each turn's prompt extends the previous turn's prompt.
    assert multi[1].blocks[: len(multi[0].blocks)] == multi[0].blocks


def test_piecewise_rate():
    f = piecewise([(0, 10), (10, 20)])
    assert f(-1) == 10 and f(5) == 15 and f(99) == 20


def test_rendered_text_preserves_prefix_sharing():
    reqs = generate(WorkloadSpec(duration_s=120, rate=10, seed=2, system_prompts=2))
    by_app = {}
    for r in reqs:
        if r.priority == Priority.INTERACTIVE:
            by_app.setdefault(r.segments[0], []).append(r)
    group = next(v for v in by_app.values() if len(v) > 1)
    root = root_hash("base", None)
    t1 = canonical_prompt(messages_for(group[0]))
    t2 = canonical_prompt(messages_for(group[1]))
    b1, b2 = blocks_from_text(root, t1), blocks_from_text(root, t2)
    system_blocks = len(segment_text(*group[0].segments[0])) // 64
    assert b1[: system_blocks - 1] == b2[: system_blocks - 1]


def test_quantile_and_summary():
    assert quantile([1, 2, 3, 4], 0.5) == 2.5
    assert quantile([], 0.5) != quantile([], 0.5)  # NaN


def test_slo_routing_beats_load_balancing_at_heavy_load():
    reqs = generate(spec(24.0, duration_s=120.0))
    results = {}
    for name in ("least_outstanding", "servemesh"):
        outs, _ = simulate(configs()[name], reqs, 4)
        results[name] = summarize(outs, 120.0)
    assert results["servemesh"]["slo_attainment"] > results["least_outstanding"]["slo_attainment"]
    assert results["servemesh"]["prefix_hit"] > results["least_outstanding"]["prefix_hit"]


def test_ratelimit_suite_passes_its_gate_and_renders():
    results = {"ratelimit": ratelimit()}
    checks = gate(results)
    assert checks and all(c["passed"] for c in checks), checks
    md = markdown({"results": results, "gate": checks, "seconds": 1.0})
    assert "Global rate limit, over limit" in md
