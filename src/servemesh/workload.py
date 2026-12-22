"""Deterministic synthetic workloads shaped like production chat traffic.

* **Shared system prompts.** Each conversation belongs to one application, picked
  with Zipf popularity, and every turn starts with that application's long system
  prompt: the main source of cross-user prefix reuse.
* **Multi-turn conversations.** Turn *k*'s prompt is the system prompt plus the whole
  history, so each turn extends the previous turn's prefix.
* **Batch jobs.** Long, unique documents (summaries, extraction) at low priority, with
  loose deadlines and no reuse.
* **LoRA adapters.** Optionally an application uses a fine-tuned adapter, picked with
  Zipf popularity, which also roots its prefix hashes (KV differs per adapter).

Arrival times are fixed in advance (open loop), so every policy sees exactly the same
requests and differences in the results come from the router alone.
"""
from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable
from dataclasses import dataclass

from .prefix import blocks_from_segments, root_hash
from .types import Priority, Request

RateFn = Callable[[float], float]


@dataclass
class WorkloadSpec:
    duration_s: float = 600.0
    rate: float | RateFn = 20.0
    """Interactive requests per second (turns, not conversations); may vary with time."""
    peak_rate: float | None = None
    """Upper bound of ``rate`` when it is a function (used for thinning)."""
    model: str = "base"
    system_prompts: int = 24
    system_len: tuple[int, int] = (600, 2400)
    zipf_s: float = 1.0
    mean_turns: float = 3.0
    max_turns: int = 8
    think_mean_s: float = 12.0
    user_len: tuple[int, int] = (30, 300)
    output_len: tuple[int, int] = (40, 400)
    batch_rate: float = 0.5
    batch_prompt_len: tuple[int, int] = (1500, 4000)
    batch_output_len: tuple[int, int] = (150, 500)
    adapters: int = 0
    adapter_frac: float = 0.0
    adapter_zipf_s: float = 1.1
    tenants: int = 4
    seed: int = 1


def _zipf_weights(n: int, s: float) -> list[float]:
    return [1.0 / (i ** s) for i in range(1, n + 1)]


def piecewise(points: list[tuple[float, float]]) -> RateFn:
    """Linear interpolation through ``(time, rate)`` points, flat outside them."""
    pts = sorted(points)

    def rate(t: float) -> float:
        if t <= pts[0][0]:
            return pts[0][1]
        for (t0, r0), (t1, r1) in itertools.pairwise(pts):
            if t <= t1:
                return r0 + (r1 - r0) * (t - t0) / (t1 - t0)
        return pts[-1][1]

    return rate


def generate(spec: WorkloadSpec) -> list[Request]:
    rng = random.Random(spec.seed)
    seg_ids = itertools.count(1_000_000)
    sys_lens = [rng.randint(*spec.system_len) for _ in range(spec.system_prompts)]
    sys_weights = _zipf_weights(spec.system_prompts, spec.zipf_s)
    adapter_names = [f"adapter-{i:02d}" for i in range(spec.adapters)]
    adapter_weights = _zipf_weights(spec.adapters, spec.adapter_zipf_s) if spec.adapters else []
    if callable(spec.rate):
        if spec.peak_rate is None:
            raise ValueError("peak_rate is required when rate is a function")
        peak = spec.peak_rate
    else:
        peak = spec.rate
    rate_fn: RateFn = spec.rate if callable(spec.rate) else (lambda _t: peak)
    out: list[Request] = []
    n_req = itertools.count()
    n_conv = itertools.count()

    # Interactive conversations (Poisson starts, thinned to the rate profile).
    t = 0.0
    conv_rate = peak / spec.mean_turns
    while conv_rate > 0:
        t += rng.expovariate(conv_rate)
        if t >= spec.duration_s:
            break
        if rng.random() * peak > rate_fn(t):
            continue
        conv = next(n_conv)
        app = rng.choices(range(spec.system_prompts), weights=sys_weights)[0]
        adapter = None
        if adapter_names and rng.random() < spec.adapter_frac:
            adapter = rng.choices(adapter_names, weights=adapter_weights)[0]
        tenant = f"tenant-{app % spec.tenants}"
        root = root_hash(spec.model, adapter)
        turns = 1
        while turns < spec.max_turns and rng.random() > 1.0 / spec.mean_turns:
            turns += 1
        history: list[tuple[int, int]] = [(app + 1, sys_lens[app])]
        at = t
        for _ in range(turns):
            history.append((next(seg_ids), rng.randint(*spec.user_len)))
            output = rng.randint(*spec.output_len)
            if at < spec.duration_s:
                out.append(Request(
                    id=f"r{next(n_req)}", tenant=tenant, model=spec.model,
                    prompt_tokens=sum(n for _, n in history), max_tokens=max(512, output),
                    blocks=blocks_from_segments(root, history), adapter=adapter,
                    segments=tuple(history),
                    priority=Priority.INTERACTIVE, arrival=at, session=f"c{conv}",
                    output_tokens=output,
                ))
            history.append((next(seg_ids), output))
            at += 0.5 + output * 0.03 + rng.expovariate(1.0 / spec.think_mean_s)

    # Batch jobs: one shared instruction, then a unique document.
    t = 0.0
    batch_root = root_hash(spec.model, None)
    while spec.batch_rate > 0:
        t += rng.expovariate(spec.batch_rate)
        if t >= spec.duration_s:
            break
        doc = (next(seg_ids), rng.randint(*spec.batch_prompt_len))
        segments = [(0, 200), doc]
        output = rng.randint(*spec.batch_output_len)
        out.append(Request(
            id=f"r{next(n_req)}", tenant="tenant-batch", model=spec.model,
            prompt_tokens=sum(n for _, n in segments), max_tokens=max(1024, output),
            blocks=blocks_from_segments(batch_root, segments), priority=Priority.BATCH,
            segments=tuple(segments),
            arrival=t, output_tokens=output,
        ))

    out.sort(key=lambda r: r.arrival)
    return out


def describe(requests: list[Request]) -> dict[str, float]:
    if not requests:
        return {"requests": 0}
    span = max(r.arrival for r in requests) - min(r.arrival for r in requests)
    inter = [r for r in requests if r.priority == Priority.INTERACTIVE]
    return {
        "requests": len(requests),
        "interactive": len(inter),
        "batch": len(requests) - len(inter),
        "rate_rps": round(len(requests) / span, 2) if span > 0 else math.nan,
        "mean_prompt_tokens": round(sum(r.prompt_tokens for r in requests) / len(requests), 1),
        "mean_output_tokens": round(
            sum(r.output_tokens or 0 for r in requests) / len(requests), 1),
    }
