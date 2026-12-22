"""Autoscaling policies for inference replicas.

The usual signal, accelerator utilization, is the wrong one for LLM serving. With
continuous batching an engine runs a forward pass whenever any sequence is active, so
it reports close to 100% busy at a fraction of its capacity: a utilization target
scales to the maximum and stays there. Queue depth is a better signal but a late one;
it only grows once replicas are already saturated, and new replicas take a minute or
more to load weights.

``SLOAware`` scales on **demand measured in engine-seconds**: the prefill and decode
work arriving per second, estimated from the router's token counters and the replica
cost model, divided by a target utilization. That number moves as soon as traffic
moves, before any queue forms. A latency guard adds a replica when observed TTFT
approaches the SLO, and scale-down waits out a stabilization window so a dip does not
release replicas the next minute needs.

All policies share the same controller: scale up at once, scale down to the largest
recommendation seen within the policy's window (the Kubernetes HPA's stabilization
rule), within ``[min, max]``.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from .engine import EngineProfile
from .router import RouterStats


@dataclass
class Signals:
    t: float
    ready: int
    starting: int
    busy_fraction: float
    """Mean share of wall time the ready engines spent running steps."""
    queued: int
    inflight: int
    work_rate: float
    """Engine-seconds of work arriving per second (see ``WorkMeter``)."""
    ttft_p90: float | None
    slo_ttft_s: float


class ScalePolicy:
    name = "base"
    down_window_s = 300.0

    def recommend(self, s: Signals) -> int:
        raise NotImplementedError


class GpuUtilization(ScalePolicy):
    """HPA on utilization: ``ceil(current * utilization / target)`` with 10% tolerance."""

    name = "gpu_util"

    def __init__(self, target: float = 0.6, tolerance: float = 0.1) -> None:
        self.target = target
        self.tolerance = tolerance

    def recommend(self, s: Signals) -> int:
        ratio = s.busy_fraction / self.target
        if abs(ratio - 1.0) <= self.tolerance:
            return s.ready
        return math.ceil(s.ready * ratio)


class QueueDepth(ScalePolicy):
    """HPA on requests in the system (queued plus in flight) per replica."""

    name = "queue_depth"

    def __init__(self, target_per_replica: int = 48) -> None:
        self.target = target_per_replica

    def recommend(self, s: Signals) -> int:
        return math.ceil((s.queued + s.inflight) / self.target)


class SLOAware(ScalePolicy):
    name = "slo"
    down_window_s = 180.0

    def __init__(self, target_utilization: float = 0.75, guard: float = 0.8) -> None:
        self.target = target_utilization
        self.guard = guard

    def recommend(self, s: Signals) -> int:
        want = math.ceil(s.work_rate / self.target)
        late = s.ttft_p90 is not None and s.ttft_p90 > self.guard * s.slo_ttft_s
        if late or s.queued > 0:
            want = max(want, s.ready + s.starting + 1)
        return want


def make_scale_policy(name: str) -> ScalePolicy:
    if name == "gpu_util":
        return GpuUtilization()
    if name == "queue_depth":
        return QueueDepth()
    if name == "slo":
        return SLOAware()
    raise ValueError(f"unknown scaling policy {name!r}")


class Autoscaler:
    def __init__(self, policy: ScalePolicy, min_replicas: int, max_replicas: int) -> None:
        if not 0 < min_replicas <= max_replicas:
            raise ValueError("need 0 < min_replicas <= max_replicas")
        self.policy = policy
        self.min = min_replicas
        self.max = max_replicas
        self._history: deque[tuple[float, int]] = deque()

    def desired(self, s: Signals) -> int:
        rec = max(self.min, min(self.max, self.policy.recommend(s)))
        self._history.append((s.t, rec))
        while self._history and self._history[0][0] < s.t - self.policy.down_window_s:
            self._history.popleft()
        current = s.ready + s.starting
        if rec >= current:
            return rec
        return max(r for _, r in self._history)


class WorkMeter:
    """Engine-seconds of demand per second, estimated from router counters.

    Prefill work is the uncached share of arriving prompt tokens (the observed hit
    rate) at the profile's prefill cost. Decode work is arriving requests times the
    mean observed output length, at the per-token cost of a sequence in a half-full
    batch. The result is smoothed with an exponential moving average.
    """

    def __init__(self, profile: EngineProfile, tau_s: float = 45.0,
                 default_output: float = 200.0) -> None:
        self.p = profile
        self.tau_s = tau_s
        self.default_output = default_output
        self.rate = 0.0
        self._last: tuple[int, int] | None = None

    def update(self, stats: RouterStats, dt: float) -> float:
        cur = (stats.arrived, stats.arrived_prompt_tokens)
        if self._last is None or dt <= 0:
            self._last = cur
            return self.rate
        d_req = cur[0] - self._last[0]
        d_prompt = cur[1] - self._last[1]
        self._last = cur
        hit = (stats.cached_tokens / stats.started_prompt_tokens
               if stats.started_prompt_tokens else 0.0)
        out = stats.output_tokens / stats.completed if stats.completed else self.default_output
        batch = max(1, self.p.max_num_seqs // 2)
        per_token = self.p.decode_s_per_seq + self.p.step_base_s / batch
        work = d_prompt * (1 - hit) * self.p.prefill_s_per_token + d_req * out * per_token
        instant = work / dt
        w = 1 - math.exp(-dt / self.tau_s)
        self.rate += w * (instant - self.rate)
        return self.rate
