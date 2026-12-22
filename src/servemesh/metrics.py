"""Prometheus metrics for the HTTP router.

Counters and histograms are updated as requests finish; gauges are read from the
router's live state at scrape time by a custom collector, so they are never stale.
Metric names follow Prometheus conventions; the per-request span attributes in
``server.py`` follow the OpenTelemetry GenAI semantic conventions.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator

from prometheus_client import CollectorRegistry, Counter, Histogram
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

from .clock import now
from .router import Router
from .types import Outcome

_TTFT_BUCKETS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0)
_TPOT_BUCKETS = (0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0)


class _RouterCollector(Collector):
    def __init__(self, router: Router, degraded: Callable[[], bool]) -> None:
        self.router = router
        self.degraded = degraded

    def collect(self) -> Iterator[GaugeMetricFamily]:
        r = self.router
        yield GaugeMetricFamily("servemesh_queue_depth",
                                "Requests waiting in the router queue", value=r.queue_depth)
        yield GaugeMetricFamily("servemesh_ttft_calibration",
                                "Observed over predicted time to first token", value=r.calibration)
        yield GaugeMetricFamily("servemesh_ratelimit_degraded",
                                "1 while the shared rate-limit store is unreachable",
                                value=1.0 if self.degraded() else 0.0)
        inflight = GaugeMetricFamily("servemesh_replica_inflight", "Requests in flight",
                                     labels=["replica"])
        pending = GaugeMetricFamily("servemesh_replica_pending_prefill_tokens",
                                    "Dispatched prompt tokens not yet prefilled",
                                    labels=["replica"])
        healthy = GaugeMetricFamily("servemesh_replica_healthy", "0 while ejected",
                                    labels=["replica"])
        cached = GaugeMetricFamily("servemesh_replica_index_blocks",
                                   "Prefix blocks the router believes are cached",
                                   labels=["replica"])
        t = now()
        for v in r.views.values():
            inflight.add_metric([v.id], v.inflight)
            pending.add_metric([v.id], v.pending_prefill)
            healthy.add_metric([v.id], 0.0 if t < v.eject_until else 1.0)
            cached.add_metric([v.id], len(v.index))
        yield inflight
        yield pending
        yield healthy
        yield cached


class Metrics:
    def __init__(self, router: Router, degraded: Callable[[], bool] = lambda: False) -> None:
        self.registry = CollectorRegistry()
        reg = self.registry
        self.requests = Counter("servemesh_requests", "Requests by outcome",
                                ["priority", "outcome"], registry=reg)
        self.slo_met = Counter("servemesh_slo_met", "Requests that met their SLO",
                               ["priority"], registry=reg)
        self.ttft = Histogram("servemesh_ttft_seconds", "Time to first token from arrival",
                              ["priority"], buckets=_TTFT_BUCKETS, registry=reg)
        self.tpot = Histogram("servemesh_tpot_seconds", "Mean time per output token",
                              ["priority"], buckets=_TPOT_BUCKETS, registry=reg)
        self.prompt_tokens = Counter("servemesh_prompt_tokens", "Prompt tokens served",
                                     registry=reg)
        self.cached_tokens = Counter("servemesh_cached_prompt_tokens",
                                     "Prompt tokens served from replica prefix caches",
                                     registry=reg)
        self.output_tokens = Counter("servemesh_output_tokens", "Output tokens", registry=reg)
        self.rate_limited = Counter("servemesh_rate_limited", "Requests refused by rate limits",
                                    ["tenant"], registry=reg)
        reg.register(_RouterCollector(router, degraded))

    def record(self, out: Outcome) -> None:
        prio = out.priority.name.lower()
        self.requests.labels(prio, out.status).inc()
        if out.slo_met:
            self.slo_met.labels(prio).inc()
        if out.ttft is not None:
            self.ttft.labels(prio).observe(out.ttft)
        tpot = out.tpot
        if tpot is not None:
            self.tpot.labels(prio).observe(tpot)
        if out.status == "ok":
            self.prompt_tokens.inc(out.prompt_tokens)
            self.cached_tokens.inc(out.cached_tokens)
            self.output_tokens.inc(out.output_tokens)
