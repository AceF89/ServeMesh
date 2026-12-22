"""The router: admission control, an EDF queue, cache-aware dispatch and failover.

Request path:

1. **Candidates.** Replicas that serve the model, minus draining and ejected ones. If
   every replica is ejected the router ignores ejection rather than failing all traffic
   (the "panic mode" of service-mesh load balancers).
2. **Rank.** The policy orders candidates. Every replica's time to first token is
   predicted either way, because timeouts and admission need it.
3. **Admit.** With admission on, a request whose predicted TTFT already misses its
   deadline is refused at once with ``Retry-After``. Failing fast lets the client go
   elsewhere while there is still time, and stops doomed work from delaying requests
   that can still make it.
4. **Queue.** With the router queue on, a replica only takes new work while its
   un-started prefill is below a bound. Everything else waits in the router, ordered by
   priority and then earliest deadline, instead of in the engines' FIFO queues where
   batch work would block interactive work. A waiter whose deadline passes is shed.
5. **Dispatch and fail over.** A replica that errors, or does not produce a first
   token within an adaptive timeout (a multiple of its own predicted TTFT, with a
   floor), loses the request to the next replica. A refused connection or 5xx ejects
   it at once; timeouts eject it after ``timeouts_to_eject`` in a row, so one slow
   answer under load does not take a healthy replica out. Ejection backs off
   exponentially. A retry skips admission control: the request was already accepted.
   Nothing is retried after the first token has been streamed to the client.
"""
from __future__ import annotations

import asyncio
import heapq
import itertools
import math
from collections import OrderedDict
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass, field
from typing import Any

from .clock import now
from .engine import EngineProfile
from .policies import POLICIES, make_policy
from .prefix import PrefixIndex
from .replica import Replica
from .types import (
    DEFAULT_SLOS,
    SLO,
    Event,
    NoReplica,
    Outcome,
    Priority,
    Rejected,
    ReplicaError,
    Request,
    ServeMeshError,
    Shed,
    Status,
    UpstreamClientError,
    UpstreamFailed,
)


@dataclass
class RouterConfig:
    policy: str = "slo"
    admission: bool = True
    router_queue: bool = True
    index_mode: str = "approx"
    """``none``: no prefix tracking. ``approx``: the router models each replica's cache
    from what it routed there. ``precise``: replicas report KV-cache events."""
    dispatch_horizon_s: float = 0.9
    """With the router queue on, a replica takes new work only while the request's
    predicted time to first token there stays under this horizon (or it is idle)."""
    admission_margin: float = 0.7
    """Admit only if the calibrated TTFT estimate fits within this share of the time
    left before the deadline (below 1.0 trades refusals for fewer late answers)."""
    adapter_homes: int = 2
    """How many replicas each LoRA adapter prefers (``slo`` policy)."""
    max_inflight_factor: float = 1.0
    max_attempts: int = 2
    first_token_timeout_floor_s: float | None = 0.5
    first_token_timeout_factor: float = 4.0
    timeouts_to_eject: int = 2
    eject_base_s: float = 5.0
    eject_max_s: float = 60.0
    cache_fraction: float = 1.0
    """Initial size of an approximate index, as a share of the replica's KV blocks."""
    adapt_index: bool = True
    """Resize approximate indexes from the cached-token counts replicas report (vLLM
    and SGLang return ``usage.prompt_tokens_details.cached_tokens``)."""
    seed: int = 7
    slos: dict[Priority, SLO] = field(default_factory=lambda: dict(DEFAULT_SLOS))

    def __post_init__(self) -> None:
        if self.policy not in POLICIES:
            raise ValueError(f"unknown policy {self.policy!r}")
        if self.index_mode not in ("none", "approx", "precise"):
            raise ValueError(f"unknown index mode {self.index_mode!r}")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

    @classmethod
    def baseline(cls, policy: str, **kw: Any) -> RouterConfig:
        """What a typical load balancer does: rank and send, no admission, no queue,
        one attempt, no first-token timeout."""
        kw.setdefault("index_mode", "approx" if policy == "prefix_affinity" else "none")
        return cls(policy=policy, admission=False, router_queue=False, max_attempts=1,
                   first_token_timeout_floor_s=None, **kw)


class ReplicaView:
    """Router-side state for one replica: load, believed cache contents, health."""

    def __init__(self, replica: Replica, profile: EngineProfile, cfg: RouterConfig) -> None:
        self.replica = replica
        self.id = replica.id
        self.model = replica.model
        self.profile = profile
        self.index_mode = cfg.index_mode
        capacity = (None if cfg.index_mode == "precise"
                    else int(profile.kv_blocks * cfg.cache_fraction))
        self.index = PrefixIndex(capacity)
        self.adapt_index = cfg.adapt_index and cfg.index_mode == "approx"
        self.max_inflight = max(1, math.ceil(profile.max_num_seqs * cfg.max_inflight_factor))
        self.inflight = 0
        self.pending_prefill = 0
        self.decoding = 0
        self.adapters: OrderedDict[str, None] = OrderedDict()
        self.service_s = 4.0
        self.failures = 0
        self.timeouts = 0
        self.eject_until = 0.0
        self.draining = False
        self.dispatched = 0
        self.added_at = now()

    # -- prediction -------------------------------------------------------------------

    def cached_prefix_tokens(self, req: Request) -> int:
        if self.index_mode == "none":
            return 0
        return self.index.match(req.blocks) * self.profile.block_tokens

    def predict(self, req: Request) -> tuple[float, int]:
        """Predicted seconds from dispatch to first token, and the uncached prompt tokens."""
        p = self.profile
        uncached = max(1, req.prompt_tokens - self.cached_prefix_tokens(req))
        work = self.pending_prefill + uncached
        decode = min(self.decoding, p.max_num_seqs)
        per_step = max(1, p.max_batched_tokens - decode)
        steps = math.ceil(work / per_step)
        t = steps * p.step_time(min(work, per_step), decode)
        if req.adapter is not None and req.adapter not in self.adapters:
            t += p.lora_load_s
        excess = self.inflight + 1 - p.max_num_seqs
        if excess > 0:
            t += excess * self.service_s / p.max_num_seqs
        return t, uncached

    def prefill_rate(self) -> float:
        p = self.profile
        decode = min(self.decoding, p.max_num_seqs)
        per_step = max(1, p.max_batched_tokens - decode)
        return per_step / p.step_time(per_step, decode)

    # -- bookkeeping ------------------------------------------------------------------

    def can_take(self, predicted: float, horizon: float) -> bool:
        if self.inflight >= self.max_inflight:
            return False
        return self.pending_prefill == 0 or predicted <= horizon

    def dispatch(self, req: Request, uncached: int) -> None:
        self.inflight += 1
        self.pending_prefill += uncached
        self.dispatched += 1
        if self.index_mode == "approx":
            self.index.touch(req.blocks)
        if req.adapter is not None:
            self.adapters[req.adapter] = None
            self.adapters.move_to_end(req.adapter)
            while len(self.adapters) > self.profile.max_loras:
                self.adapters.popitem(last=False)

    def serves(self, req: Request) -> bool:
        if self.model != req.model:
            return False
        adapters = getattr(self.replica, "adapters", None)
        return req.adapter is None or adapters is None or req.adapter in adapters

    def started(self, uncached: int) -> None:
        self.pending_prefill -= uncached
        self.decoding += 1
        self.failures = 0
        self.timeouts = 0

    def observe_hit(self, predicted_hit: int, observed_hit: int) -> None:
        """Compare the prefix the router expected to be cached with what the replica
        reports it reused."""
        if self.adapt_index and self.index.capacity is not None:
            # The engine's real cache size for prefixes moves with load (running
            # sequences pin blocks) and its LRU order differs from ours, so steer the
            # model with what the replica says it actually reused: remembering too
            # little (observed > predicted) grows the index, too much shrinks it.
            bt = self.profile.block_tokens
            lo, hi = self.profile.kv_blocks // 4, self.profile.kv_blocks * 4
            if observed_hit > predicted_hit + bt:
                self.index.capacity = min(hi, int(self.index.capacity * 1.02) + 1)
            elif observed_hit + bt < predicted_hit:
                self.index.capacity = max(lo, int(self.index.capacity * 0.98))
                self.index.touch(())

    def finished(self, service: float) -> None:
        self.inflight -= 1
        self.decoding -= 1
        self.service_s = 0.95 * self.service_s + 0.05 * service

    def abandoned(self, uncached: int) -> None:
        """Dispatched but never started (failure, timeout or client gone)."""
        self.inflight -= 1
        self.pending_prefill -= uncached

    def eject(self, base: float, cap: float) -> float:
        self.failures += 1
        self.timeouts = 0
        backoff = min(cap, base * 2 ** (self.failures - 1))
        self.eject_until = now() + backoff
        if self.index_mode == "approx":
            self.index.clear()
        return backoff

    def snapshot(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "model": self.model,
            "inflight": self.inflight,
            "pending_prefill": self.pending_prefill,
            "decoding": self.decoding,
            "ejected": now() < self.eject_until,
            "draining": self.draining,
            "cached_blocks": len(self.index),
            "adapters": list(self.adapters),
        }


def refusal_status(exc: ServeMeshError) -> Status:
    if isinstance(exc, Rejected):
        return "rejected"
    if isinstance(exc, Shed):
        return "shed"
    return "failed"


@dataclass(order=True)
class _Waiter:
    key: tuple[int, float, int]
    req: Request = field(compare=False)
    excluded: set[str] = field(compare=False)
    fut: asyncio.Future[tuple[ReplicaView, float, int]] = field(compare=False)
    queued: bool = field(default=True, compare=False)


@dataclass
class Trace:
    """Filled in by ``Router.stream`` for the caller's logs, headers and outcomes."""

    replica: str | None = None
    attempts: int = 0
    queued_s: float = 0.0
    predicted_ttft: float | None = None
    cached_tokens: int = 0


@dataclass
class RouterStats:
    arrived: int = 0
    arrived_prompt_tokens: int = 0
    started: int = 0
    cached_tokens: int = 0
    started_prompt_tokens: int = 0
    completed: int = 0
    output_tokens: int = 0
    rejected: int = 0
    shed: int = 0
    failed: int = 0
    retries: int = 0
    ejections: int = 0


class Router:
    def __init__(
        self,
        cfg: RouterConfig | None = None,
        *,
        on_outcome: Callable[[Outcome], None] | None = None,
    ) -> None:
        self.cfg = cfg or RouterConfig()
        self.policy = make_policy(self.cfg.policy, self.cfg.seed, self.cfg.dispatch_horizon_s,
                                  self.cfg.adapter_homes)
        self.views: dict[str, ReplicaView] = {}
        self.stats = RouterStats()
        self.on_outcome = on_outcome
        self._heap: list[_Waiter] = []
        self._order = itertools.count()
        self._queued_tokens: dict[int, int] = {p: 0 for p in Priority}
        self._queued_count: dict[int, int] = {p: 0 for p in Priority}
        self.calibration = 1.0
        """Observed over predicted time to first token (EWMA). It scales admission
        estimates and timeouts but never the ranking: a per-replica factor would make
        replicas look cheaper than their peers after a lucky streak and draw a herd."""

    # -- membership -------------------------------------------------------------------

    def add_replica(self, replica: Replica, profile: EngineProfile | None = None) -> ReplicaView:
        if replica.id in self.views:
            raise ValueError(f"duplicate replica id {replica.id!r}")
        prof = profile or getattr(replica, "profile", None) or EngineProfile()
        view = ReplicaView(replica, prof, self.cfg)
        if self.cfg.index_mode == "precise":
            subscribe = getattr(replica, "subscribe", None)
            if subscribe is None:
                raise ValueError(f"replica {replica.id!r} cannot report cache events")
            subscribe(view.index.stored, view.index.removed)
        self.views[replica.id] = view
        self._pump()
        return view

    async def drain(self, replica_id: str, poll_s: float = 0.5) -> None:
        """Stop sending new work to a replica, wait for its streams, then remove it."""
        view = self.views[replica_id]
        view.draining = True
        while view.inflight > 0:
            await asyncio.sleep(poll_s)
        del self.views[replica_id]

    @property
    def queue_depth(self) -> int:
        return sum(self._queued_count.values())

    @property
    def inflight(self) -> int:
        return sum(v.inflight for v in self.views.values())

    def snapshot(self) -> dict[str, Any]:
        return {
            "policy": self.cfg.policy,
            "queue_depth": self.queue_depth,
            "calibration": round(self.calibration, 3),
            "replicas": [v.snapshot() for v in self.views.values()],
        }

    # -- selection --------------------------------------------------------------------

    def _candidates(self, req: Request, excluded: set[str]) -> list[ReplicaView]:
        t = now()
        same = [v for v in self.views.values()
                if v.serves(req) and not v.draining and v.id not in excluded]
        healthy = [v for v in same if t >= v.eject_until]
        return healthy or same

    def _queue_wait(self, req: Request) -> float:
        ahead = sum(tok for prio, tok in self._queued_tokens.items() if prio <= req.priority)
        if ahead == 0:
            return 0.0
        rate = sum(v.prefill_rate() for v in self.views.values()
                   if v.model == req.model and not v.draining)
        return ahead / rate if rate > 0 else math.inf

    def _observe(self, observed: float, predicted: float) -> None:
        if predicted > 0.02:
            ratio = min(3.0, max(0.33, observed / predicted))
            self.calibration = 0.95 * self.calibration + 0.05 * ratio

    def _waiters_ahead(self, req: Request) -> bool:
        return any(n for prio, n in self._queued_count.items() if prio <= req.priority)

    def _dequeue(self, w: _Waiter) -> None:
        if w.queued:
            w.queued = False
            self._queued_tokens[w.req.priority] -= w.req.prompt_tokens
            self._queued_count[w.req.priority] -= 1

    def _pump(self) -> None:
        while self._heap:
            w = self._heap[0]
            if not w.queued or w.fut.done():
                heapq.heappop(self._heap)
                self._dequeue(w)
                continue
            cands = self._candidates(w.req, w.excluded)
            if not cands:
                heapq.heappop(self._heap)
                self._dequeue(w)
                w.fut.set_exception(NoReplica(f"no replica serves {w.req.model!r}"))
                continue
            view, pred, unc = self.policy.rank(w.req, cands)[0]
            if not view.can_take(pred, self.cfg.dispatch_horizon_s):
                return
            heapq.heappop(self._heap)
            self._dequeue(w)
            view.dispatch(w.req, unc)
            w.fut.set_result((view, pred, unc))

    async def _acquire(
        self, req: Request, deadline: float, excluded: set[str], trace: Trace,
        admit: bool = True,
    ) -> tuple[ReplicaView, float, int]:
        cands = self._candidates(req, excluded)
        if not cands:
            raise NoReplica(f"no replica serves {req.model!r}")
        ranked = self.policy.rank(req, cands)
        t = now()
        if not self.cfg.router_queue:
            view, pred, unc = ranked[0]
            estimate = self.calibration * pred
            budget = self.cfg.admission_margin * (deadline - t)
            if admit and self.cfg.admission and estimate > budget:
                raise Rejected("predicted to miss its deadline", retry_after=estimate)
            view.dispatch(req, unc)
            return view, pred, unc
        if admit and self.cfg.admission:
            estimate = self.calibration * (self._queue_wait(req) + ranked[0][1])
            if estimate > self.cfg.admission_margin * (deadline - t):
                raise Rejected("predicted to miss its deadline", retry_after=estimate)
        view, pred, unc = ranked[0]
        if not self._waiters_ahead(req) and view.can_take(pred, self.cfg.dispatch_horizon_s):
            view.dispatch(req, unc)
            return view, pred, unc
        fut: asyncio.Future[tuple[ReplicaView, float, int]] = (
            asyncio.get_running_loop().create_future())
        w = _Waiter((int(req.priority), deadline, next(self._order)), req, excluded, fut)
        heapq.heappush(self._heap, w)
        self._queued_tokens[req.priority] += req.prompt_tokens
        self._queued_count[req.priority] += 1
        # A retry may already be past the deadline; it still gets one queueing window.
        wait_until = deadline if admit else max(deadline, t + self.cfg.slos[req.priority].ttft_s)
        try:
            done, _ = await asyncio.wait({fut}, timeout=max(0.0, wait_until - t))
        except BaseException:
            self._dequeue(w)
            if fut.done() and not fut.cancelled() and fut.exception() is None:
                view, _, unc = fut.result()
                view.abandoned(unc)
                self._pump()
            fut.cancel()
            raise
        trace.queued_s += now() - t
        if not done:
            self._dequeue(w)
            fut.cancel()
            raise Shed("deadline passed while queued")
        return fut.result()

    def _first_token_timeout(self, predicted: float) -> float | None:
        floor = self.cfg.first_token_timeout_floor_s
        if floor is None:
            return None
        return max(floor, self.cfg.first_token_timeout_factor * self.calibration * predicted)

    def _schedule_pump(self, delay: float) -> None:
        asyncio.get_running_loop().call_later(delay, self._pump)

    # -- request path -----------------------------------------------------------------

    async def stream(self, req: Request,
                     trace: Trace | None = None) -> AsyncGenerator[Event, None]:
        """Route one request and yield the chosen replica's events.

        Raises ``ServeMeshError`` subclasses before the first event; after the first
        event an upstream failure propagates as ``ReplicaError``.
        """
        trace = trace or Trace()
        slo = self.cfg.slos[req.priority]
        deadline = req.arrival + slo.ttft_s
        excluded: set[str] = set()
        self.stats.arrived += 1
        self.stats.arrived_prompt_tokens += req.prompt_tokens
        while True:
            try:
                view, predicted, uncached = await self._acquire(
                    req, deadline, excluded, trace, admit=trace.attempts == 0)
            except Rejected:
                self.stats.rejected += 1
                raise
            except Shed:
                self.stats.shed += 1
                raise
            except NoReplica:
                self.stats.failed += 1
                raise
            trace.attempts += 1
            trace.replica = view.id
            trace.predicted_ttft = predicted
            started = now()
            agen = view.replica.generate(req)
            timeout = self._first_token_timeout(predicted)
            try:
                if timeout is None:
                    first = await agen.__anext__()
                else:
                    first = await asyncio.wait_for(agen.__anext__(), timeout)
            except (ReplicaError, asyncio.TimeoutError, TimeoutError, StopAsyncIteration) as exc:
                await agen.aclose()
                view.abandoned(uncached)
                timed_out = not isinstance(exc, (ReplicaError, StopAsyncIteration))
                if timed_out:
                    view.timeouts += 1
                if not timed_out or view.timeouts >= self.cfg.timeouts_to_eject:
                    backoff = view.eject(self.cfg.eject_base_s, self.cfg.eject_max_s)
                    self.stats.ejections += 1
                    self._schedule_pump(backoff)
                self._pump()
                excluded.add(view.id)
                if trace.attempts >= self.cfg.max_attempts:
                    self.stats.failed += 1
                    raise UpstreamFailed(f"{view.id}: {type(exc).__name__}: {exc}") from exc
                self.stats.retries += 1
                continue
            except BaseException:
                await agen.aclose()
                view.abandoned(uncached)
                self._pump()
                raise
            view.started(uncached)
            self._observe(now() - started, predicted)
            self._pump()
            self.stats.started += 1
            self.stats.started_prompt_tokens += req.prompt_tokens
            expected_hit = req.prompt_tokens - uncached
            # Engines report reuse either with the first token or only in the final
            # usage chunk (OpenAI-style streams); take it wherever it arrives.
            if first.cached_tokens is not None:
                self._cache_report(view, trace, expected_hit, first.cached_tokens)
            try:
                yield first
                async for event in agen:
                    if event.kind == "done":
                        self.stats.completed += 1
                        self.stats.output_tokens += event.output_tokens or 0
                        if first.cached_tokens is None and event.cached_tokens is not None:
                            self._cache_report(view, trace, expected_hit, event.cached_tokens)
                    yield event
            finally:
                await agen.aclose()
                view.finished(now() - started)
                self._pump()
            return

    def _cache_report(self, view: ReplicaView, trace: Trace, expected: int, observed: int) -> None:
        trace.cached_tokens = observed
        self.stats.cached_tokens += observed
        view.observe_hit(expected, observed)

    def slo_met(self, out: Outcome) -> bool:
        if out.status != "ok" or out.ttft is None:
            return False
        slo = self.cfg.slos[out.priority]
        if out.ttft > slo.ttft_s:
            return False
        tpot = out.tpot
        return slo.tpot_s is None or tpot is None or tpot <= slo.tpot_s

    async def run(self, req: Request) -> Outcome:
        """Serve a request to completion and report what happened (benchmarks, tests)."""
        out = Outcome(id=req.id, priority=req.priority, status="ok", arrival=req.arrival,
                      prompt_tokens=req.prompt_tokens)
        trace = Trace()
        try:
            async for ev in self.stream(req, trace):
                if ev.kind == "first":
                    out.ttft = now() - req.arrival
                elif ev.kind == "done":
                    out.output_tokens = ev.output_tokens or 0
            out.e2e = now() - req.arrival
            out.cached_tokens = trace.cached_tokens
        except ServeMeshError as exc:
            out.status, out.detail = refusal_status(exc), str(exc)
        except (ReplicaError, UpstreamClientError) as exc:
            out.status, out.detail = "error", str(exc)
        out.replica = trace.replica
        out.attempts = trace.attempts
        out.extra["queued_s"] = trace.queued_s
        out.slo_met = self.slo_met(out)
        if self.on_outcome is not None:
            self.on_outcome(out)
        return out
