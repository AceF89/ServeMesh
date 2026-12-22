"""Routing policies.

Every policy ranks the candidate replicas for one request; the router dispatches to the
first replica in the ranking that has room and fails over down the list. The baselines
are the policies load balancers ship with. ``slo`` is ServeMesh's: it predicts each
replica's time to first token (queueing, prefix-cache reuse and adapter residency folded
into the unit the SLO is written in), keeps the replicas that fit the latency budget, and
among those picks the one that has to do the least work.
"""
from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .types import Request

if TYPE_CHECKING:
    from .router import ReplicaView

Ranked = list[tuple["ReplicaView", float, int]]


class Policy:
    name = "base"

    def rank(self, req: Request, views: Sequence[ReplicaView]) -> Ranked:
        scored = [(v, *v.predict(req)) for v in views]
        return self.order(req, scored)

    def order(self, req: Request, scored: Ranked) -> Ranked:
        raise NotImplementedError


class RoundRobin(Policy):
    name = "round_robin"

    def __init__(self) -> None:
        self._next = 0

    def order(self, req: Request, scored: Ranked) -> Ranked:
        scored = sorted(scored, key=lambda s: s[0].id)
        start = self._next % len(scored)
        self._next += 1
        return scored[start:] + scored[:start]


class LeastOutstanding(Policy):
    name = "least_outstanding"

    def __init__(self) -> None:
        self._tiebreak = 0

    def order(self, req: Request, scored: Ranked) -> Ranked:
        self._tiebreak += 1
        n = len(scored)
        ids = sorted(s[0].id for s in scored)
        pos = {vid: (i - self._tiebreak) % n for i, vid in enumerate(ids)}
        return sorted(scored, key=lambda s: (s[0].inflight, pos[s[0].id]))


class PowerOfTwo(Policy):
    name = "p2c"

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def order(self, req: Request, scored: Ranked) -> Ranked:
        scored = sorted(scored, key=lambda s: s[0].id)
        if len(scored) <= 1:
            return scored
        a, b = self._rng.sample(range(len(scored)), 2)
        first = scored[a] if scored[a][0].inflight <= scored[b][0].inflight else scored[b]
        rest = sorted((s for s in scored if s is not first), key=lambda s: s[0].inflight)
        return [first, *rest]


def _rendezvous(key: str, replica_id: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"{key}|{replica_id}".encode(), digest_size=8).digest(),
                          "little")


class ConsistentHash(Policy):
    """Session affinity by rendezvous hashing: stable, cache-friendly, load-blind."""

    name = "consistent_hash"

    def order(self, req: Request, scored: Ranked) -> Ranked:
        key = req.session or (str(req.blocks[0]) if req.blocks else req.id)
        return sorted(scored, key=lambda s: _rendezvous(key, s[0].id), reverse=True)


class PrefixAffinity(Policy):
    """Longest cached prefix wins; load only breaks ties. Maximises reuse, ignores queues."""

    name = "prefix_affinity"

    def order(self, req: Request, scored: Ranked) -> Ranked:
        return sorted(
            scored, key=lambda s: (-s[0].index.match(req.blocks), s[0].inflight, s[0].id)
        )


class SLOAware(Policy):
    """Meet the latency budget first, then minimise GPU work.

    Replicas whose predicted time to first token fits within ``horizon_s`` are
    feasible. Among them the one with the most cached prefix wins (least prefill to
    compute), ties broken by predicted TTFT. Infeasible replicas follow, fastest first.

    Requests for a LoRA adapter first prefer replicas where the adapter is resident,
    then the adapter's ``adapter_homes`` home replicas (rendezvous hashing), then the
    rest. Without homes, every replica eventually loads every popular adapter, its
    few adapter slots thrash, and each swap stalls a whole engine step.

    Ranking purely by predicted TTFT (join-the-shortest-queue) looks right but loses
    under load: it sends a request to an idle replica that lacks its prefix whenever
    that is a few milliseconds faster, paying the full prefill and evicting someone
    else's cache, and the extra work compounds into queues. A cache miss is a cost to
    every other request on that replica, not just a slower start for this one.
    """

    name = "slo"

    def __init__(self, horizon_s: float = 0.9, adapter_homes: int = 2) -> None:
        self.horizon_s = horizon_s
        self.adapter_homes = adapter_homes

    def _adapter_rank(self, req: Request, scored: Ranked) -> dict[str, int]:
        if req.adapter is None:
            return {}
        ids = sorted(s[0].id for s in scored)
        homes = set(sorted(ids, key=lambda vid: _rendezvous(req.adapter or "", vid),
                           reverse=True)[: self.adapter_homes])
        return {s[0].id: 0 if req.adapter in s[0].adapters else 1 if s[0].id in homes else 2
                for s in scored}

    def order(self, req: Request, scored: Ranked) -> Ranked:
        arank = self._adapter_rank(req, scored)
        feasible = sorted((s for s in scored if s[1] <= self.horizon_s),
                          key=lambda s: (arank.get(s[0].id, 0), s[2], s[1], s[0].id))
        rest = sorted((s for s in scored if s[1] > self.horizon_s),
                      key=lambda s: (s[1], s[0].id))
        return feasible + rest


POLICIES = ("round_robin", "least_outstanding", "p2c", "consistent_hash", "prefix_affinity", "slo")


def make_policy(name: str, seed: int = 0, horizon_s: float = 0.9,
                adapter_homes: int = 2) -> Policy:
    if name == "round_robin":
        return RoundRobin()
    if name == "least_outstanding":
        return LeastOutstanding()
    if name == "p2c":
        return PowerOfTwo(seed)
    if name == "consistent_hash":
        return ConsistentHash()
    if name == "prefix_affinity":
        return PrefixAffinity()
    if name == "slo":
        return SLOAware(horizon_s, adapter_homes)
    raise ValueError(f"unknown policy {name!r}; choose from {', '.join(POLICIES)}")
