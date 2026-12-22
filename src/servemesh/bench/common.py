"""Shared scaffolding for the benchmark suites."""
from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..clock import now, run_virtual
from ..engine import EngineProfile
from ..replica import SimReplica
from ..router import Router, RouterConfig
from ..types import Outcome, Request


@dataclass
class Cluster:
    router: Router
    replicas: list[SimReplica] = field(default_factory=list)

    def busy_s(self) -> float:
        return sum(r.engine.stats.busy_s for r in self.replicas)

    def prefill_tokens(self) -> int:
        return sum(r.engine.stats.prefill_tokens for r in self.replicas)

    def lora_loads(self) -> int:
        return sum(r.engine.stats.lora_loads for r in self.replicas)

    def preemptions(self) -> int:
        return sum(r.engine.stats.preemptions for r in self.replicas)


def build(cfg: RouterConfig, n: int, profile: EngineProfile | None = None,
          model: str = "base") -> Cluster:
    router = Router(cfg)
    cluster = Cluster(router)
    for i in range(n):
        rep = SimReplica(f"r{i}", model=model, profile=profile)
        router.add_replica(rep)
        cluster.replicas.append(rep)
    return cluster


async def _with_client_timeout(router: Router, req: Request, timeout: float) -> Outcome:
    try:
        return await asyncio.wait_for(router.run(req), timeout)
    except (asyncio.TimeoutError, TimeoutError):
        return Outcome(id=req.id, priority=req.priority, status="failed", arrival=req.arrival,
                       prompt_tokens=req.prompt_tokens, detail="client timeout")


async def replay(router: Router, requests: Sequence[Request],
                 events: Sequence[tuple[float, Callable[[], Any]]] = (),
                 client_timeout_s: float = 120.0) -> list[Outcome]:
    """Submit each request at its arrival time (relative to now) and wait for all.

    ``events`` are ``(time, callback)`` pairs fired on the same timeline, for faults
    and other scripted changes. Clients give up after ``client_timeout_s``, as real
    ones do, so a request stuck on a hung replica ends as a failure.
    """
    base = now()
    loop = asyncio.get_running_loop()
    for at, fn in events:
        loop.call_at(base + at, fn)
    tasks: list[asyncio.Task[Outcome]] = []
    for req in requests:
        r = copy.copy(req)
        r.arrival = base + req.arrival
        delay = r.arrival - now()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(_with_client_timeout(router, r, client_timeout_s)))
    return list(await asyncio.gather(*tasks))


def simulate(cfg: RouterConfig, requests: Sequence[Request], n: int,
             profile: EngineProfile | None = None,
             events: Callable[[Cluster], Sequence[tuple[float, Callable[[], Any]]]] | None = None,
             ) -> tuple[list[Outcome], Cluster]:
    async def main() -> tuple[list[Outcome], Cluster]:
        cluster = build(cfg, n, profile)
        evs = events(cluster) if events else ()
        outs = await replay(cluster.router, requests, evs)
        for rep in cluster.replicas:
            await rep.close()
        return outs, cluster

    return run_virtual(main)
