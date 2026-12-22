from __future__ import annotations

import asyncio

import pytest
from conftest import make_request

from servemesh.clock import now, run_virtual
from servemesh.engine import EngineProfile
from servemesh.policies import make_policy
from servemesh.replica import SimReplica
from servemesh.router import Router, RouterConfig
from servemesh.types import SLO, Priority


def cluster(cfg: RouterConfig, n: int = 2, profile: EngineProfile | None = None):
    router = Router(cfg)
    reps = [SimReplica(f"r{i}", profile=profile) for i in range(n)]
    for r in reps:
        router.add_replica(r)
    return router, reps


async def close(reps):
    for r in reps:
        await r.close()


def at(req, t):
    req.arrival = t
    return req


def test_serves_and_reports_outcome():
    async def main():
        router, reps = cluster(RouterConfig())
        out = await router.run(at(make_request(output=10), now()))
        await close(reps)
        return out, router

    out, router = run_virtual(main)
    assert out.status == "ok" and out.slo_met
    assert out.output_tokens == 10 and out.attempts == 1
    assert router.inflight == 0 and router.queue_depth == 0
    assert all(v.pending_prefill == 0 and v.decoding == 0 for v in router.views.values())


def test_prediction_matches_an_idle_replica():
    async def main():
        router, reps = cluster(RouterConfig(), n=1)
        req = at(make_request([(5, 2000)], output=2), now())
        view = router.views["r0"]
        predicted, _ = view.predict(req)
        out = await router.run(req)
        await close(reps)
        return predicted, out.ttft

    predicted, observed = run_virtual(main)
    assert observed == pytest.approx(predicted, rel=0.05)


def test_slo_policy_prefers_the_replica_holding_the_prefix():
    async def main():
        router, reps = cluster(RouterConfig(), n=3)
        first = await router.run(at(make_request([(1, 3000)], output=2), now()))
        again = await router.run(at(make_request([(1, 3000), (2, 50)], output=2), now()))
        await close(reps)
        return first, again

    first, again = run_virtual(main)
    assert again.replica == first.replica
    assert again.cached_tokens >= 2900


def test_slo_policy_spills_when_the_cached_replica_is_too_slow():
    policy = make_policy("slo", horizon_s=0.5)

    class V:
        def __init__(self, vid, pred, unc):
            self.id, self.inflight = vid, 0
            self._p = (pred, unc)

        def predict(self, req):
            return self._p

    hot, cold = V("hot", 2.0, 100), V("cold", 0.3, 3000)
    ranked = policy.rank(make_request(), [hot, cold])
    assert [v.id for v, _, _ in ranked] == ["cold", "hot"]
    warm = V("warm", 0.45, 100)
    ranked = policy.rank(make_request(), [hot, cold, warm])
    assert ranked[0][0].id == "warm"


def test_admission_rejects_requests_that_cannot_make_their_deadline():
    cfg = RouterConfig(slos={Priority.INTERACTIVE: SLO(0.01), Priority.BATCH: SLO(30)})

    async def main():
        router, reps = cluster(cfg, n=1)
        out = await router.run(at(make_request([(1, 8000)]), now()))
        await close(reps)
        return out, router

    out, router = run_virtual(main)
    assert out.status == "rejected"
    assert router.stats.rejected == 1
    assert router.inflight == 0


def test_router_queue_serves_interactive_before_batch_and_sheds_late_work():
    # One replica that takes one request at a time: everything else queues in the router.
    profile = EngineProfile(max_num_seqs=1)
    cfg = RouterConfig(admission=False, slos={Priority.INTERACTIVE: SLO(5.0),
                                              Priority.BATCH: SLO(60.0)})

    async def main():
        router, reps = cluster(cfg, n=1, profile=profile)
        t = now()
        first = asyncio.create_task(router.run(at(make_request(output=200), t)))
        await asyncio.sleep(0)
        batch = asyncio.create_task(router.run(at(make_request(output=10,
                                                               priority=Priority.BATCH), t)))
        await asyncio.sleep(0)
        inter = asyncio.create_task(router.run(at(make_request(output=10), t)))
        doomed = asyncio.create_task(router.run(at(make_request(output=10), t - 4.99)))
        outs = await asyncio.gather(first, batch, inter, doomed)
        await close(reps)
        return outs, router

    (first, batch, inter, doomed), router = run_virtual(main)
    assert first.status == batch.status == inter.status == "ok"
    assert inter.ttft < batch.ttft
    assert doomed.status == "shed"
    assert router.queue_depth == 0 and router.inflight == 0


def test_failover_on_a_dead_replica_and_ejection():
    async def main():
        router, reps = cluster(RouterConfig(), n=2)
        reps[0].set_fault("down")
        outs = [await router.run(at(make_request([(i, 300)]), now())) for i in range(6)]
        await close(reps)
        return outs, router

    outs, router = run_virtual(main)
    assert all(o.status == "ok" for o in outs)
    assert all(o.replica == "r1" for o in outs)
    assert sum(o.attempts == 2 for o in outs) == 1  # one failure, then r0 is ejected
    assert router.stats.ejections == 1


def test_hung_replica_times_out_and_fails_over():
    async def main():
        router, reps = cluster(RouterConfig(), n=2)
        reps[0].set_fault("hang")
        reps[1].set_fault("hang")
        stuck = await router.run(at(make_request(), now()))
        reps[1].set_fault(None)
        ok = await router.run(at(make_request(), now()))
        await close(reps)
        return stuck, ok, router

    stuck, ok, router = run_virtual(main)
    assert stuck.status == "failed" and stuck.attempts == 2
    assert ok.status == "ok" and ok.replica == "r1" and ok.attempts == 2
    assert ok.ttft < 1.5  # hang detected and retried within the interactive SLO
    assert router.views["r0"].eject_until > 0 and router.views["r1"].eject_until == 0


def test_baseline_without_timeout_waits_on_a_hung_replica():
    async def main():
        router, reps = cluster(RouterConfig.baseline("round_robin"), n=1)
        reps[0].set_fault("hang")
        task = asyncio.create_task(router.run(at(make_request(), now())))
        await asyncio.sleep(600)
        done = task.done()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await close(reps)
        return done, router.inflight

    done, inflight = run_virtual(main)
    assert not done and inflight == 0


def test_panic_mode_routes_when_every_replica_is_ejected():
    async def main():
        router, reps = cluster(RouterConfig(), n=2)
        for v in router.views.values():
            v.eject_until = now() + 100
        out = await router.run(at(make_request(), now()))
        await close(reps)
        return out

    assert run_virtual(main).status == "ok"


def test_adapters_only_go_to_replicas_that_serve_them():
    async def main():
        router, reps = cluster(RouterConfig(), n=2)
        reps[0].adapters = {"a": "a"}  # type: ignore[attr-defined]
        reps[1].adapters = {}  # type: ignore[attr-defined]
        out = await router.run(at(make_request(adapter="a"), now()))
        missing = await router.run(at(make_request(adapter="zzz"), now()))
        await close(reps)
        return out, missing

    out, missing = run_virtual(main)
    assert out.replica == "r0"
    assert missing.status == "failed"


def test_cancelled_waiter_leaves_no_residue():
    profile = EngineProfile(max_num_seqs=1)

    async def main():
        router, reps = cluster(RouterConfig(admission=False), n=1, profile=profile)
        busy = asyncio.create_task(router.run(at(make_request(output=100), now())))
        await asyncio.sleep(0)
        waiter = asyncio.create_task(router.run(at(make_request(), now())))
        await asyncio.sleep(0.01)
        depth = router.queue_depth
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
        await busy
        await close(reps)
        return depth, router

    depth, router = run_virtual(main)
    assert depth == 1
    assert router.queue_depth == 0 and router.inflight == 0


def test_drain_waits_for_streams_then_removes_the_replica():
    async def main():
        router, reps = cluster(RouterConfig(), n=2)
        task = asyncio.create_task(router.run(at(make_request(output=300), now())))
        await asyncio.sleep(0.05)
        busy = next(v.id for v in router.views.values() if v.inflight)
        drain = asyncio.create_task(router.drain(busy))
        await asyncio.sleep(0.1)
        still_there = busy in router.views
        out = await task
        await drain
        await close(reps)
        return still_there, busy in router.views, out

    still_there, after, out = run_virtual(main)
    assert still_there and not after and out.status == "ok"


def test_adaptive_index_shrinks_when_it_overpromises():
    async def main():
        router, reps = cluster(RouterConfig(), n=1)
        view = router.views["r0"]
        before = view.index.capacity
        view.observe_hit(predicted_hit=2000, observed_hit=0)
        shrunk = view.index.capacity
        view.observe_hit(predicted_hit=0, observed_hit=2000)
        await close(reps)
        return before, shrunk, view.index.capacity

    before, shrunk, grown = run_virtual(main)
    assert shrunk < before and grown > shrunk


def test_config_validation():
    with pytest.raises(ValueError):
        RouterConfig(policy="nope")
    with pytest.raises(ValueError):
        RouterConfig(index_mode="nope")
    with pytest.raises(ValueError):
        RouterConfig(max_attempts=0)
    router = Router(RouterConfig(index_mode="precise"))

    class Plain:
        id, model = "x", "base"

    with pytest.raises(ValueError):
        router.add_replica(Plain())  # type: ignore[arg-type]
