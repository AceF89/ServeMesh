from __future__ import annotations

import asyncio

import pytest
from conftest import make_request

from servemesh.clock import now, run_virtual
from servemesh.engine import Engine, EngineProfile
from servemesh.prefix import BLOCK_TOKENS, PrefixIndex, blocks_from_segments, root_hash
from servemesh.replica import SimReplica
from servemesh.types import ReplicaError


async def _drain(engine: Engine, req) -> tuple[float, int, int]:
    seq = engine.submit(req)
    t0 = now()
    ttft = None
    while True:
        ev = await seq.out.get()
        if isinstance(ev, BaseException):
            raise ev
        if ev.kind == "first":
            ttft = now() - t0
        if ev.kind == "done":
            assert ttft is not None
            return ttft, ev.cached_tokens or 0, ev.output_tokens or 0


def test_prefix_blocks_share_until_divergence():
    root = root_hash("base", None)
    a = blocks_from_segments(root, [(1, 100), (2, 50)])
    b = blocks_from_segments(root, [(1, 100), (3, 50)])
    assert len(a) == len(b) == 150 // BLOCK_TOKENS
    shared = 100 // BLOCK_TOKENS
    assert a[:shared] == b[:shared]
    assert a[shared] != b[shared]
    # Same tokens split differently into segments are different content here by design;
    # the same segments always hash the same.
    assert blocks_from_segments(root, [(1, 100), (2, 50)]) == a


def test_adapter_changes_every_block():
    a = blocks_from_segments(root_hash("base", None), [(1, 64)])
    b = blocks_from_segments(root_hash("base", "x"), [(1, 64)])
    assert not set(a) & set(b)


def test_prefix_index_lru():
    idx = PrefixIndex(capacity=3)
    idx.touch([1, 2, 3])
    assert idx.match([1, 2, 3, 4]) == 3
    idx.touch([4])
    assert idx.match([1, 2]) == 0  # 1 was least recently used
    assert idx.match([2, 3, 4]) == 3
    idx.removed([3])
    assert idx.match([2, 3, 4]) == 1


def test_second_identical_prompt_hits_the_cache():
    async def main():
        engine = Engine(EngineProfile())
        req = make_request([(1, 1000)], output=4)
        t1, hit1, _ = await _drain(engine, req)
        t2, hit2, _ = await _drain(engine, make_request([(1, 1000)], output=4))
        await engine.close()
        return t1, hit1, t2, hit2

    t1, hit1, t2, hit2 = run_virtual(main)
    assert hit1 == 0
    assert hit2 == (1000 // BLOCK_TOKENS) * BLOCK_TOKENS
    assert t2 < t1 / 5


def test_ttft_matches_cost_model_on_idle_engine():
    p = EngineProfile()

    async def main():
        engine = Engine(p)
        ttft, _, out = await _drain(engine, make_request([(7, 3000)], output=3))
        await engine.close()
        return ttft, out

    ttft, out = run_virtual(main)
    chunks = [p.max_batched_tokens] * (3000 // p.max_batched_tokens) + [3000 % p.max_batched_tokens]
    expected = sum(p.step_time(c, 0) for c in chunks)
    assert ttft == pytest.approx(expected)
    assert out == 3


def test_kv_accounting_returns_to_zero_and_preemption_completes_everything():
    p = EngineProfile(kv_blocks=120, max_num_seqs=16)

    async def main():
        engine = Engine(p)
        reqs = [make_request([(100 + i, 160)], output=600) for i in range(8)]
        results = await asyncio.gather(*(_drain(engine, r) for r in reqs))
        stats = engine.stats
        kv = engine.kv
        await engine.close()
        return results, stats, kv

    results, stats, kv = run_virtual(main)
    assert all(out == 600 for _, _, out in results)
    assert stats.preemptions > 0
    assert kv.private == 0
    assert all(c == 0 for c in kv.ref.values())
    assert kv.available() == kv.total


def test_prompt_larger_than_cache_fails_fast():
    async def main():
        engine = Engine(EngineProfile(kv_blocks=10))
        with pytest.raises(ReplicaError):
            await _drain(engine, make_request([(1, 1000)]))
        await engine.close()

    run_virtual(main)


def test_lora_slots_load_and_never_evict_in_use_adapters():
    p = EngineProfile(max_loras=1)

    async def main():
        engine = Engine(p)
        reqs = [make_request([(i, 64)], output=50, adapter=a)
                for i, a in enumerate(["a", "b", "a", "b"])]
        results = await asyncio.gather(*(_drain(engine, r) for r in reqs))
        stats = engine.stats
        await engine.close()
        return results, stats

    results, stats = run_virtual(main)
    assert all(out == 50 for _, _, out in results)
    assert 2 <= stats.lora_loads <= 4


def test_sim_replica_faults():
    async def main():
        rep = SimReplica("r")
        rep.set_fault("down")
        with pytest.raises(ReplicaError):
            await rep.generate(make_request()).__anext__()
        rep.set_fault("hang")
        with pytest.raises((asyncio.TimeoutError, TimeoutError)):
            await asyncio.wait_for(rep.generate(make_request()).__anext__(), 5.0)
        rep.set_fault(None)
        events = [ev.kind async for ev in rep.generate(make_request(output=3))]
        await rep.close()
        return events

    assert run_virtual(main) == ["first", "done"]


def test_down_fault_kills_inflight_streams():
    async def main():
        rep = SimReplica("r")
        gen = rep.generate(make_request(output=500))
        first = await gen.__anext__()
        rep.set_fault("down")
        with pytest.raises(ReplicaError):
            async for _ in gen:
                pass
        await rep.close()
        return first.kind

    assert run_virtual(main) == "first"
