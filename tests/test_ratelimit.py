from __future__ import annotations

import asyncio
import os
import shutil
import socket
import subprocess
import time
import uuid

import pytest

from servemesh.clock import now, run_virtual
from servemesh.ratelimit import (
    CentralLimiter,
    FailSafeLimiter,
    LeasedLimiter,
    Limit,
    Link,
    LocalLimiter,
    MemoryBucketStore,
    RedisBucketStore,
)

LIMIT = Limit(rate=100.0, burst=1000.0)


def test_local_limiter_allows_then_refuses_with_retry_after():
    async def main():
        lim = LocalLimiter({"t": LIMIT})
        first = await lim.acquire("t", 800)
        second = await lim.acquire("t", 800)
        await asyncio.sleep(10)
        third = await lim.acquire("t", 800)
        unlimited = await lim.acquire("other", 10**9)
        too_big = await lim.acquire("t", 5000)
        return first, second, third, unlimited, too_big

    first, second, third, unlimited, too_big = run_virtual(main)
    assert first.allowed and not second.allowed and third.allowed and unlimited.allowed
    assert second.retry_after == pytest.approx(6.0)
    assert not too_big.allowed


def test_settle_refunds_unused_tokens_and_charges_overruns():
    async def main():
        lim = CentralLimiter(MemoryBucketStore(), {"t": LIMIT})
        assert (await lim.acquire("t", 1000)).allowed
        await lim.settle("t", 1000, 200)            # refund 800
        refunded = (await lim.acquire("t", 800)).allowed
        await lim.settle("t", 800, 1800)            # overran by 1000: debt
        indebted = (await lim.acquire("t", 1)).allowed
        return refunded, indebted

    refunded, indebted = run_virtual(main)
    assert refunded and not indebted


def _hammer(limiters, seconds: float = 60.0, size: int = 50, rate_per_node: float = 20.0):
    async def main():
        granted = 0
        end = now() + seconds

        async def node(lim):
            nonlocal granted
            while now() < end:
                if (await lim.acquire("t", size)).allowed:
                    granted += size
                await asyncio.sleep(1 / rate_per_node)

        await asyncio.gather(*(node(lim) for lim in limiters))
        return granted

    return run_virtual(main)


def test_leased_limiters_never_admit_more_than_the_shared_limit():
    store = MemoryBucketStore()
    limiters = [LeasedLimiter(Link(store, 0.05), {"t": LIMIT}, lease_tokens=300)
                for _ in range(3)]
    granted = _hammer(limiters)
    assert granted <= LIMIT.burst + LIMIT.rate * 60.0
    assert granted >= 0.9 * LIMIT.rate * 60.0


def test_local_limiters_overshoot_by_the_number_of_nodes():
    granted = _hammer([LocalLimiter({"t": LIMIT}) for _ in range(3)])
    assert granted > 2 * (LIMIT.burst + LIMIT.rate * 60.0)


class Broken:
    async def take(self, *a, **k):
        raise ConnectionError("store down")

    async def give(self, *a, **k):
        raise ConnectionError("store down")


def test_failsafe_falls_back_to_a_local_share_and_recovers():
    async def main():
        flaky = Link(Broken())
        primary = CentralLimiter(flaky, {"t": LIMIT})
        fs = FailSafeLimiter(primary, LocalLimiter({"t": LIMIT}, share=0.5), retry_s=5.0)
        d1 = await fs.acquire("t", 400)
        degraded = fs.degraded
        d2 = await fs.acquire("t", 400)  # fallback bucket holds 500
        await fs.settle("t", 400, 100)
        primary.store = MemoryBucketStore()  # the store comes back
        await asyncio.sleep(6)
        d3 = await fs.acquire("t", 400)
        return d1, degraded, d2, d3, fs.degraded

    d1, degraded, d2, d3, after = run_virtual(main)
    assert d1.allowed and degraded and not d2.allowed and d3.allowed and not after


def test_failsafe_does_not_hide_programming_errors():
    class Bad:
        async def acquire(self, tenant, tokens):
            raise KeyError("bug")

        async def settle(self, *a):
            pass

    fs = FailSafeLimiter(Bad(), LocalLimiter({}))  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        asyncio.run(fs.acquire("t", 1))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def redis_url():
    url = os.environ.get("REDIS_URL")
    if url:
        yield url
        return
    binary = shutil.which("redis-server")
    if binary is None:
        pytest.skip("no Redis available (set REDIS_URL or install redis-server)")
    port = _free_port()
    proc = subprocess.Popen([binary, "--port", str(port), "--save", "", "--appendonly", "no"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.05)
    yield f"redis://127.0.0.1:{port}/0"
    proc.terminate()
    proc.wait()


def test_redis_store_semantics(redis_url):
    async def main():
        store = RedisBucketStore.from_url(redis_url, prefix=f"test:{uuid.uuid4().hex}:")
        lim = Limit(rate=10.0, burst=100.0)
        g1 = await store.take("k", 60, 60, lim)
        g2 = await store.take("k", 60, 60, lim)            # only ~40 left
        g3 = await store.take("k", 60, 10, lim)            # partial grant
        await store.give("k", 50, lim)
        g4 = await store.take("k", 50, 50, lim)
        g5 = await store.take("k", 0, 0, lim, give=30)     # exchange: return 30
        await store.close()
        return g1, g2, g3, g4, g5

    g1, g2, g3, g4, g5 = asyncio.run(main())
    assert g1[0] == 60 and g2[0] == 0
    assert 39 <= g3[0] <= 41
    assert g4[0] == 50
    assert g5[1] >= 29


def test_redis_leased_limiter_bounds_concurrent_routers(redis_url):
    async def main():
        prefix = f"test:{uuid.uuid4().hex}:"
        stores = [RedisBucketStore.from_url(redis_url, prefix=prefix) for _ in range(3)]
        lim = Limit(rate=50.0, burst=500.0)
        limiters = [LeasedLimiter(s, {"t": lim}, lease_tokens=100) for s in stores]
        granted = 0
        start = time.monotonic()

        async def node(limiter):
            nonlocal granted
            while time.monotonic() - start < 2.0:
                if (await limiter.acquire("t", 10)).allowed:
                    granted += 10
                await asyncio.sleep(0.002)

        await asyncio.gather(*(node(x) for x in limiters))
        elapsed = time.monotonic() - start
        for s in stores:
            await s.close()
        return granted, elapsed, lim

    granted, elapsed, lim = asyncio.run(main())
    assert granted <= lim.burst + lim.rate * elapsed + 10
    assert granted >= lim.burst
