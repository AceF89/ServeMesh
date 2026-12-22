"""Per-tenant token rate limits that stay correct across routers and regions.

LLM traffic is limited in tokens, not requests, and the true cost of a request is
unknown until it finishes. So a request **reserves** its worst case (prompt plus
``max_tokens``) up front and **settles** when the usage is known: the unused part is
refunded, and an overrun is charged as debt the tenant pays down before its next
request.

Limiters:

* ``LocalLimiter``: an in-process bucket. Run one per router with the full limit and
  N routers admit N times the limit; give each a 1/N share and a tenant whose traffic
  lands mostly in one region is starved there while the other shares sit idle.
* ``CentralLimiter``: one shared bucket in Redis. Exact, but every request pays a round
  trip to the store, which hurts from far regions.
* ``LeasedLimiter``: a router borrows a lease of tokens from the shared bucket and
  spends it locally, returning what is left when the lease expires. Leases are
  deducted from the shared bucket before they are spent, so the cluster can never
  admit more than the limit; the cost is at most one lease per router held idle. A
  lease is sized to the router's own recent spend over the lease lifetime, so a quiet
  region holds little and a busy one rarely has to go back to the store.
* ``FailSafeLimiter``: if the store is unreachable, fall back to a conservative local
  share instead of failing every request or admitting everything.

The Redis scripts read the server's clock (``TIME``), never the caller's, so routers
with skewed clocks in different regions still refill one bucket consistently.
"""
from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol

from .clock import now


@dataclass(frozen=True)
class Limit:
    rate: float
    """Tokens per second."""
    burst: float
    """Bucket size in tokens."""


class Decision(NamedTuple):
    allowed: bool
    retry_after: float = 0.0


class BucketStore(Protocol):
    async def take(self, key: str, want: float, need: float, limit: Limit,
                   give: float = 0.0) -> tuple[float, float]:
        """Refill, add ``give`` returned tokens, then take between ``need`` and
        ``want`` tokens, all atomically and in one round trip.

        Returns ``(granted, tokens_left)``; ``granted`` is 0 when fewer than ``need``
        tokens are available.
        """
        ...

    async def give(self, key: str, amount: float, limit: Limit) -> None:
        """Return ``amount`` tokens (negative ``amount`` charges debt)."""
        ...


class _Bucket:
    __slots__ = ("tokens", "ts")

    def __init__(self, tokens: float, ts: float) -> None:
        self.tokens = tokens
        self.ts = ts

    def refill(self, limit: Limit, t: float) -> None:
        self.tokens = min(limit.burst, self.tokens + max(0.0, t - self.ts) * limit.rate)
        self.ts = t


class MemoryBucketStore:
    """The store semantics in process, on the event-loop clock (tests, benchmarks)."""

    def __init__(self) -> None:
        self._buckets: dict[str, _Bucket] = {}

    def _bucket(self, key: str, limit: Limit) -> _Bucket:
        t = now()
        b = self._buckets.get(key)
        if b is None:
            b = self._buckets[key] = _Bucket(limit.burst, t)
        b.refill(limit, t)
        return b

    async def take(self, key: str, want: float, need: float, limit: Limit,
                   give: float = 0.0) -> tuple[float, float]:
        b = self._bucket(key, limit)
        b.tokens = min(limit.burst, b.tokens + give)
        if b.tokens < need:
            return 0.0, b.tokens
        granted = min(want, math.floor(b.tokens))
        b.tokens -= granted
        return float(granted), b.tokens

    async def give(self, key: str, amount: float, limit: Limit) -> None:
        b = self._bucket(key, limit)
        b.tokens = min(limit.burst, b.tokens + amount)


class Link:
    """A store seen from a region: every call costs one round trip and is counted."""

    def __init__(self, store: BucketStore, rtt_s: float = 0.0) -> None:
        self.store = store
        self.rtt_s = rtt_s
        self.calls = 0

    async def take(self, key: str, want: float, need: float, limit: Limit,
                   give: float = 0.0) -> tuple[float, float]:
        self.calls += 1
        if self.rtt_s:
            await asyncio.sleep(self.rtt_s)
        return await self.store.take(key, want, need, limit, give)

    async def give(self, key: str, amount: float, limit: Limit) -> None:
        self.calls += 1
        if self.rtt_s:
            await asyncio.sleep(self.rtt_s)
        await self.store.give(key, amount, limit)


_TAKE_LUA = """
local want = tonumber(ARGV[1])
local need = tonumber(ARGV[2])
local rate = tonumber(ARGV[3])
local burst = tonumber(ARGV[4])
local give = tonumber(ARGV[5])
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
local v = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(v[1]) or burst
local ts = tonumber(v[2]) or now
tokens = math.min(burst, tokens + math.max(0, now - ts) * rate + give)
local granted = 0
if tokens >= need then
  granted = math.min(want, math.floor(tokens))
  tokens = tokens - granted
end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now))
redis.call('PEXPIRE', KEYS[1], math.ceil(burst / rate * 2000) + 1000)
return {tostring(granted), tostring(tokens)}
"""

_GIVE_LUA = """
local amount = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local burst = tonumber(ARGV[3])
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
local v = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(v[1]) or burst
local ts = tonumber(v[2]) or now
tokens = math.min(burst, tokens + math.max(0, now - ts) * rate + amount)
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now))
redis.call('PEXPIRE', KEYS[1], math.ceil(burst / rate * 2000) + 1000)
return tostring(tokens)
"""


class RedisBucketStore:
    """Buckets in Redis, refilled and debited atomically by server-side Lua scripts."""

    def __init__(self, client: Any, prefix: str = "servemesh:rl:") -> None:
        self.client = client
        self.prefix = prefix
        self._take = client.register_script(_TAKE_LUA)
        self._give = client.register_script(_GIVE_LUA)

    @classmethod
    def from_url(cls, url: str, **kw: Any) -> RedisBucketStore:
        import redis.asyncio as redis

        return cls(redis.from_url(url, socket_timeout=0.5, socket_connect_timeout=0.5), **kw)

    async def take(self, key: str, want: float, need: float, limit: Limit,
                   give: float = 0.0) -> tuple[float, float]:
        granted, left = await self._take(keys=[self.prefix + key],
                                         args=[want, need, limit.rate, limit.burst, give])
        return float(granted), float(left)

    async def give(self, key: str, amount: float, limit: Limit) -> None:
        await self._give(keys=[self.prefix + key], args=[amount, limit.rate, limit.burst])

    async def close(self) -> None:
        await self.client.aclose()


class Limiter(Protocol):
    async def acquire(self, tenant: str, tokens: int) -> Decision: ...

    async def settle(self, tenant: str, reserved: int, used: int) -> None: ...


class _Limits:
    def __init__(self, limits: Mapping[str, Limit], default: Limit | None) -> None:
        self.limits = dict(limits)
        self.default = default

    def get(self, tenant: str) -> Limit | None:
        return self.limits.get(tenant, self.default)


class LocalLimiter(_Limits):
    def __init__(self, limits: Mapping[str, Limit], default: Limit | None = None,
                 share: float = 1.0) -> None:
        super().__init__(limits, default)
        self.share = share
        self._store = MemoryBucketStore()

    def _scaled(self, limit: Limit) -> Limit:
        return Limit(limit.rate * self.share, limit.burst * self.share)

    async def acquire(self, tenant: str, tokens: int) -> Decision:
        limit = self.get(tenant)
        if limit is None:
            return Decision(True)
        scaled = self._scaled(limit)
        if tokens > scaled.burst:
            return Decision(False, math.inf)
        granted, left = await self._store.take(tenant, tokens, tokens, scaled)
        if granted:
            return Decision(True)
        return Decision(False, (tokens - left) / scaled.rate)

    async def settle(self, tenant: str, reserved: int, used: int) -> None:
        limit = self.get(tenant)
        if limit is not None and reserved != used:
            await self._store.give(tenant, reserved - used, self._scaled(limit))


class CentralLimiter(_Limits):
    def __init__(self, store: BucketStore, limits: Mapping[str, Limit],
                 default: Limit | None = None) -> None:
        super().__init__(limits, default)
        self.store = store

    async def acquire(self, tenant: str, tokens: int) -> Decision:
        limit = self.get(tenant)
        if limit is None:
            return Decision(True)
        if tokens > limit.burst:
            return Decision(False, math.inf)
        granted, left = await self.store.take(tenant, tokens, tokens, limit)
        if granted:
            return Decision(True)
        return Decision(False, (tokens - left) / limit.rate)

    async def settle(self, tenant: str, reserved: int, used: int) -> None:
        limit = self.get(tenant)
        if limit is not None and reserved != used:
            await self.store.give(tenant, reserved - used, limit)


@dataclass
class _Lease:
    balance: float = 0.0
    expires: float = 0.0
    spend_rate: float = 0.0
    last: float | None = None

    def note_spend(self, tokens: float, t: float, tau: float) -> None:
        if self.last is not None and t > self.last:
            dt = t - self.last
            w = 1 - math.exp(-dt / tau)
            self.spend_rate += w * (tokens / dt - self.spend_rate)
        self.last = t


class LeasedLimiter(_Limits):
    def __init__(self, store: BucketStore, limits: Mapping[str, Limit],
                 default: Limit | None = None, *, lease_tokens: int = 1000,
                 lease_ttl_s: float = 5.0) -> None:
        super().__init__(limits, default)
        self.store = store
        self.lease_tokens = lease_tokens
        self.lease_ttl_s = lease_ttl_s
        self._leases: dict[str, _Lease] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def acquire(self, tenant: str, tokens: int) -> Decision:
        limit = self.get(tenant)
        if limit is None:
            return Decision(True)
        if tokens > limit.burst:
            return Decision(False, math.inf)
        lease = self._leases.setdefault(tenant, _Lease())
        lease.note_spend(tokens, now(), self.lease_ttl_s)
        if lease.balance >= tokens and now() < lease.expires:
            lease.balance -= tokens
            return Decision(True)
        lock = self._locks.setdefault(tenant, asyncio.Lock())
        async with lock:
            if lease.balance >= tokens and now() < lease.expires:
                lease.balance -= tokens
                return Decision(True)
            # One round trip: hand back an expired lease's remainder (or debt) and
            # borrow a fresh lease that covers this request.
            returned = lease.balance if now() >= lease.expires else 0.0
            kept = lease.balance - returned
            need = max(0.0, tokens - kept)
            size = max(self.lease_tokens, lease.spend_rate * self.lease_ttl_s)
            want = max(need, min(size, limit.burst / 2))
            granted, left = await self.store.take(tenant, want, need, limit, give=returned)
            lease.balance = kept
            if need > 0 and not granted:
                return Decision(False, (need - left) / limit.rate)
            lease.balance += granted - tokens
            lease.expires = now() + self.lease_ttl_s
            return Decision(True)

    async def settle(self, tenant: str, reserved: int, used: int) -> None:
        lease = self._leases.get(tenant)
        if lease is not None:
            lease.balance += reserved - used

    async def flush(self) -> None:
        """Return every unspent lease (shutdown)."""
        for tenant, lease in self._leases.items():
            limit = self.get(tenant)
            if limit is not None and lease.balance != 0:
                amount, lease.balance = lease.balance, 0.0
                await self.store.give(tenant, amount, limit)


class FailSafeLimiter:
    """Use ``primary`` while its store answers; otherwise a local share of the limit.

    ``degraded`` is exported as a metric: while it is set the cluster admits at most
    ``fallback.share`` of each limit per router, which bounds overshoot during an outage
    of the store without turning the outage into a full denial of service.
    """

    def __init__(self, primary: Limiter, fallback: LocalLimiter, retry_s: float = 5.0) -> None:
        self.primary = primary
        self.fallback = fallback
        self.retry_s = retry_s
        self.degraded = False
        self._retry_at = 0.0

    async def acquire(self, tenant: str, tokens: int) -> Decision:
        if self.degraded and now() < self._retry_at:
            return await self.fallback.acquire(tenant, tokens)
        try:
            decision = await self.primary.acquire(tenant, tokens)
        except Exception as exc:
            if not _is_store_error(exc):
                raise
            self.degraded = True
            self._retry_at = now() + self.retry_s
            return await self.fallback.acquire(tenant, tokens)
        self.degraded = False
        return decision

    async def settle(self, tenant: str, reserved: int, used: int) -> None:
        target: Limiter = self.fallback if self.degraded else self.primary
        try:
            await target.settle(tenant, reserved, used)
        except Exception as exc:
            if target is self.fallback or not _is_store_error(exc):
                raise


def _is_store_error(exc: BaseException) -> bool:
    if isinstance(exc, (OSError, ConnectionError, asyncio.TimeoutError, TimeoutError)):
        return True
    try:
        from redis.exceptions import RedisError
    except ImportError:  # pragma: no cover - redis is a declared dependency
        return False
    return isinstance(exc, RedisError)
