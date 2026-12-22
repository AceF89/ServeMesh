"""Time sources.

Everything time-dependent in ServeMesh (engines, queues, deadlines, health checks, rate
limits) reads ``now()``, which is the running event loop's clock. Under
``run_virtual`` that clock is virtual: ``asyncio.sleep`` and timeouts complete instantly
while time advances exactly as if they had elapsed. The benchmarks use this to run
hours of simulated traffic, with outages and latency tails, deterministically in seconds,
through the same router code that serves real traffic.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Any, TypeVar
from unittest import mock

T = TypeVar("T")


def now() -> float:
    try:
        return asyncio.get_running_loop().time()
    except RuntimeError:
        return time.monotonic()


class VirtualClock:
    def __init__(self) -> None:
        self.t = 0.0

    def time(self) -> float:
        return self.t

    @contextmanager
    def patch(self, loop: asyncio.AbstractEventLoop) -> Iterator[None]:
        selector = loop._selector  # type: ignore[attr-defined]
        real_select = selector.select

        def select(timeout: float | None = None) -> Any:
            if timeout is not None and timeout > 0:
                self.t += timeout  # jump straight to the next scheduled timer
                return real_select(0)
            return real_select(timeout)

        with mock.patch.object(selector, "select", select), \
                mock.patch.object(loop, "time", self.time):
            yield


def run_virtual(factory: Callable[[], Awaitable[T]]) -> T:
    """Run a coroutine on a fresh event loop whose clock is virtual."""
    async def main() -> T:
        with VirtualClock().patch(asyncio.get_running_loop()):
            return await factory()
    return asyncio.run(main())
