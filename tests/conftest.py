from __future__ import annotations

import itertools
from collections.abc import Sequence

import pytest

from servemesh.prefix import blocks_from_segments, root_hash
from servemesh.types import Priority, Request

_ids = itertools.count()


def make_request(
    segments: Sequence[tuple[int, int]] = ((1, 512),),
    *,
    output: int = 16,
    adapter: str | None = None,
    priority: Priority = Priority.INTERACTIVE,
    arrival: float = 0.0,
    model: str = "base",
) -> Request:
    root = root_hash(model, adapter)
    return Request(
        id=f"t{next(_ids)}", tenant="t", model=model,
        prompt_tokens=sum(n for _, n in segments), max_tokens=max(output, 64),
        blocks=blocks_from_segments(root, segments), adapter=adapter, priority=priority,
        arrival=arrival, output_tokens=output, segments=tuple(segments),
    )


@pytest.fixture
def req_factory():
    return make_request
