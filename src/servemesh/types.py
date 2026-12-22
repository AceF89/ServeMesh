"""Core request, event and outcome types shared by the router, replicas and benchmarks."""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Literal


class Priority(enum.IntEnum):
    """Lower value is served first."""

    INTERACTIVE = 0
    BATCH = 1

    @classmethod
    def parse(cls, value: str | None) -> Priority:
        if value is None or value == "":
            return cls.INTERACTIVE
        try:
            return cls[value.strip().upper()]
        except KeyError as exc:
            raise ValueError(f"unknown priority {value!r}") from exc


@dataclass(frozen=True)
class SLO:
    """Latency objective for one priority class.

    ``ttft_s`` bounds time to first token, measured from arrival at the router.
    ``tpot_s`` bounds the mean time per output token after the first; ``None`` means
    the class has no streaming-speed objective (batch work).
    """

    ttft_s: float
    tpot_s: float | None = None


DEFAULT_SLOS: dict[Priority, SLO] = {
    Priority.INTERACTIVE: SLO(ttft_s=1.5, tpot_s=0.10),
    Priority.BATCH: SLO(ttft_s=30.0, tpot_s=None),
}


@dataclass
class Request:
    id: str
    tenant: str
    model: str
    prompt_tokens: int
    max_tokens: int
    blocks: tuple[int, ...]
    """Chained hashes of the prompt's full KV blocks (see ``prefix``)."""
    adapter: str | None = None
    priority: Priority = Priority.INTERACTIVE
    arrival: float = 0.0
    session: str | None = None
    output_tokens: int | None = None
    """Simulation only: the true output length the simulated engine will produce."""
    segments: tuple[tuple[int, int], ...] = ()
    """Simulation only: the ``(segment_id, tokens)`` pieces the prompt is made of."""
    body: dict[str, Any] | None = None
    """HTTP only: the OpenAI-compatible request body to forward upstream."""


EventKind = Literal["first", "chunk", "done"]


@dataclass
class Event:
    """One item of a replica's response stream.

    ``first`` marks the first token (it may carry the first chunk's bytes), ``chunk``
    carries later bytes, and ``done`` closes the stream with usage counts.
    """

    kind: EventKind
    data: bytes = b""
    cached_tokens: int | None = None
    output_tokens: int | None = None


Status = Literal["ok", "rejected", "shed", "failed", "rate_limited", "error"]


@dataclass
class Outcome:
    id: str
    priority: Priority
    status: Status
    arrival: float
    replica: str | None = None
    ttft: float | None = None
    e2e: float | None = None
    output_tokens: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    attempts: int = 0
    slo_met: bool = False
    detail: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def tpot(self) -> float | None:
        if self.ttft is None or self.e2e is None or self.output_tokens < 2:
            return None
        return (self.e2e - self.ttft) / (self.output_tokens - 1)


class ServeMeshError(Exception):
    """Base class for errors the router reports to clients."""

    status_code = 500

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class Rejected(ServeMeshError):
    """Admission control predicted the request would miss its deadline."""

    status_code = 503


class Shed(ServeMeshError):
    """The request waited in the router queue past its deadline."""

    status_code = 503


class NoReplica(ServeMeshError):
    """No healthy replica serves the requested model."""

    status_code = 503


class UpstreamFailed(ServeMeshError):
    """Every attempt failed before the first token."""

    status_code = 502


class ReplicaError(Exception):
    """A replica failed in a way that counts against its health (5xx, reset, refused)."""


class UpstreamClientError(Exception):
    """The replica rejected the request itself (4xx); not retried, not a health signal."""

    def __init__(self, status: int, body: bytes) -> None:
        super().__init__(f"upstream returned {status}")
        self.status = status
        self.body = body
