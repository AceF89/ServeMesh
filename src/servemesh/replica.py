"""Replicas: where the router sends work.

A replica is anything that turns a ``Request`` into a stream of ``Event``s. Two kinds
ship here:

* ``SimReplica`` runs the simulated engine in-process. Benchmarks use it, with fault
  injection for outages and hangs.
* ``HttpReplica`` talks to any OpenAI-compatible server (vLLM, SGLang, llama.cpp's
  server, Ollama, or ``servemesh replica``) over streaming HTTP.
"""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from typing import Any, Literal, Protocol

import httpx

from .engine import Engine, EngineProfile
from .types import Event, ReplicaError, Request, UpstreamClientError

Fault = Literal["down", "hang"] | None


class Replica(Protocol):
    id: str
    model: str

    def generate(self, req: Request) -> AsyncGenerator[Event, None]: ...

    async def health(self) -> bool: ...


class SimReplica:
    def __init__(
        self,
        id: str,
        model: str = "base",
        profile: EngineProfile | None = None,
        *,
        stream_tokens: bool = False,
    ) -> None:
        self.id = id
        self.model = model
        self.profile = profile or EngineProfile()
        self.stream_tokens = stream_tokens
        self._listeners: list[tuple[Callable[[list[int]], None], Callable[[list[int]], None]]] = []
        self.engine = Engine(self.profile, on_stored=self._stored, on_removed=self._removed)
        self.fault: Fault = None

    def subscribe(
        self, stored: Callable[[list[int]], None], removed: Callable[[list[int]], None]
    ) -> None:
        """Receive KV-cache block events (the in-process analogue of vLLM's KV events)."""
        self._listeners.append((stored, removed))

    def _stored(self, blocks: list[int]) -> None:
        for stored, _ in self._listeners:
            stored(blocks)

    def _removed(self, blocks: list[int]) -> None:
        for _, removed in self._listeners:
            removed(blocks)

    def set_fault(self, fault: Fault) -> None:
        """``down`` refuses connections and kills in-flight streams; ``hang`` accepts
        requests and never answers. Clearing a fault after ``down`` restarts the engine
        with an empty cache."""
        if fault == "down":
            self.engine.fail_all(ReplicaError(f"{self.id}: connection reset"))
            self.engine.reset_cache()
        self.fault = fault

    async def generate(self, req: Request) -> AsyncGenerator[Event, None]:
        if self.fault == "down":
            raise ReplicaError(f"{self.id}: connection refused")
        if self.fault == "hang":
            await asyncio.Event().wait()
        seq = self.engine.submit(req, stream_tokens=self.stream_tokens)
        try:
            while True:
                item = await seq.out.get()
                if isinstance(item, BaseException):
                    raise item
                yield item
                if item.kind == "done":
                    return
        finally:
            self.engine.abort(seq)

    async def health(self) -> bool:
        return self.fault is None

    async def close(self) -> None:
        await self.engine.close()


def _has_output(chunk: dict[str, Any]) -> bool:
    for choice in chunk.get("choices") or ():
        delta = choice.get("delta") or {}
        if delta.get("content") or delta.get("tool_calls") or delta.get("reasoning_content"):
            return True
        if choice.get("finish_reason"):
            return True
    return False


class HttpReplica:
    """An OpenAI-compatible upstream, consumed as a stream so the router sees TTFT."""

    def __init__(
        self,
        id: str,
        url: str,
        model: str,
        *,
        client: httpx.AsyncClient,
        upstream_model: str | None = None,
        adapters: dict[str, str] | None = None,
        api_key: str | None = None,
        health_path: str = "/health",
    ) -> None:
        self.id = id
        self.health_path = health_path
        self.url = url.rstrip("/")
        self.model = model
        self.upstream_model = upstream_model or model
        self.adapters = adapters or {}
        self.client = client
        self._headers = {"authorization": f"Bearer {api_key}"} if api_key else {}

    def upstream_name(self, adapter: str | None) -> str:
        if adapter is None:
            return self.upstream_model
        try:
            return self.adapters[adapter]
        except KeyError as exc:
            raise UpstreamClientError(
                404, json.dumps({"error": {"message": f"unknown adapter {adapter!r}"}}).encode()
            ) from exc

    async def generate(self, req: Request) -> AsyncGenerator[Event, None]:
        if req.body is None:
            raise ValueError("HttpReplica needs the request body")
        body = dict(req.body)
        body["model"] = self.upstream_name(req.adapter)
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
        client_model = req.body.get("model", req.model)
        cached: int | None = None
        output: int | None = None
        pending: list[bytes] = []
        sent_first = False
        complete = False
        try:
            async with self.client.stream(
                "POST", f"{self.url}/v1/chat/completions", json=body, headers=self._headers
            ) as resp:
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise ReplicaError(f"{self.id}: upstream {resp.status_code}")
                if resp.status_code >= 400:
                    raise UpstreamClientError(resp.status_code, await resp.aread())
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        complete = True
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError as exc:
                        raise ReplicaError(f"{self.id}: malformed stream") from exc
                    usage = chunk.get("usage")
                    if usage:
                        details = usage.get("prompt_tokens_details") or {}
                        cached = details.get("cached_tokens")
                        output = usage.get("completion_tokens")
                    chunk["model"] = client_model
                    data = b"data: " + json.dumps(chunk, separators=(",", ":")).encode() + b"\n\n"
                    if not sent_first:
                        pending.append(data)
                        if _has_output(chunk):
                            sent_first = True
                            yield Event("first", data=b"".join(pending), cached_tokens=cached)
                            pending = []
                    else:
                        yield Event("chunk", data=data)
        except httpx.TransportError as exc:
            raise ReplicaError(f"{self.id}: {type(exc).__name__}") from exc
        if not complete:
            raise ReplicaError(f"{self.id}: stream ended before [DONE]")
        if not sent_first:
            yield Event("first", data=b"".join(pending), cached_tokens=cached)
        yield Event("done", cached_tokens=cached, output_tokens=output)

    async def health(self) -> bool:
        try:
            resp = await self.client.get(f"{self.url}{self.health_path}", timeout=2.0)
        except httpx.HTTPError:
            return False
        return resp.status_code == 200
