"""The HTTP router: an OpenAI-compatible ``/v1/chat/completions`` in front of replicas.

Clients name a model as ``<model>`` or ``<model>:<adapter>``, mark background work with
``X-Priority: batch``, and may pin a conversation with ``X-Session-Id``. Responses carry
``X-ServeMesh-Replica`` and ``X-ServeMesh-Attempts``; refusals carry ``Retry-After``.
"""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from opentelemetry import trace
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .clock import now
from .config import Config, key_digest
from .metrics import Metrics
from .prefix import blocks_from_text, canonical_prompt, estimate_tokens, root_hash
from .ratelimit import (
    CentralLimiter,
    FailSafeLimiter,
    LeasedLimiter,
    Limiter,
    LocalLimiter,
    RedisBucketStore,
)
from .replica import HttpReplica, Replica
from .router import Router, Trace, refusal_status
from .types import (
    Event,
    Outcome,
    Priority,
    ReplicaError,
    ServeMeshError,
    UpstreamClientError,
)
from .types import Request as RouteRequest

log = logging.getLogger("servemesh")
tracer = trace.get_tracer("servemesh")


def _error(status: int, message: str, kind: str, retry_after: float | None = None) -> JSONResponse:
    headers = {}
    if retry_after is not None and retry_after != float("inf"):
        headers["retry-after"] = str(max(1, round(retry_after + 0.5)))
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status,
                        headers=headers)


def _bearer(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip()
    return None


def _merge_tool_calls(acc: list[dict[str, Any]], deltas: list[dict[str, Any]]) -> None:
    for d in deltas:
        idx = d.get("index", len(acc))
        while len(acc) <= idx:
            acc.append({"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
        call = acc[idx]
        if d.get("id"):
            call["id"] = d["id"]
        fn = d.get("function") or {}
        call["function"]["name"] += fn.get("name") or ""
        call["function"]["arguments"] += fn.get("arguments") or ""


def assemble(chunks: list[bytes], model: str) -> dict[str, Any]:
    """Turn a streamed chat completion back into the non-streaming response shape."""
    content: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    finish = None
    usage = None
    cid = f"chatcmpl-{uuid.uuid4().hex}"
    for raw in chunks:
        for line in raw.split(b"\n"):
            if not line.startswith(b"data: "):
                continue
            obj = json.loads(line[6:])
            cid = obj.get("id", cid)
            usage = obj.get("usage") or usage
            for choice in obj.get("choices") or ():
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    content.append(delta["content"])
                if delta.get("tool_calls"):
                    _merge_tool_calls(tool_calls, delta["tool_calls"])
                finish = choice.get("finish_reason") or finish
    message: dict[str, Any] = {"role": "assistant", "content": "".join(content) or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": cid, "object": "chat.completion", "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish or "stop"}],
        "usage": usage,
    }


class App:
    """Owns the router, limiter and upstream client for one FastAPI application."""

    def __init__(self, cfg: Config, replicas: list[Replica] | None = None,
                 client: httpx.AsyncClient | None = None) -> None:
        self.cfg = cfg
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(connect=2.0, read=60.0, write=10.0, pool=5.0),
            limits=httpx.Limits(max_connections=1000, max_keepalive_connections=200),
        )
        self.router = Router(cfg.router, on_outcome=self._on_outcome)
        if replicas is None:
            replicas = [
                HttpReplica(s.id, s.url, s.model, client=self.client,
                            upstream_model=s.upstream_model, adapters=s.adapters,
                            api_key=s.api_key, health_path=s.health_path)
                for s in cfg.replicas
            ]
        for spec, rep in zip(cfg.replicas, replicas, strict=True):
            self.router.add_replica(rep, spec.profile)
        self.limiter = self._limiter()
        self.metrics = Metrics(self.router, lambda: getattr(self.limiter, "degraded", False))
        self.tenants = {t.key_digest: t for t in cfg.tenants}
        self.models = sorted({s.model for s in cfg.replicas}
                             | {f"{s.model}:{a}" for s in cfg.replicas for a in s.adapters})
        self.known_models = frozenset(self.models)
        self._health_task: asyncio.Task[None] | None = None

    def _limiter(self) -> Limiter:
        limits = {t.name: t.limit for t in self.cfg.tenants if t.limit is not None}
        rl = self.cfg.ratelimit
        if rl.backend == "memory":
            return LocalLimiter(limits)
        if rl.backend != "redis" or not rl.redis_url:
            raise ValueError("ratelimit backend must be 'memory' or 'redis' with a redis_url")
        store = RedisBucketStore.from_url(rl.redis_url)
        primary: Limiter
        if rl.mode == "central":
            primary = CentralLimiter(store, limits)
        elif rl.mode == "leased":
            primary = LeasedLimiter(store, limits, lease_tokens=rl.lease_tokens,
                                    lease_ttl_s=rl.lease_ttl_s)
        else:
            raise ValueError(f"unknown ratelimit mode {rl.mode!r}")
        self._store: RedisBucketStore | None = store
        return FailSafeLimiter(primary, LocalLimiter(limits, share=rl.fallback_share))

    def _on_outcome(self, out: Outcome) -> None:
        self.metrics.record(out)

    async def start(self) -> None:
        self._health_task = asyncio.create_task(self._health_loop())

    async def stop(self) -> None:
        if self._health_task is not None:
            self._health_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._health_task
        inner = getattr(self.limiter, "primary", None)
        if isinstance(inner, LeasedLimiter):
            with contextlib.suppress(Exception):
                await inner.flush()
        store = getattr(self, "_store", None)
        if store is not None:
            await store.close()
        await self.client.aclose()

    async def _health_loop(self) -> None:
        while True:
            await asyncio.sleep(self.cfg.health_interval_s)
            for view in list(self.router.views.values()):
                ok = await view.replica.health()
                if not ok and now() >= view.eject_until:
                    view.eject(self.cfg.router.eject_base_s, self.cfg.router.eject_max_s)
                    self.router.stats.ejections += 1
                    log.warning("replica %s failed its health check", view.id)

    def tenant(self, request: Request) -> str | None:
        key = _bearer(request)
        if key is None:
            return None
        digest = key_digest(key)
        for known, spec in self.tenants.items():
            if hmac.compare_digest(known, digest):
                return spec.name
        return None

    def admin(self, request: Request) -> bool:
        key = _bearer(request)
        want = self.cfg.admin_key_digest
        return bool(key and want and hmac.compare_digest(key_digest(key), want))


def _parse(body: Any, cfg: Config) -> tuple[str, str | None, int, list[dict[str, Any]]]:
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("'model' is required")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or not all(
            isinstance(m, dict) for m in messages):
        raise ValueError("'messages' must be a non-empty list of objects")
    max_tokens = body.get("max_completion_tokens", body.get("max_tokens", cfg.default_max_tokens))
    if (not isinstance(max_tokens, int) or isinstance(max_tokens, bool)
            or not 1 <= max_tokens <= 65536):
        raise ValueError("'max_tokens' must be an integer between 1 and 65536")
    base, _, adapter = model.partition(":")
    return base, adapter or None, max_tokens, messages


def create_app(cfg: Config, replicas: list[Replica] | None = None,
               client: httpx.AsyncClient | None = None) -> FastAPI:
    state = App(cfg, replicas, client)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await state.start()
        try:
            yield
        finally:
            await state.stop()

    app = FastAPI(title="ServeMesh", lifespan=lifespan)
    app.state.servemesh = state

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> Response:
        t = now()
        ready = any(t >= v.eject_until and not v.draining for v in state.router.views.values())
        return JSONResponse({"ready": ready}, status_code=200 if ready else 503)

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(state.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models")
    async def models(request: Request) -> Response:
        if state.tenant(request) is None:
            return _error(401, "invalid API key", "authentication_error")
        return JSONResponse({"object": "list", "data": [
            {"id": m, "object": "model", "owned_by": "servemesh"} for m in state.models]})

    @app.get("/admin/state")
    async def admin_state(request: Request) -> Response:
        if not state.admin(request):
            return _error(403, "admin key required", "permission_error")
        return JSONResponse(state.router.snapshot())

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        tenant = state.tenant(request)
        if tenant is None:
            return _error(401, "invalid API key", "authentication_error")
        raw = await request.body()
        if len(raw) > cfg.max_body_bytes:
            return _error(413, "request body too large", "invalid_request_error")
        try:
            body = json.loads(raw)
            model, adapter, max_tokens, messages = _parse(body, cfg)
            priority = Priority.parse(request.headers.get("x-priority"))
        except (ValueError, json.JSONDecodeError) as exc:
            return _error(400, str(exc), "invalid_request_error")
        if body["model"] not in state.known_models:
            return _error(404, f"model {body['model']!r} is not served here",
                          "invalid_request_error")
        text = canonical_prompt(messages)
        prompt_tokens = estimate_tokens(text)
        req = RouteRequest(
            id=uuid.uuid4().hex, tenant=tenant, model=model, adapter=adapter,
            prompt_tokens=prompt_tokens, max_tokens=max_tokens,
            blocks=blocks_from_text(root_hash(model, adapter), text),
            priority=priority, arrival=now(), session=request.headers.get("x-session-id"),
            body=body,
        )
        reserved = prompt_tokens + max_tokens
        decision = await state.limiter.acquire(tenant, reserved)
        if not decision.allowed:
            state.metrics.rate_limited.labels(tenant).inc()
            return _error(429, "token rate limit exceeded", "rate_limit_error",
                          decision.retry_after)
        out = Outcome(id=req.id, priority=priority, status="ok", arrival=req.arrival,
                      prompt_tokens=prompt_tokens)
        tr = Trace()
        stream = state.router.stream(req, tr)
        with tracer.start_as_current_span(f"chat {model}") as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.request.model", body["model"])
            span.set_attribute("gen_ai.request.max_tokens", max_tokens)
            span.set_attribute("servemesh.priority", priority.name.lower())
            try:
                first = await stream.__anext__()
            except ServeMeshError as exc:
                await state.limiter.settle(tenant, reserved, 0)
                out.status = refusal_status(exc)
                out.detail = str(exc)
                state.metrics.record(out)
                span.set_attribute("error.type", type(exc).__name__)
                return _error(exc.status_code, str(exc), "overloaded_error"
                              if exc.status_code == 503 else "upstream_error", exc.retry_after)
            except UpstreamClientError as exc:
                await state.limiter.settle(tenant, reserved, 0)
                out.status = "error"
                state.metrics.record(out)
                return Response(exc.body, status_code=exc.status, media_type="application/json")
            out.ttft = now() - req.arrival
            span.set_attribute("servemesh.replica", tr.replica or "")
            span.set_attribute("servemesh.attempts", tr.attempts)
            span.set_attribute("servemesh.queued_s", tr.queued_s)
            span.set_attribute("gen_ai.usage.input_tokens", prompt_tokens)
        headers = {"x-servemesh-replica": tr.replica or "",
                   "x-servemesh-attempts": str(tr.attempts)}

        async def finish(done: Event | None) -> None:
            used = reserved
            if done is not None and done.output_tokens is not None:
                used = prompt_tokens + done.output_tokens
                out.output_tokens = done.output_tokens
            out.e2e = now() - req.arrival
            out.cached_tokens = tr.cached_tokens
            out.replica, out.attempts = tr.replica, tr.attempts
            out.slo_met = state.router.slo_met(out)
            state.metrics.record(out)
            await state.limiter.settle(tenant, reserved, used)

        if body.get("stream"):
            async def sse() -> AsyncIterator[bytes]:
                done: Event | None = None
                try:
                    yield first.data
                    async for ev in stream:
                        if ev.kind == "done":
                            done = ev
                        elif ev.data:
                            yield ev.data
                    yield b"data: [DONE]\n\n"
                except ReplicaError as exc:
                    out.status = "error"
                    err = {"error": {"message": f"upstream failed mid-stream: {exc}",
                                     "type": "upstream_error"}}
                    yield b"data: " + json.dumps(err).encode() + b"\n\n"
                finally:
                    await stream.aclose()
                    await finish(done)

            return StreamingResponse(sse(), media_type="text/event-stream", headers=headers)

        chunks = [first.data]
        done: Event | None = None
        try:
            async for ev in stream:
                if ev.kind == "done":
                    done = ev
                elif ev.data:
                    chunks.append(ev.data)
        except ReplicaError as exc:
            out.status = "error"
            await finish(done)
            return _error(502, f"upstream failed mid-stream: {exc}", "upstream_error")
        await finish(done)
        return JSONResponse(assemble(chunks, body["model"]), headers=headers)

    return app
