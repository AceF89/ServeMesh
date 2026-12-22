"""``servemesh replica``: the simulated engine behind an OpenAI-compatible HTTP API.

It stands in for a GPU server in local stacks, demos and CI: same request and stream
format as vLLM (including ``usage.prompt_tokens_details.cached_tokens``), real
wall-clock timing from the engine model, and fault injection on ``/admin/fault`` when
started with ``--allow-faults``.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .engine import EngineProfile
from .prefix import blocks_from_text, canonical_prompt, estimate_tokens, root_hash
from .replica import SimReplica
from .types import Event, ReplicaError
from .types import Request as RouteRequest


def _output_length(text: str, max_tokens: int, low: int = 16, spread: int = 240) -> int:
    h = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=4).digest(), "little")
    return max(1, min(max_tokens, low + h % spread))


def _chunk(cid: str, model: str, delta: dict[str, Any], finish: str | None = None) -> bytes:
    obj = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
           "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return b"data: " + json.dumps(obj, separators=(",", ":")).encode() + b"\n\n"


def create_replica_app(model: str = "base", adapters: list[str] | None = None,
                       profile: EngineProfile | None = None, *,
                       allow_faults: bool = False, replica_id: str = "sim") -> FastAPI:
    sim = SimReplica(replica_id, model=model, profile=profile, stream_tokens=True)
    known_adapters = set(adapters or ())

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await sim.close()

    app = FastAPI(title="ServeMesh simulated replica", lifespan=lifespan)
    app.state.sim = sim

    @app.get("/health")
    async def health() -> Response:
        if sim.fault is not None:
            return JSONResponse({"status": sim.fault}, status_code=503)
        return JSONResponse({"status": "ok"})

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        names = [model, *sorted(known_adapters)]
        return {"object": "list", "data": [{"id": n, "object": "model"} for n in names]}

    @app.get("/load")
    async def load() -> dict[str, Any]:
        return {**sim.engine.load, "stats": vars(sim.engine.stats)}

    @app.post("/admin/fault")
    async def fault(request: Request) -> Response:
        if not allow_faults:
            return JSONResponse({"error": "fault injection disabled"}, status_code=403)
        body = await request.json()
        value = body.get("fault")
        if value not in (None, "down", "hang"):
            return JSONResponse({"error": "fault must be down, hang or null"}, status_code=400)
        sim.set_fault(value)
        return JSONResponse({"fault": value})

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        if sim.fault == "down":
            return JSONResponse({"error": {"message": "replica down"}}, status_code=503)
        try:
            body = await request.json()
            name = body["model"]
            messages = body["messages"]
            max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 256)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return JSONResponse({"error": {"message": "malformed request"}}, status_code=400)
        if name != model and name not in known_adapters:
            return JSONResponse({"error": {"message": f"model {name!r} not found"}},
                                status_code=404)
        adapter = None if name == model else name
        text = canonical_prompt(messages)
        prompt_tokens = estimate_tokens(text)
        req = RouteRequest(
            id=uuid.uuid4().hex, tenant="-", model=model, adapter=adapter,
            prompt_tokens=prompt_tokens, max_tokens=max_tokens,
            blocks=blocks_from_text(root_hash(model, adapter), text),
            output_tokens=_output_length(text, max_tokens),
        )
        cid = f"chatcmpl-{req.id}"
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        events = sim.generate(req)

        def usage(ev: Event) -> dict[str, Any]:
            return {"prompt_tokens": prompt_tokens, "completion_tokens": ev.output_tokens,
                    "total_tokens": prompt_tokens + (ev.output_tokens or 0),
                    "prompt_tokens_details": {"cached_tokens": ev.cached_tokens or 0}}

        if body.get("stream"):
            async def sse() -> AsyncIterator[bytes]:
                try:
                    async for ev in events:
                        if ev.kind == "first":
                            yield _chunk(cid, name, {"role": "assistant", "content": "tok"})
                        elif ev.kind == "chunk":
                            yield _chunk(cid, name, {"content": " tok"})
                        else:
                            finish = "length" if ev.output_tokens == max_tokens else "stop"
                            yield _chunk(cid, name, {}, finish)
                            if include_usage:
                                obj = {"id": cid, "object": "chat.completion.chunk",
                                       "created": int(time.time()), "model": name,
                                       "choices": [], "usage": usage(ev)}
                                yield b"data: " + json.dumps(obj).encode() + b"\n\n"
                    yield b"data: [DONE]\n\n"
                except ReplicaError:
                    return
                finally:
                    await events.aclose()

            return StreamingResponse(sse(), media_type="text/event-stream")

        count = 0
        done: Event | None = None
        try:
            async for ev in events:
                if ev.kind == "done":
                    done = ev
                else:
                    count += 1
        except ReplicaError as exc:
            return JSONResponse({"error": {"message": str(exc)}}, status_code=503)
        finally:
            await events.aclose()
        assert done is not None
        return JSONResponse({
            "id": cid, "object": "chat.completion", "created": int(time.time()), "model": name,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": " ".join(["tok"] * count)}}],
            "usage": usage(done),
        })

    return app
