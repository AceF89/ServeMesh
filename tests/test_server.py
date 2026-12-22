from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from servemesh.config import parse
from servemesh.replica import HttpReplica
from servemesh.replica_server import create_replica_app
from servemesh.server import assemble, create_app

SYSTEM = {"role": "system", "content": "You are a careful assistant. " * 120}


def cfg_dict(**over):
    base = {
        "replicas": [
            {"id": "r1", "url": "http://r1", "model": "base", "adapters": {"support": "support"}},
            {"id": "r2", "url": "http://r2", "model": "base", "adapters": {"support": "support"}},
        ],
        "tenants": [{"name": "search", "key": "k-search", "tokens_per_s": 100000},
                    {"name": "tiny", "key": "k-tiny", "tokens_per_s": 10, "burst": 2000}],
        "admin_key": "k-admin",
        # httpx's ASGI transport delivers a response only once it is complete, so the
        # first token arrives with the last one; keep hang detection out of the way.
        "router": {"first_token_timeout_floor_s": 30.0},
    }
    base.update(over)
    return base


class Stack:
    """The router app wired to two in-process replica apps over ASGI transports."""

    def __init__(self, raw=None):
        self.cfg = parse(raw or cfg_dict(), env={})
        self.replica_apps = [create_replica_app("base", ["support"], allow_faults=True,
                                                replica_id=s.id) for s in self.cfg.replicas]
        self.clients = [httpx.AsyncClient(transport=httpx.ASGITransport(app=a),
                                           base_url=s.url)
                        for a, s in zip(self.replica_apps, self.cfg.replicas, strict=True)]
        replicas = [HttpReplica(s.id, s.url, s.model, client=c, adapters=s.adapters)
                    for s, c in zip(self.cfg.replicas, self.clients, strict=True)]
        self.app = create_app(self.cfg, replicas=replicas)
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),
                                      base_url="http://router")

    async def close(self):
        await self.http.aclose()
        for c in self.clients:
            await c.aclose()
        for a in self.replica_apps:
            await a.state.sim.close()

    async def chat(self, key="k-search", headers=None, **body):
        body.setdefault("model", "base")
        body.setdefault("messages", [SYSTEM, {"role": "user", "content": "hello"}])
        h = {"authorization": f"Bearer {key}", **(headers or {})}
        return await self.http.post("/v1/chat/completions", json=body, headers=h)


def run(coro_fn):
    async def main():
        stack = Stack()
        try:
            return await coro_fn(stack)
        finally:
            await stack.close()

    return asyncio.run(main())


def test_non_streaming_completion_and_cache_reuse():
    async def body(s: Stack):
        r1 = await s.chat(max_tokens=12)
        r2 = await s.chat(max_tokens=12)
        return r1, r2

    r1, r2 = run(body)
    assert r1.status_code == 200
    data = r1.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["content"].startswith("tok")
    assert data["usage"]["completion_tokens"] <= 12
    assert r2.headers["x-servemesh-replica"] == r1.headers["x-servemesh-replica"]
    assert r2.json()["usage"]["prompt_tokens_details"]["cached_tokens"] > 500


def test_streaming_completion_ends_with_done():
    async def body(s: Stack):
        return await s.chat(model="base:support", stream=True, max_tokens=5,
                            headers={"x-priority": "batch"})

    r = run(body)
    assert r.status_code == 200
    lines = [ln for ln in r.text.split("\n") if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
    assert all(c["model"] == "base:support" for c in chunks)
    assert chunks[-1]["usage"]["completion_tokens"] >= 1


def test_request_validation_and_auth():
    async def body(s: Stack):
        return [
            (await s.chat(key="wrong")).status_code,
            (await s.chat(messages=[])).status_code,
            (await s.chat(max_tokens=0)).status_code,
            (await s.chat(model="base:unknown")).status_code,
            (await s.chat(model="other")).status_code,
            (await s.chat(headers={"x-priority": "urgent"})).status_code,
            (await s.http.post("/v1/chat/completions", content=b"{not json",
                               headers={"authorization": "Bearer k-search"})).status_code,
        ]

    assert run(body) == [401, 400, 400, 404, 404, 400, 400]


def test_token_rate_limit_returns_429_with_retry_after():
    async def body(s: Stack):
        first = await s.chat(key="k-tiny", max_tokens=200)
        return first, await s.chat(key="k-tiny", max_tokens=200)

    first, r = run(body)
    assert first.status_code == 200
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) >= 1


def test_failover_when_a_replica_returns_503():
    async def body(s: Stack):
        s.replica_apps[0].state.sim.set_fault("down")
        rs = [await s.chat(messages=[SYSTEM, {"role": "user", "content": str(i)}])
              for i in range(4)]
        return rs

    rs = run(body)
    assert all(r.status_code == 200 for r in rs)
    assert all(r.headers["x-servemesh-replica"] == "r2" for r in rs)


def test_models_metrics_admin_and_health():
    async def body(s: Stack):
        await s.chat()
        models = await s.http.get("/v1/models", headers={"authorization": "Bearer k-search"})
        metrics = await s.http.get("/metrics")
        denied = await s.http.get("/admin/state", headers={"authorization": "Bearer k-search"})
        state = await s.http.get("/admin/state", headers={"authorization": "Bearer k-admin"})
        ready = await s.http.get("/readyz")
        return models, metrics, denied, state, ready

    models, metrics, denied, state, ready = run(body)
    assert {m["id"] for m in models.json()["data"]} == {"base", "base:support"}
    assert 'servemesh_requests_total{outcome="ok",priority="interactive"} 1.0' in metrics.text
    assert "servemesh_replica_inflight" in metrics.text
    assert denied.status_code == 403
    assert {r["id"] for r in state.json()["replicas"]} == {"r1", "r2"}
    assert ready.status_code == 200


def test_assemble_merges_content_and_tool_calls():
    chunks = [
        b'data: {"id":"x","choices":[{"delta":{"role":"assistant","content":"Hel"}}]}\n\n',
        b'data: {"id":"x","choices":[{"delta":{"content":"lo"}}]}\n\n',
        b'data: {"id":"x","choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1",'
        b'"function":{"name":"get","arguments":"{\\"a\\""}}]}}]}\n\n',
        b'data: {"id":"x","choices":[{"delta":{"tool_calls":[{"index":0,'
        b'"function":{"arguments":":1}"}}]},"finish_reason":"tool_calls"}]}\n\n',
        b'data: {"id":"x","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n',
    ]
    out = assemble(chunks, "m")
    msg = out["choices"][0]["message"]
    assert msg["content"] == "Hello"
    assert msg["tool_calls"][0]["function"] == {"name": "get", "arguments": '{"a":1}'}
    assert out["choices"][0]["finish_reason"] == "tool_calls"
    assert out["usage"]["completion_tokens"] == 2


def test_config_expansion_and_errors(tmp_path: Path):
    from servemesh.config import expand, load

    assert expand("${A:-x}-${B}", {"B": "y"}) == "x-y"
    with pytest.raises(KeyError):
        expand("${MISSING}", {})
    path = tmp_path / "c.yaml"
    path.write_text("replicas: []\n")
    with pytest.raises(ValueError):
        load(path, env={})
    raw = cfg_dict(router={"policy": "slo", "slos": {"interactive": {"ttft_s": 0.8}}})
    cfg = parse(raw, env={})
    from servemesh.types import Priority

    assert cfg.router.slos[Priority.INTERACTIVE].ttft_s == 0.8
    assert cfg.router.slos[Priority.INTERACTIVE].tpot_s is None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_end_to_end_over_real_sockets(tmp_path: Path):
    """Router and two replicas as separate processes; stream through real HTTP."""
    exe = [sys.executable, "-m", "servemesh.cli"]
    p1, p2, pr = _free_port(), _free_port(), _free_port()
    config = tmp_path / "router.yaml"
    config.write_text(f"""
replicas:
  - {{id: r1, url: "http://127.0.0.1:{p1}", model: base}}
  - {{id: r2, url: "http://127.0.0.1:{p2}", model: base}}
tenants:
  - {{name: demo, key: "${{DEMO_KEY}}"}}
""")
    env = {**os.environ, "DEMO_KEY": "k-demo"}
    procs = [
        subprocess.Popen([*exe, "replica", "--port", str(p1), "--allow-faults"]),
        subprocess.Popen([*exe, "replica", "--port", str(p2)]),
        subprocess.Popen([*exe, "serve", "-c", str(config), "--port", str(pr)], env=env),
    ]
    try:
        base = f"http://127.0.0.1:{pr}"
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                if httpx.get(f"{base}/readyz", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        headers = {"authorization": "Bearer k-demo"}
        body = {"model": "base", "messages": [SYSTEM], "max_tokens": 6, "stream": True}
        with httpx.stream("POST", f"{base}/v1/chat/completions", json=body,
                          headers=headers, timeout=10) as r:
            lines = [ln for ln in r.iter_lines() if ln]
        assert r.status_code == 200 and lines[-1] == "data: [DONE]"
        httpx.post(f"http://127.0.0.1:{p1}/admin/fault", json={"fault": "down"}, timeout=5)
        codes = [httpx.post(f"{base}/v1/chat/completions", headers=headers, timeout=10,
                            json={"model": "base", "max_tokens": 3,
                                  "messages": [{"role": "user", "content": f"q{i}"}]})
                 for i in range(4)]
        assert all(c.status_code == 200 for c in codes)
        assert {c.headers["x-servemesh-replica"] for c in codes} == {"r2"}
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(timeout=10)
