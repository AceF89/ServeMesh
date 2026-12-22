"""Configuration: a YAML file with ``${VAR}`` and ``${VAR:-default}`` expansion.

Secrets (tenant keys, upstream keys, Redis URLs) and upstream model names come from the
environment, never from the file itself.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .engine import EngineProfile
from .ratelimit import Limit
from .router import RouterConfig
from .types import SLO, Priority

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand(value: Any, env: dict[str, str] | None = None) -> Any:
    env = dict(os.environ) if env is None else env
    if isinstance(value, str):
        def sub(m: re.Match[str]) -> str:
            name, default = m.group(1), m.group(2)
            if name in env:
                return env[name]
            if default is not None:
                return default
            raise KeyError(f"environment variable {name} is not set")
        return _VAR.sub(sub, value)
    if isinstance(value, list):
        return [expand(v, env) for v in value]
    if isinstance(value, dict):
        return {k: expand(v, env) for k, v in value.items()}
    return value


def key_digest(key: str) -> bytes:
    return hashlib.sha256(key.encode()).digest()


@dataclass
class ReplicaSpec:
    id: str
    url: str
    model: str
    upstream_model: str | None = None
    adapters: dict[str, str] = field(default_factory=dict)
    api_key: str | None = None
    health_path: str = "/health"
    profile: EngineProfile = field(default_factory=EngineProfile)


@dataclass
class TenantSpec:
    name: str
    key_digest: bytes
    limit: Limit | None


@dataclass
class RateLimitSpec:
    backend: str = "memory"
    redis_url: str | None = None
    mode: str = "leased"
    lease_tokens: int = 1000
    lease_ttl_s: float = 5.0
    fallback_share: float = 0.5


@dataclass
class Config:
    replicas: list[ReplicaSpec]
    router: RouterConfig = field(default_factory=RouterConfig)
    tenants: list[TenantSpec] = field(default_factory=list)
    ratelimit: RateLimitSpec = field(default_factory=RateLimitSpec)
    health_interval_s: float = 5.0
    admin_key_digest: bytes | None = None
    default_max_tokens: int = 1024
    max_body_bytes: int = 4 * 1024 * 1024


def _router(data: dict[str, Any]) -> RouterConfig:
    data = dict(data)
    slos_in = data.pop("slos", None)
    cfg = RouterConfig(**data)
    if slos_in:
        for name, slo in slos_in.items():
            cfg.slos[Priority.parse(name)] = SLO(float(slo["ttft_s"]),
                                                 None if slo.get("tpot_s") is None
                                                 else float(slo["tpot_s"]))
    return cfg


def parse(raw: dict[str, Any], env: dict[str, str] | None = None) -> Config:
    data = expand(raw, env)
    replicas = [
        ReplicaSpec(
            id=r["id"], url=r["url"], model=r["model"],
            upstream_model=r.get("upstream_model"),
            adapters=dict(r.get("adapters") or {}),
            api_key=r.get("api_key") or None,
            health_path=r.get("health_path", "/health"),
            profile=EngineProfile.from_dict(r.get("profile")),
        )
        for r in data.get("replicas") or []
    ]
    if not replicas:
        raise ValueError("config needs at least one replica")
    if len({r.id for r in replicas}) != len(replicas):
        raise ValueError("replica ids must be unique")
    tenants = []
    for t in data.get("tenants") or []:
        key = t.get("key")
        if not key:
            raise ValueError(f"tenant {t.get('name')!r} has no key")
        limit = None
        if t.get("tokens_per_s"):
            rate = float(t["tokens_per_s"])
            limit = Limit(rate, float(t.get("burst", rate * 4)))
        tenants.append(TenantSpec(t["name"], key_digest(key), limit))
    admin = data.get("admin_key")
    return Config(
        replicas=replicas,
        router=_router(data.get("router") or {}),
        tenants=tenants,
        ratelimit=RateLimitSpec(**(data.get("ratelimit") or {})),
        health_interval_s=float(data.get("health_interval_s", 5.0)),
        admin_key_digest=key_digest(admin) if admin else None,
        default_max_tokens=int(data.get("default_max_tokens", 1024)),
    )


def load(path: str | Path, env: dict[str, str] | None = None) -> Config:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError("config root must be a mapping")
    return parse(raw, env)
