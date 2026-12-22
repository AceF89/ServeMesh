# ServeMesh

An SLO-aware router for self-hosted LLM inference. It sits in front of a pool of model
replicas (vLLM, SGLang, llama.cpp, Ollama, anything OpenAI-compatible) and decides, per
request, which replica can answer within the latency objective while doing the least GPU
work, or refuses early when none can.

Ordinary load balancers treat requests as equally expensive and replicas as
interchangeable. For LLM serving neither is true: a replica that already holds a prompt's
prefix in its KV cache skips most of the prefill, time to first token is set by the work
queued ahead, overload collapses instead of degrading, and accelerator utilization reads
near 100% at a fraction of capacity. ServeMesh models all four.

```
client ─► auth ─► token limit (Redis, leased) ─► admission ─► EDF router queue ─► replica
                       429                          503              503 (shed)     │
                                                                  failover ◄────────┘
```

## Results

Every number below comes from `servemesh bench`, which replays the same deterministic
traffic through each policy on a discrete-event simulation of the engines (continuous
batching, chunked prefill, paged KV with prefix caching and LRU eviction, preemption,
LoRA slots). The CI job `benchmark-gate` re-runs it and fails the build if a requirement
regresses. Full tables: [results/benchmark.md](results/benchmark.md).

**Placement under heavy load** (4 replicas, 24 req/s, long system prompts and multi-turn
chats; SLO: first token within 1.5 s, 100 ms per output token):

| Policy | SLO attainment | TTFT p99 | Prefix cache hit | Prefill work |
|---|---|---|---|---|
| round robin | 16.7% | 107 s | 48% | 11.1 M tokens |
| least outstanding | 17.4% | 107 s | 49% | 11.1 M |
| consistent hash (sticky sessions) | 22.1% | 110 s | 54% | 10.0 M |
| prefix affinity (cache only) | 57.8% | 17.9 s | 76% | 5.4 M |
| ServeMesh without queue and admission | 48.5% | 68.5 s | 67% | 7.3 M |
| **ServeMesh** | **90.5%** | **1.7 s** | 74% | 5.2 M |

At this load cache-blind balancers collapse: every request pays its full prefill and the
queues never drain. Cache affinity alone keeps throughput but creates hot spots. The
ablation row matters: ranking by predicted latency without the router queue and
admission control does worse than plain cache affinity.

**Other suites** (all gates pass):

| Suite | Result |
|---|---|
| Overload spike 16 → 40 → 16 req/s | 92.6% attainment vs 53.8% (prefix affinity) and 20.2% (least outstanding); back within SLO 70 s after the spike vs 160 s and never |
| Prefix index | Router-side model of each replica's cache, resized from the `cached_tokens` replicas report: 90.5% attainment vs 88.9% with a fixed-size model and 71.5% with none; exact KV events reach 93.0% |
| 24 LoRA adapters, 8 slots per replica | 286 adapter loads vs 366 to 480; 87.4% attainment vs 72.5% best baseline |
| Replica refuses connections, another hangs | 4 failed requests of 3,671 vs 192 for the baseline; no request stuck on the hung replica |
| Autoscaling, 30 min with a spike, 90 s cold starts | 99.2% attainment on 2.16 replica-hours; utilization-based scaling: 5.39 replica-hours (it sees ~100% busy at any load); queue-depth scaling: 96.1% on 2.19 |
| Token limits across 3 regions | Leased limits admit 0.98x the limit under 1.5x demand (never more); 0.28 store calls per request vs 2.0 for a central bucket; per-router limiters admit 1.40x |

## How it decides

1. **Predict.** For each replica: un-started prefill already dispatched there, plus the
   uncached part of this prompt, at the replica's measured prefill rate, slowed by the
   decode batch sharing each step; plus an adapter load if the LoRA adapter is not
   resident; plus a slot wait if the batch is full.
2. **Rank (`slo` policy).** Replicas whose prediction fits the dispatch horizon are
   feasible; among them the one with the most cached prefix wins. Ranking by predicted
   latency alone sends requests to idle replicas that lack their prefix, and the extra
   prefill compounds into queues. A cache miss costs every request on that replica.
3. **Admit.** If even the best prediction, plus the router queue ahead, scaled by a
   running observed/predicted factor, does not fit in 70% of the time left, refuse now
   with `Retry-After`. A doomed request still costs a full prefill.
4. **Queue.** Hold work in the router, ordered by priority then earliest deadline, until
   a replica can start it within the horizon. Engine queues are first-come first-served
   and cannot be taken back, so batch work queued there would block interactive work.
5. **Fail over.** The first token must arrive within `max(0.5 s, 4 × prediction)`.
   Errors eject the replica at once, timeouts after two in a row, with exponential
   backoff. Retries skip admission. Nothing is retried after the first token is sent.

Design notes and the decisions behind them: [docs/DESIGN.md](docs/DESIGN.md).
Operations and alerts: [docs/RUNBOOK.md](docs/RUNBOOK.md).

## Run it

```bash
uv venv && uv pip install -e ".[dev]"
.venv/bin/servemesh bench --out results        # all suites, about 9 minutes
.venv/bin/pytest -q
```

A local stack with three simulated GPU replicas, Redis, Prometheus and a provisioned
Grafana dashboard:

```bash
export DEMO_TENANT_KEY=local-demo-key   # the compose default
docker compose -f deploy/docker-compose.yml up -d --build
curl localhost:8000/v1/chat/completions -H "authorization: Bearer $DEMO_TENANT_KEY" \
  -H 'content-type: application/json' \
  -d '{"model":"base","messages":[{"role":"user","content":"hello"}],"stream":true}'
```

Real replicas: [deploy/ollama](deploy/ollama) runs two Ollama replicas behind the router;
`servemesh loadtest` replays the benchmark workload as real text against any endpoint.
For vLLM or SGLang, point `replicas[].url` at the servers and set each replica's
`profile` from a measurement (see the runbook).

### API

`POST /v1/chat/completions` (OpenAI-compatible, streaming or not):

- `model`: `base` or `base:<adapter>`
- `X-Priority: interactive | batch`, `X-Session-Id` (optional)
- responses carry `X-ServeMesh-Replica` and `X-ServeMesh-Attempts`
- refusals: `429` (token limit), `503` (admission or shed, with `Retry-After`), `502`
  (every attempt failed)

Also `GET /v1/models`, `/healthz`, `/readyz`, `/metrics` (Prometheus) and `/admin/state`
(admin key). Configuration: [config/servemesh.example.yaml](config/servemesh.example.yaml);
secrets and upstream model names come from the environment ([.env.example](.env.example)).

## Layout

```
src/servemesh/
  engine.py        simulated inference engine (batching, paged KV, prefix cache, LoRA)
  router.py        prediction, admission, EDF queue, dispatch, failover, ejection
  policies.py      round robin, least outstanding, P2C, consistent hash, prefix affinity, slo
  prefix.py        chained block hashes; the router's per-replica cache index
  ratelimit.py     local, central (Redis Lua) and leased token buckets; fail-safe fallback
  autoscale.py     utilization, queue-depth and SLO (engine-seconds) scaling policies
  server.py        HTTP router (FastAPI): auth, limits, streaming proxy, metrics, tracing
  replica_server.py  the simulated engine behind an OpenAI-compatible API
  bench/           benchmark suites and the CI gate
deploy/            compose stack, Prometheus, Grafana dashboard, Ollama example
```

## Limits

- The simulator's step-cost model is linear and its constants are plausible for an 8B
  model on one 48 GB accelerator, not measured on one. It does not model attention cost
  growing with context, speculative decoding, or prefill/decode disaggregation. The
  benchmarks compare policies on identical traffic; absolute numbers are not hardware
  claims.
- Prediction quality depends on each replica's profile. Measure it.
- Ollama reports no cached-token counts, so with Ollama the prefix index cannot adapt.
- Requests are not retried after the first token, by design.

## License

MIT
