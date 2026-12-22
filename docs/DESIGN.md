# ServeMesh design

## Problem

Teams that move inference off paid APIs onto their own GPUs run a pool of model
replicas (vLLM, SGLang, TGI, llama.cpp, Ollama) and put a load balancer in front. Ordinary
load balancers treat every request as equally expensive and every replica as
interchangeable. For LLM serving neither is true:

- **Cost depends on placement.** A replica that already holds a prompt's prefix in its
  KV cache skips that part of the prefill. With long system prompts and multi-turn
  histories, most of a prompt is often cached somewhere, but only on some replicas.
- **Latency is set by queueing, not by the request.** Time to first token is mostly the
  prefill work queued ahead on the chosen replica.
- **Overload collapses rather than degrades.** Engines queue first-come first-served, so
  under a burst every request waits behind work that will miss its deadline anyway.
- **The obvious scaling signal is wrong.** Accelerator utilization reads near 100% as
  soon as any sequence is running.

ServeMesh is the routing layer that accounts for all four.

## Request path

```
client ──► auth ──► token rate limit ──► admission ──► router queue ──► replica
              401          429                503            503 (shed)    ▲
                                                                   failover │ (timeout / 5xx)
```

1. **Auth and limits.** A bearer key maps to a tenant. The tenant's token bucket is
   charged the worst case (prompt plus `max_tokens`) and settled with real usage.
2. **Prediction.** For each replica the router predicts time to first token from its own
   model of that replica: un-started prefill already dispatched, the uncached part of
   this prompt, the decode batch sharing each step, whether the LoRA adapter is resident,
   and whether the batch has a free slot. The constants come from the replica's engine
   profile (measured once per hardware and model).
3. **Ranking (`slo` policy).** Replicas whose predicted TTFT fits the dispatch horizon
   are feasible; among them the one with the most cached prefix wins. If none is
   feasible, the fastest wins.
4. **Admission.** If even the best prediction (plus the router queue ahead, scaled by a
   running observed/predicted calibration factor) does not fit in 70% of the time left
   before the deadline, the request is refused at once with `Retry-After`.
5. **Router queue.** A replica only takes work while the request's predicted TTFT
   there is within the horizon (or the replica is idle). Waiting requests are ordered by
   priority, then earliest deadline. A waiter whose deadline passes is shed.
6. **Dispatch and failover.** The first token must arrive within
   `max(0.5 s, 4 × calibrated prediction)`. Connection errors and 5xx eject the replica
   immediately; timeouts eject it after two in a row. Ejection backs off exponentially. A
   retry skips admission. Nothing is retried after the first token is sent.

## Key decisions

**Rank by "meet the budget, then minimise work", not by predicted latency alone.**
Ranking purely by predicted TTFT looks optimal but behaves like join-the-shortest-queue:
it sends a request to an idle replica that lacks its prefix whenever that is a few
milliseconds faster. The miss costs the full prefill, evicts someone else's cache, and
the extra work compounds. A cache miss is a cost to every other request on that
replica. The benchmark's `servemesh_no_queue` row (pure prediction, no queue) shows the
gap.

**Hold work in the router, not in engine queues.** Engines serve first-come
first-served, so batch jobs queued in an engine delay interactive requests behind them,
and the router cannot take back work it already handed over. Holding requests until a
replica can start them within the horizon keeps priorities and deadlines enforceable
and lets admission control see the real backlog.

**Refuse early.** Under a burst, a request that is going to miss its deadline still costs
a full prefill. Refusing it at arrival gives the client time to retry elsewhere and
spends the capacity on requests that can still make it. The overload benchmark measures
how quickly the cluster recovers after a spike with and without this.

**Model the cache from the router's side, corrected by what replicas report.** Precise
cache state (vLLM's KV events) is best but needs an event pipeline. The approximate
index records what the router sent each replica and evicts LRU at an estimated size.
That size is wrong in practice: running sequences pin blocks, and eviction order differs.
Replicas report `cached_tokens` with every response, so the router resizes each index:
grow when the replica reused more than predicted, shrink when less.

**Calibrate admission, never ranking.** A per-replica correction factor drifts after a
lucky streak, makes one replica look cheaper than its peers, and draws a herd. The
router keeps one observed/predicted factor and uses it only for admission and timeouts.

**Root prefix hashes in the adapter.** KV state depends on the weights, so a system
prompt cached under one LoRA adapter cannot serve another. Hashing the adapter into
the chain root makes prefix affinity also adapter affinity, which cuts adapter swaps.

**Leased rate limits.** A per-router limiter admits N times the limit with N routers; a
1/N split starves a tenant whose traffic is regional. A central Redis bucket is exact but
costs a cross-region round trip per request. Leases are deducted from the shared bucket
before they are spent, so they cannot over-admit, and most requests never leave the
router. Scripts read the Redis clock, so router clock skew cannot corrupt refills.

## Failure modes

| Failure | Behaviour |
|---|---|
| Replica refuses connections or returns 5xx | Retry on the next replica; eject with backoff |
| Replica accepts and hangs | First-token timeout; retry; eject after two timeouts |
| Replica dies mid-stream | Client gets an SSE error event; no retry (output already sent) |
| Every replica ejected | Panic mode: ignore ejection rather than fail everything |
| Redis unreachable | Each router admits `fallback_share` of each limit locally; gauge `servemesh_ratelimit_degraded` |
| Overload | Refuse with `Retry-After` at arrival; shed queued requests past their deadline |
| Prediction drift | Calibration factor tracks observed/predicted TTFT; exported as a metric |

## What the simulator is and is not

The simulator models engine scheduling (continuous batching, chunked prefill, paged KV
with prefix caching and LRU eviction, recompute preemption, LoRA slots) with a linear
step-cost model. It does not model attention cost growing with context length, speculative
decoding, prefill/decode disaggregation or multi-GPU parallelism. Its constants are
plausible for an 8B model on one 48 GB accelerator, not measured on one. The benchmarks
compare routing policies on identical traffic; the absolute numbers are not claims about
any particular hardware. Measure your replicas and set their profiles before trusting
admission decisions in production.
