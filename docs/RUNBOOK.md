# ServeMesh runbook

## Before production

1. **Measure each replica type.** Run `servemesh loadtest --url <replica>` at rising
   rates against a single replica, then set its `profile` in the router config:
   `prefill_s_per_token` (prefill time divided by uncached prompt tokens),
   `decode_s_per_seq`, `step_base_s`, `max_num_seqs`, `max_batched_tokens` and
   `kv_blocks` (from the engine's startup log). Admission decisions are only as good as
   these numbers.
2. **Check calibration.** After an hour of traffic `servemesh_ttft_calibration` should
   sit between about 0.8 and 1.5. Far outside that, the profile is wrong.
3. **Set SLOs per priority** in `router.slos`. Batch work should send `X-Priority: batch`.

## Dashboards and alerts

| Signal | Alert when | Likely cause |
|---|---|---|
| SLO attainment (interactive) | < 95% for 10 min | Under-provisioned, or a replica is slow |
| `servemesh_requests_total{outcome="rejected"}` rate | > 2% of traffic for 10 min | Sustained overload: add replicas |
| `servemesh_queue_depth` | > 0 for 5 min | Demand above capacity |
| `servemesh_replica_healthy` | 0 for 2 min | Replica down or hanging |
| `servemesh_ttft_calibration` | > 2 or < 0.5 | Profile out of date, or a degraded replica |
| `servemesh_ratelimit_degraded` | 1 | Redis unreachable: limits are local shares |
| Prefix hit ratio | drops by 20 points | Traffic mix changed, or index too small |

## Common operations

- **Drain a replica** for maintenance: remove it from the config and restart routers
  one at a time, or (embedded use) call `Router.drain(id)`, which stops new work and
  waits for open streams.
- **Inspect routing state**: `GET /admin/state` with the admin key shows per-replica
  in-flight work, un-started prefill, ejection, believed cache size and resident adapters.
- **Fault drill** on simulated replicas: start them with `--allow-faults`, then
  `POST /admin/fault {"fault": "down"|"hang"|null}`.

## Incidents

**Attainment falls but replicas look healthy.** Check `servemesh_ttft_calibration` and
the pending-prefill panel. One replica with high pending prefill and low throughput is
slow (thermal throttling, a noisy neighbour, a bad node): eject it by removing it from
the config.

**Many 503s with `Retry-After`.** Admission is refusing work it predicts will miss its
deadline. If the queue is empty and replicas are idle, the profile overestimates
cost: re-measure. Otherwise capacity is short: scale out.

**Redis outage.** Limits fall back to `fallback_share` of each tenant limit per router.
With N routers the cluster admits up to `N × fallback_share` of each limit until Redis
returns; size `fallback_share` with that in mind.
