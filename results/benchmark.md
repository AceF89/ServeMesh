# ServeMesh benchmark

Simulated, deterministic. Took 523 s of wall time.

## Gate

- PASS `placement/steady`: servemesh 1.000 (need >= 0.98), best baseline 1.000
- PASS `placement/heavy`: servemesh 0.905 (need >= 0.85), best baseline 0.578
- PASS `index/adaptive`: adaptive 0.905 vs static 0.889 attainment
- PASS `overload/recovery`: recovers in 70.0 s (best baseline 160.0); attainment 0.926 vs best baseline 0.538
- PASS `lora/placement`: 286 adapter loads (fewest baseline 366); attainment 0.874 vs 0.725
- PASS `failover/errors`: 4 failed of 3671 (baseline 192), 0 stuck
- PASS `autoscale/cost`: slo 0.992 at 2.16 replica-h; gpu_util 5.39 replica-h; queue_depth 0.961 at 2.19 replica-h
- PASS `ratelimit/bound`: leased admits 0.983x the limit
- PASS `ratelimit/calls`: 0.284 vs 1.996 store calls/request

## Placement, steady load (20.0 req/s, 5495 requests, 4 replicas)

| | slo_attainment | goodput_rps | ttft_p50_s | ttft_p99_s | tpot_p50_ms | prefix_hit | refused | prefill_mtok | batch_done |
|---|---|---|---|---|---|---|---|---|---|
| round_robin | 0.233 | 4.17 | 27.312 | 86.525 | 60.3 | 0.479 | 0 | 9.46 | 1 |
| least_outstanding | 0.247 | 4.42 | 28.085 | 83.648 | 60.4 | 0.478 | 0 | 9.48 | 1 |
| p2c | 0.234 | 4.19 | 27.657 | 81.157 | 60.5 | 0.482 | 0 | 9.42 | 1 |
| consistent_hash | 0.392 | 6.99 | 9.274 | 101.596 | 54.1 | 0.568 | 0 | 7.88 | 0.919 |
| prefix_affinity | 1 | 17.86 | 0.07 | 0.937 | 18 | 0.793 | 0 | 3.76 | 1 |
| servemesh_no_queue | 1 | 17.86 | 0.073 | 0.642 | 19.6 | 0.785 | 0 | 3.91 | 1 |
| servemesh | 1 | 17.86 | 0.073 | 0.657 | 20 | 0.784 | 0 | 3.93 | 1 |

## Placement, heavy load (24.0 req/s, 6593 requests, 4 replicas)

| | slo_attainment | goodput_rps | ttft_p50_s | ttft_p99_s | tpot_p50_ms | prefix_hit | refused | prefill_mtok | batch_done |
|---|---|---|---|---|---|---|---|---|---|
| round_robin | 0.167 | 3.59 | 31.095 | 107.085 | 61.4 | 0.48 | 0 | 11.11 | 0.718 |
| least_outstanding | 0.174 | 3.74 | 31.084 | 107.245 | 61.3 | 0.485 | 0 | 11.07 | 0.745 |
| p2c | 0.159 | 3.42 | 32.539 | 107.929 | 61.7 | 0.481 | 0 | 11.1 | 0.725 |
| consistent_hash | 0.221 | 4.76 | 27.986 | 109.613 | 57.9 | 0.542 | 0 | 9.95 | 0.638 |
| prefix_affinity | 0.578 | 12.41 | 0.568 | 17.903 | 50 | 0.756 | 0 | 5.35 | 1 |
| servemesh_no_queue | 0.485 | 10.42 | 4.438 | 68.521 | 52.4 | 0.666 | 0 | 7.33 | 1 |
| servemesh | 0.905 | 19.43 | 0.242 | 1.698 | 44.4 | 0.739 | 0.079 | 5.18 | 1 |

## Prefix index (heavy load)

| | slo_attainment | goodput_rps | ttft_p50_s | ttft_p99_s | tpot_p50_ms | prefix_hit | refused | prefill_mtok | batch_done |
|---|---|---|---|---|---|---|---|---|---|
| none | 0.715 | 15.36 | 0.62 | 1.708 | 62.1 | 0.506 | 0.268 | 7.35 | 1 |
| approx_static | 0.889 | 19.1 | 0.198 | 2.012 | 38.2 | 0.751 | 0.08 | 4.98 | 1 |
| approx_adaptive | 0.905 | 19.43 | 0.242 | 1.698 | 44.4 | 0.739 | 0.079 | 5.18 | 1 |
| precise_events | 0.93 | 19.98 | 0.179 | 1.58 | 38.7 | 0.758 | 0.057 | 4.96 | 1 |

## Overload spike (16 -> 40 -> 16 req/s)

| | slo_attainment | goodput_rps | ttft_p50_s | ttft_p99_s | tpot_p50_ms | prefix_hit | refused | prefill_mtok | batch_done | spike_attainment | after_spike_attainment | recovery_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| least_outstanding | 0.202 | 3.58 | 45.899 | 109.243 | 60.5 | 0.487 | 0 | 13.18 | 0.652 | 0.067 | 0 | - |
| prefix_affinity | 0.538 | 9.52 | 0.512 | 21.724 | 48 | 0.758 | 0 | 6.21 | 1 | 0.688 | 0.009 | 160 |
| servemesh | 0.926 | 16.38 | 0.123 | 1.577 | 25 | 0.751 | 0.06 | 5.95 | 1 | 0.85 | 0.884 | 70 |

## LoRA adapters (24 adapters, 8 slots per replica)

| | slo_attainment | goodput_rps | ttft_p50_s | ttft_p99_s | tpot_p50_ms | prefix_hit | refused | prefill_mtok | batch_done | adapter_loads | adapter_load_stall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| least_outstanding | 0.171 | 2.12 | 23.509 | 98.036 | 64.9 | 0.251 | 0 | 9.71 | 1 | 383 | 95.8 |
| consistent_hash | 0.417 | 5.16 | 2.508 | 81.224 | 53.6 | 0.42 | 0 | 7.52 | 1 | 366 | 91.5 |
| prefix_affinity | 0.725 | 8.98 | 0.673 | 34.527 | 41.4 | 0.513 | 0 | 6.31 | 1 | 480 | 120 |
| servemesh | 0.874 | 10.82 | 0.407 | 3.081 | 36.6 | 0.489 | 0.085 | 5.99 | 1 | 286 | 71.5 |

## Failover (r1 refuses connections 60-180 s; r2 hangs 120-240 s)

| | slo_attainment | goodput_rps | ttft_p50_s | ttft_p99_s | tpot_p50_ms | prefix_hit | refused | prefill_mtok | batch_done | succeeded | failed_requests | stuck_requests | retried |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| least_outstanding | 0.377 | 4.42 | 8.865 | 30.037 | 55.9 | 0.542 | 0 | 5.31 | 0.973 | 0.948 | 192 | 0 | 0 |
| servemesh | 0.908 | 10.67 | 0.091 | 1.96 | 16.1 | 0.75 | 0.068 | 2.84 | 0.993 | 0.934 | 4 | 0 | 20 |

## Autoscaling (30 min, ramp and spike, 90 s cold start)

| | replica_hours | peak_replicas | slo_attainment | spike_attainment | refused | ttft_p99_s |
|---|---|---|---|---|---|---|
| gpu_util | 5.39 | 12 | 1 | 1 | 0 | 0.347 |
| queue_depth | 2.19 | 7 | 0.961 | 0.993 | 0.032 | 1.381 |
| slo | 2.16 | 6 | 0.992 | 1 | 0.006 | 0.753 |

## Global rate limit, under limit

| | admitted_vs_limit | served_share | store_calls_per_request | limit_check_mean_ms | limit_check_p50_ms |
|---|---|---|---|---|---|
| local_full_limit | 0.64 | us-east 1, eu-west 1, ap-south 1 | 0 | us-east 0, eu-west 0, ap-south 0 | 0 |
| local_split_limit | 0.479 | us-east 0.65, eu-west 0.955, ap-south 0.984 | 0 | us-east 0, eu-west 0, ap-south 0 | 0 |
| central_no_settle | 0.54 | us-east 0.854, eu-west 0.822, ap-south 0.819 | 1 | us-east 0.5, eu-west 80, ap-south 150 | 0.5 |
| central | 0.637 | us-east 0.996, eu-west 0.994, ap-south 1 | 1.996 | us-east 0.5, eu-west 80, ap-south 150 | 0.5 |
| leased | 0.638 | us-east 0.996, eu-west 1, ap-south 1 | 0.284 | us-east 0.1, eu-west 33.1, ap-south 100.5 | 0 |

## Global rate limit, over limit

| | admitted_vs_limit | served_share | store_calls_per_request | limit_check_mean_ms | limit_check_p50_ms |
|---|---|---|---|---|---|
| local_full_limit | 1.401 | us-east 0.923, eu-west 1, ap-south 1 | 0 | us-east 0, eu-west 0, ap-south 0 | 0 |
| local_split_limit | 0.704 | us-east 0.331, eu-west 0.721, ap-south 0.888 | 0 | us-east 0, eu-west 0, ap-south 0 | 0 |
| central_no_settle | 0.545 | us-east 0.389, eu-west 0.324, ap-south 0.331 | 1 | us-east 0.5, eu-west 80, ap-south 150 | 0.5 |
| central | 0.994 | us-east 0.689, eu-west 0.652, ap-south 0.616 | 1.683 | us-east 0.5, eu-west 80, ap-south 150 | 0.5 |
| leased | 0.983 | us-east 0.679, eu-west 0.674, ap-south 0.568 | 0.696 | us-east 0.3, eu-west 55.2, ap-south 129 | 0.5 |
