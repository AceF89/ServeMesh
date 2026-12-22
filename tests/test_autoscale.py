from __future__ import annotations

from servemesh.autoscale import (
    Autoscaler,
    GpuUtilization,
    QueueDepth,
    Signals,
    SLOAware,
    WorkMeter,
    make_scale_policy,
)
from servemesh.engine import EngineProfile
from servemesh.router import RouterStats


def sig(**kw) -> Signals:
    base = dict(t=0.0, ready=4, starting=0, busy_fraction=0.5, queued=0, inflight=40,
                work_rate=2.0, ttft_p90=0.3, slo_ttft_s=1.5)
    base.update(kw)
    return Signals(**base)


def test_gpu_utilization_follows_the_hpa_formula():
    p = GpuUtilization(target=0.6)
    assert p.recommend(sig(busy_fraction=0.62)) == 4      # within tolerance
    assert p.recommend(sig(busy_fraction=0.99)) == 7      # ceil(4 * 0.99 / 0.6)
    assert p.recommend(sig(busy_fraction=0.2)) == 2


def test_queue_depth_counts_requests_in_the_system():
    assert QueueDepth(target_per_replica=48).recommend(sig(queued=20, inflight=180)) == 5


def test_slo_policy_scales_on_work_and_adds_capacity_when_late():
    p = SLOAware(target_utilization=0.85)
    assert p.recommend(sig(work_rate=3.0)) == 4
    assert p.recommend(sig(work_rate=3.0, ttft_p90=1.4)) == 5
    assert p.recommend(sig(work_rate=3.0, queued=3, starting=1)) == 6


def test_autoscaler_scales_up_at_once_and_down_after_the_window():
    scaler = Autoscaler(SLOAware(), 2, 10)
    assert scaler.desired(sig(t=0, work_rate=6.0)) == 8
    assert scaler.desired(sig(t=15, ready=8, work_rate=1.0)) == 8     # still in the window
    assert scaler.desired(sig(t=200, ready=8, work_rate=1.0)) == 2    # window has passed
    assert scaler.desired(sig(t=215, ready=2, work_rate=100.0)) == 10  # clamped to max


def test_work_meter_turns_token_counters_into_engine_seconds():
    p = EngineProfile()
    meter = WorkMeter(p, tau_s=1e-9)
    stats = RouterStats()
    meter.update(stats, 10)
    stats.arrived, stats.arrived_prompt_tokens = 100, 300_000
    stats.started_prompt_tokens, stats.cached_tokens = 300_000, 150_000
    stats.completed, stats.output_tokens = 100, 20_000
    rate = meter.update(stats, 10)
    per_token = p.decode_s_per_seq + p.step_base_s / (p.max_num_seqs // 2)
    expected = (150_000 * p.prefill_s_per_token + 100 * 200 * per_token) / 10
    assert abs(rate - expected) < 1e-9


def test_policy_factory():
    for name in ("gpu_util", "queue_depth", "slo"):
        assert make_scale_policy(name).name == name
