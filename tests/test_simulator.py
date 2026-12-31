"""Tests for routing policies, /select_and_reserve, P:D pools, and lifecycle drills."""

import pytest

from p3_router.router import RouterConfig, RoutingPolicy, StragglerAwareRouter
from p3_router.simulator import PoolTopology, SimulatorConfig, simulate_trace
from p3_router.trace_gen import GrpoTraceConfig, generate_grpo_trace


def test_straggler_aware_scoring_transitions_with_tail_pressure():
    router = StragglerAwareRouter(
        RouterConfig(
            policy=RoutingPolicy.STRAGGLER_AWARE,
            lambda_cache=1.0,
            lambda_queue=0.4,
            lambda_group=2.5,
        )
    )
    # Worker 0 has high overlap (16 blocks) AND high queue load (0.9)
    # Worker 1 has 0 overlap AND low queue load (0.1)
    overlap = {0: 16, 1: 0}
    queue_norm = {0: 0.9, 1: 0.1}

    # At group start (tail_pressure=0.0): cache affinity wins -> worker 0
    w_start = router.select_worker(
        overlap_blocks=overlap,
        total_blocks=16,
        queue_load_norm=queue_norm,
        group_tail_pressure=0.0,
    )
    assert w_start == 0

    # Near group tail (tail_pressure=0.9): queue balance dominates -> worker 1
    w_tail = router.select_worker(
        overlap_blocks=overlap,
        total_blocks=16,
        queue_load_norm=queue_norm,
        group_tail_pressure=0.9,
    )
    assert w_tail == 1


def test_straggler_aware_beats_cache_sticky_on_p99_group_latency():
    trace_cfg = GrpoTraceConfig(
        num_steps=2,
        groups_per_step=6,
        group_size=16,
        prefix_tokens_min=8192,
        prefix_tokens_max=16384,
        bimodal_prob=0.35,
        seed=99,
    )
    requests, events = generate_grpo_trace(trace_cfg)

    sticky_res = simulate_trace(
        requests,
        events,
        SimulatorConfig(
            num_workers=4,
            policy=RoutingPolicy.CACHE_STICKY,
            block_size=trace_cfg.block_size,
        ),
    )
    aware_res = simulate_trace(
        requests,
        events,
        SimulatorConfig(
            num_workers=4,
            policy=RoutingPolicy.STRAGGLER_AWARE,
            block_size=trace_cfg.block_size,
        ),
    )

    assert aware_res.completed_requests == len(requests)
    assert sticky_res.completed_requests == len(requests)
    assert aware_res.p99_group_latency_ms < sticky_res.p99_group_latency_ms
    assert aware_res.prefix_hit_rate > 0.25


def test_disaggregated_pd_pool_and_lifecycle_drills():
    trace_cfg = GrpoTraceConfig(
        num_steps=2,
        groups_per_step=3,
        group_size=8,
        kill_at_step=1,
        kill_worker_id=0,
        seed=11,
    )
    requests, events = generate_grpo_trace(trace_cfg)

    res = simulate_trace(
        requests,
        events,
        SimulatorConfig(
            num_workers=4,
            topology=PoolTopology(prefill_workers=1, decode_workers=3),
            policy=RoutingPolicy.STRAGGLER_AWARE,
            block_size=trace_cfg.block_size,
        ),
    )
    assert res.completed_requests == len(requests)
    assert res.flush_count == 1
    assert res.post_flush_ttft_spike_ms > 0.0
    assert res.failover_events == 1
    assert res.failover_detect_ms == 250.0
    assert res.failover_redispatch_s >= 0.25
    assert res.failover_recovery_s > 0.0
    assert res.completed_requests == len(requests)


def test_slow_worker_breaks_cache_sticky_and_straggler_aware_avoids_tail():
    trace_cfg = GrpoTraceConfig(
        num_steps=3,
        groups_per_step=6,
        group_size=16,
        prefix_tokens_min=8192,
        prefix_tokens_max=16384,
        shared_system_tokens=4096,
        bimodal_prob=0.35,
        seed=99,
    )
    requests, events = generate_grpo_trace(trace_cfg)
    speeds = (0.5, 1.0, 1.0, 1.0)
    sticky = simulate_trace(
        requests,
        events,
        SimulatorConfig(
            num_workers=4,
            policy=RoutingPolicy.CACHE_STICKY,
            block_size=trace_cfg.block_size,
            worker_speeds=speeds,
        ),
    )
    aware = simulate_trace(
        requests,
        events,
        SimulatorConfig(
            num_workers=4,
            policy=RoutingPolicy.STRAGGLER_AWARE,
            block_size=trace_cfg.block_size,
            worker_speeds=speeds,
        ),
    )
    assert aware.completed_requests == len(requests)
    assert sticky.completed_requests == len(requests)
    assert aware.p99_group_latency_ms < sticky.p99_group_latency_ms
    # Cache-sticky gets more prefix hits but pays for them in tail latency.
    assert sticky.prefix_hit_rate > aware.prefix_hit_rate


def test_simulator_config_rejects_bad_worker_speeds_and_concurrency():
    requests, events = generate_grpo_trace(
        GrpoTraceConfig(num_steps=1, groups_per_step=1, group_size=2, seed=5)
    )
    with pytest.raises(ValueError, match="max_prefill_concurrency"):
        simulate_trace(
            requests, events, SimulatorConfig(max_prefill_concurrency=0)
        )
    with pytest.raises(ValueError, match="worker_speeds"):
        simulate_trace(
            requests, events, SimulatorConfig(num_workers=4, worker_speeds=(1.0, 0.5))
        )
    with pytest.raises(ValueError, match="positive"):
        simulate_trace(
            requests,
            events,
            SimulatorConfig(num_workers=4, worker_speeds=(1.0, 0.0, 1.0, 1.0)),
        )


def test_prefill_concurrency_slots_change_queueing_behavior():
    trace_cfg = GrpoTraceConfig(
        num_steps=2,
        groups_per_step=2,
        group_size=8,
        seed=17,
    )
    requests, events = generate_grpo_trace(trace_cfg)
    serial = simulate_trace(
        requests,
        events,
        SimulatorConfig(
            num_workers=1,
            policy=RoutingPolicy.CACHE_STICKY,
            block_size=trace_cfg.block_size,
            max_prefill_concurrency=1,
        ),
    )
    parallel = simulate_trace(
        requests,
        events,
        SimulatorConfig(
            num_workers=1,
            policy=RoutingPolicy.CACHE_STICKY,
            block_size=trace_cfg.block_size,
            max_prefill_concurrency=2,
        ),
    )
    assert serial.completed_requests == len(requests)
    assert parallel.completed_requests == len(requests)
    assert serial.mean_ttft_ms != parallel.mean_ttft_ms
