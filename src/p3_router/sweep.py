"""Pareto sweep CLI across routing policies, P:D topologies, and lifecycle drills."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from p3_router.router import RoutingPolicy
from p3_router.simulator import PoolTopology, SimulatorConfig, simulate_trace
from p3_router.trace_gen import GrpoTraceConfig, generate_grpo_trace, write_mooncake_jsonl


def run_all_sweeps(out_dir: Path, seed: int = 42) -> dict:
    """Run policy x P:D topology sweep, lambda Pareto grid, and lifecycle drills."""
    out_dir.mkdir(parents=True, exist_ok=True)

    trace_cfg = GrpoTraceConfig(
        num_steps=3,
        groups_per_step=6,
        group_size=16,
        prefix_tokens_min=8192,
        prefix_tokens_max=16384,
        shared_system_tokens=4096,
        bimodal_prob=0.35,
        seed=seed,
    )
    requests, events = generate_grpo_trace(trace_cfg)
    write_mooncake_jsonl(
        requests,
        events,
        out_dir / "grpo_trace.jsonl",
        out_dir / "grpo_trace.events.jsonl",
    )

    topologies = [
        ("agg-4", PoolTopology(0, 0)),
        ("1P3D", PoolTopology(1, 3)),
        ("2P2D", PoolTopology(2, 2)),
        ("3P1D", PoolTopology(3, 1)),
    ]
    policies = [
        RoutingPolicy.ROUND_ROBIN,
        RoutingPolicy.CACHE_STICKY,
        RoutingPolicy.QUEUE_ONLY,
        RoutingPolicy.STRAGGLER_AWARE,
    ]

    rows: list[dict] = []
    agg_sticky_p99 = None
    agg_aware_p99 = None

    for topo_name, topo in topologies:
        for pol in policies:
            res = simulate_trace(
                requests,
                events,
                SimulatorConfig(
                    num_workers=4,
                    topology=topo,
                    policy=pol,
                    block_size=trace_cfg.block_size,
                ),
            )
            if topo_name == "agg-4" and pol == RoutingPolicy.CACHE_STICKY:
                agg_sticky_p99 = res.p99_group_latency_ms
            if topo_name == "agg-4" and pol == RoutingPolicy.STRAGGLER_AWARE:
                agg_aware_p99 = res.p99_group_latency_ms
            rows.append(
                {
                    "policy": res.policy,
                    "topology": topo_name,
                    "lambda_group": 0.85 if pol == RoutingPolicy.STRAGGLER_AWARE else 0.0,
                    "prefix_hit_rate": round(res.prefix_hit_rate, 4),
                    "mean_ttft_ms": round(res.mean_ttft_ms, 2),
                    "p99_ttft_ms": round(res.p99_ttft_ms, 2),
                    "mean_tpot_ms": round(res.mean_tpot_ms, 2),
                    "p50_group_latency_ms": round(res.p50_group_latency_ms, 2),
                    "p99_group_latency_ms": round(res.p99_group_latency_ms, 2),
                    "post_flush_ttft_spike_ms": round(res.post_flush_ttft_spike_ms, 2),
                    "tag": "Analytical/Simulated",
                }
            )

    # Lambda_group Pareto sweep on agg-4
    for lam_g in (0.2, 0.5, 1.2, 2.0):
        res = simulate_trace(
            requests,
            events,
            SimulatorConfig(
                num_workers=4,
                policy=RoutingPolicy.STRAGGLER_AWARE,
                lambda_group=lam_g,
                block_size=trace_cfg.block_size,
            ),
        )
        rows.append(
            {
                "policy": f"straggler_aware(lg={lam_g})",
                "topology": "agg-4",
                "lambda_group": lam_g,
                "prefix_hit_rate": round(res.prefix_hit_rate, 4),
                "mean_ttft_ms": round(res.mean_ttft_ms, 2),
                "p99_ttft_ms": round(res.p99_ttft_ms, 2),
                "mean_tpot_ms": round(res.mean_tpot_ms, 2),
                "p50_group_latency_ms": round(res.p50_group_latency_ms, 2),
                "p99_group_latency_ms": round(res.p99_group_latency_ms, 2),
                "post_flush_ttft_spike_ms": round(res.post_flush_ttft_spike_ms, 2),
                "tag": "Analytical/Simulated",
            }
        )

    csv_path = out_dir / "pareto_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Lifecycle & SIGKILL failover drill
    kill_cfg = GrpoTraceConfig(
        num_steps=2,
        groups_per_step=4,
        group_size=16,
        shared_system_tokens=4096,
        kill_at_step=1,
        kill_worker_id=0,
        seed=seed + 1,
    )
    k_reqs, k_evts = generate_grpo_trace(kill_cfg)
    kill_res = simulate_trace(
        k_reqs,
        k_evts,
        SimulatorConfig(
            num_workers=4,
            policy=RoutingPolicy.STRAGGLER_AWARE,
            block_size=kill_cfg.block_size,
        ),
    )

    p99_reduction_pct = (
        ((agg_sticky_p99 - agg_aware_p99) / agg_sticky_p99) * 100.0
        if agg_sticky_p99 and agg_aware_p99
        else 0.0
    )

    drills = {
        "tag": "Analytical/Simulated",
        "step_flush_count": kill_res.flush_count,
        "step_flush_spike_ms": round(kill_res.post_flush_ttft_spike_ms, 2),
        "sigkill_failover_events": kill_res.failover_events,
        "sigkill_failover_recovery_s": round(kill_res.failover_recovery_s, 3),
        "agg4_cache_sticky_p99_ms": round(agg_sticky_p99 or 0.0, 2),
        "agg4_straggler_aware_p99_ms": round(agg_aware_p99 or 0.0, 2),
        "p99_reduction_pct": round(p99_reduction_pct, 2),
    }
    (out_dir / "lifecycle_drills.json").write_text(
        json.dumps(drills, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        "# P3 Simulation & Pareto Sweep Summary",
        "",
        "> **Evidence Tag:** All numbers below are **Analytical/Simulated** (local Windows discrete-event FPM/Mocker). Live GPU numbers are collected via `scripts/aikosh_20g_live_cal.sh`.",
        "",
        f"- **agg-4 `p99` group latency reduction (`straggler_aware` vs `cache_sticky`):** `{drills['p99_reduction_pct']}%` (`{drills['agg4_straggler_aware_p99_ms']} ms` vs `{drills['agg4_cache_sticky_p99_ms']} ms`)",
        f"- **Post-flush TTFT spike:** `{drills['step_flush_spike_ms']} ms`",
        f"- **SIGKILL failover recovery:** `{drills['sigkill_failover_recovery_s']} s`",
        "",
        "## Policy x Topology Sweep",
        "",
        "| Policy | Topology | Prefix Hit Rate | Mean TTFT (ms) | p99 Group Latency (ms) | Tag |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows[:16]:
        md_lines.append(
            f"| {row['policy']} | {row['topology']} | {row['prefix_hit_rate']} | "
            f"{row['mean_ttft_ms']} | {row['p99_group_latency_ms']} | {row['tag']} |"
        )
    (out_dir / "SUMMARY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return drills


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P3 Mooncake GRPO sweeps.")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    drills = run_all_sweeps(out_dir=args.out_dir, seed=args.seed)
    print(json.dumps(drills, indent=2))


if __name__ == "__main__":
    main()
