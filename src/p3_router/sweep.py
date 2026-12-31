"""Pareto sweep CLI across routing policies, P:D topologies, worker health, and lifecycle drills."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from p3_router.router import RoutingPolicy
from p3_router.simulator import PoolTopology, SimulationResult, SimulatorConfig, simulate_trace
from p3_router.trace_gen import GrpoTraceConfig, generate_grpo_trace, write_mooncake_jsonl

POLICIES = [
    RoutingPolicy.ROUND_ROBIN,
    RoutingPolicy.CACHE_STICKY,
    RoutingPolicy.QUEUE_ONLY,
    RoutingPolicy.STRAGGLER_AWARE,
]

TOPOLOGIES = [
    ("agg-4", PoolTopology(0, 0)),
    ("1P3D", PoolTopology(1, 3)),
    ("2P2D", PoolTopology(2, 2)),
    ("3P1D", PoolTopology(3, 1)),
]

# Worker throughput multipliers: homogeneous vs one thermally degraded worker.
PROFILES = [
    ("homogeneous", ()),
    ("straggler-0.5x", (0.5, 1.0, 1.0, 1.0)),
]


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def _mean(values: list[float]) -> float:
    return float(statistics.mean(values)) if values else 0.0


def run_all_sweeps(out_dir: Path, seed: int = 42, seed_count: int = 3) -> dict:
    """Run policy x topology x worker-health sweep, lambda grid, and lifecycle drills."""
    if seed_count < 1:
        raise ValueError("seed_count must be >= 1")
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [seed + i for i in range(seed_count)]

    base_trace_cfg = GrpoTraceConfig(
        num_steps=3,
        groups_per_step=6,
        group_size=16,
        prefix_tokens_min=8192,
        prefix_tokens_max=16384,
        shared_system_tokens=4096,
        bimodal_prob=0.35,
        seed=seed,
    )
    traces = {}
    for s in seeds:
        cfg = GrpoTraceConfig(**{**base_trace_cfg.__dict__, "seed": s})
        traces[s] = generate_grpo_trace(cfg)
    # Write the canonical trace for the requested seed.
    write_mooncake_jsonl(
        traces[seed][0],
        traces[seed][1],
        out_dir / "grpo_trace.jsonl",
        out_dir / "grpo_trace.events.jsonl",
    )

    rows: list[dict] = []
    for s in seeds:
        requests, events = traces[s]
        for profile_name, speeds in PROFILES:
            for topo_name, topo in TOPOLOGIES:
                for pol in POLICIES:
                    res = simulate_trace(
                        requests,
                        events,
                        SimulatorConfig(
                            num_workers=4,
                            topology=topo,
                            policy=pol,
                            block_size=base_trace_cfg.block_size,
                            worker_speeds=speeds,
                        ),
                    )
                    rows.append(
                        {
                            "profile": profile_name,
                            "policy": res.policy,
                            "topology": topo_name,
                            "seed": s,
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

    # lambda_group Pareto sweep on agg-4 (homogeneous workers).
    lambda_values = (0.2, 0.5, 1.2, 2.0)
    lambda_rows: list[dict] = []
    for s in seeds:
        requests, events = traces[s]
        for lam_g in lambda_values:
            res = simulate_trace(
                requests,
                events,
                SimulatorConfig(
                    num_workers=4,
                    policy=RoutingPolicy.STRAGGLER_AWARE,
                    lambda_group=lam_g,
                    block_size=base_trace_cfg.block_size,
                ),
            )
            row = {
                "profile": "homogeneous",
                "policy": f"straggler_aware(lg={lam_g})",
                "topology": "agg-4",
                "seed": s,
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
            rows.append(row)
            lambda_rows.append(row)

    csv_path = out_dir / "pareto_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Aggregate repeated seeds per (profile, topology, policy).
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        if row["policy"].startswith("straggler_aware(lg="):
            continue
        grouped[(row["profile"], row["topology"], row["policy"])].append(row)
    lambda_grouped: dict[str, list[dict]] = defaultdict(list)
    for row in lambda_rows:
        lambda_grouped[row["policy"]].append(row)

    def agg(group: list[dict]) -> dict:
        return {
            "prefix_hit_rate": _mean([float(r["prefix_hit_rate"]) for r in group]),
            "mean_ttft_ms": _mean([float(r["mean_ttft_ms"]) for r in group]),
            "p99_ttft_ms": _mean([float(r["p99_ttft_ms"]) for r in group]),
            "mean_tpot_ms": _mean([float(r["mean_tpot_ms"]) for r in group]),
            "p50_group_latency_ms": _median([float(r["p50_group_latency_ms"]) for r in group]),
            "p99_group_latency_ms": _median([float(r["p99_group_latency_ms"]) for r in group]),
        }

    summary_rows: list[dict] = []
    for profile_name, _ in PROFILES:
        for topo_name, _ in TOPOLOGIES:
            for pol in POLICIES:
                key = (profile_name, topo_name, pol.value)
                group = grouped.get(key)
                if not group:
                    continue
                a = agg(group)
                summary_rows.append(
                    {
                        "profile": profile_name,
                        "topology": topo_name,
                        "policy": pol.value,
                        "seeds": len(group),
                        "prefix_hit_rate": round(a["prefix_hit_rate"], 4),
                        "mean_ttft_ms": round(a["mean_ttft_ms"], 2),
                        "p99_ttft_ms": round(a["p99_ttft_ms"], 2),
                        "mean_tpot_ms": round(a["mean_tpot_ms"], 2),
                        "p50_group_latency_ms": round(a["p50_group_latency_ms"], 2),
                        "p99_group_latency_ms": round(a["p99_group_latency_ms"], 2),
                        "tag": "Analytical/Simulated",
                    }
                )
    summary_path = out_dir / "policy_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    def get_summary(profile: str, topology: str, policy: str) -> dict | None:
        for r in summary_rows:
            if r["profile"] == profile and r["topology"] == topology and r["policy"] == policy:
                return r
        return None

    def get_pair(profile: str, topology: str, pol_a: str, pol_b: str) -> dict:
        a = get_summary(profile, topology, pol_a)
        b = get_summary(profile, topology, pol_b)
        if not a or not b or b["p99_group_latency_ms"] <= 0:
            return {}
        return {
            "baseline_p99_ms": b["p99_group_latency_ms"],
            "candidate_p99_ms": a["p99_group_latency_ms"],
            "reduction_pct": round(
                (b["p99_group_latency_ms"] - a["p99_group_latency_ms"])
                / b["p99_group_latency_ms"]
                * 100.0,
                2,
            ),
        }

    # Lifecycle & SIGKILL failover drill, repeated over seeds.
    flush_counts: list[int] = []
    spikes: list[float] = []
    failover_events: list[int] = []
    redispatch_s: list[float] = []
    recovery_s: list[float] = []
    completed: list[int] = []
    expected: list[int] = []
    for s in seeds:
        kill_cfg = GrpoTraceConfig(
            num_steps=2,
            groups_per_step=4,
            group_size=16,
            shared_system_tokens=4096,
            kill_at_step=1,
            kill_worker_id=0,
            seed=s + 1,
        )
        k_reqs, k_evts = generate_grpo_trace(kill_cfg)
        kill_res: SimulationResult = simulate_trace(
            k_reqs,
            k_evts,
            SimulatorConfig(
                num_workers=4,
                policy=RoutingPolicy.STRAGGLER_AWARE,
                block_size=kill_cfg.block_size,
            ),
        )
        flush_counts.append(kill_res.flush_count)
        spikes.append(kill_res.post_flush_ttft_spike_ms)
        failover_events.append(kill_res.failover_events)
        redispatch_s.append(kill_res.failover_redispatch_s)
        recovery_s.append(kill_res.failover_recovery_s)
        completed.append(kill_res.completed_requests)
        expected.append(len(k_reqs))

    homog_sticky = get_summary("homogeneous", "agg-4", "cache_sticky") or {}
    homog_aware = get_summary("homogeneous", "agg-4", "straggler_aware") or {}
    slow_sticky = get_summary("straggler-0.5x", "agg-4", "cache_sticky") or {}
    slow_aware = get_summary("straggler-0.5x", "agg-4", "straggler_aware") or {}
    homog_queue = get_summary("homogeneous", "agg-4", "queue_only") or {}
    slow_queue = get_summary("straggler-0.5x", "agg-4", "queue_only") or {}

    def pct(base: dict, cand: dict) -> float:
        b = base.get("p99_group_latency_ms") or 0.0
        c = cand.get("p99_group_latency_ms") or 0.0
        return round((b - c) / b * 100.0, 2) if b > 0 else 0.0

    drills = {
        "tag": "Analytical/Simulated",
        "seed_count": seed_count,
        "seeds": seeds,
        "step_flush_count": int(round(_mean(flush_counts))),
        "step_flush_spike_ms": round(_median(spikes), 2),
        "sigkill_failover_events": int(round(_mean(failover_events))),
        "sigkill_failover_redispatch_s": round(_median(redispatch_s), 3),
        "sigkill_failover_recovery_s": round(_median(recovery_s), 3),
        "failover_completed_requests": completed,
        "failover_expected_requests": expected,
        "agg4_cache_sticky_p99_ms": round(homog_sticky.get("p99_group_latency_ms", 0.0), 2),
        "agg4_straggler_aware_p99_ms": round(homog_aware.get("p99_group_latency_ms", 0.0), 2),
        "agg4_queue_only_p99_ms": round(homog_queue.get("p99_group_latency_ms", 0.0), 2),
        "p99_reduction_pct": pct(homog_sticky, homog_aware),
        "agg4_slow_cache_sticky_p99_ms": round(slow_sticky.get("p99_group_latency_ms", 0.0), 2),
        "agg4_slow_straggler_aware_p99_ms": round(slow_aware.get("p99_group_latency_ms", 0.0), 2),
        "agg4_slow_queue_only_p99_ms": round(slow_queue.get("p99_group_latency_ms", 0.0), 2),
        "slow_p99_reduction_pct": pct(slow_sticky, slow_aware),
        "homog_vs_sticky": get_pair("homogeneous", "agg-4", "straggler_aware", "cache_sticky"),
        "slow_vs_sticky": get_pair("straggler-0.5x", "agg-4", "straggler_aware", "cache_sticky"),
        "lambda_group_sweep": [
            {
                "lambda_group": float(label.split("=")[1].rstrip(")")),
                **{k: round(v, 4) if isinstance(v, float) else v for k, v in agg(vals).items()},
            }
            for label, vals in sorted(lambda_grouped.items(), key=lambda kv: float(kv[0].split("=")[1].rstrip(")")))
        ],
    }
    (out_dir / "lifecycle_drills.json").write_text(
        json.dumps(drills, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        "# P3 Simulation & Pareto Sweep Summary",
        "",
        f"> **Evidence Tag:** All numbers below are **Analytical/Simulated** "
        f"(local discrete-event FPM/prefix-cache simulator, {seed_count} seeds; mean across seeds for prefix-hit/TTFT, median for p99 group latency). "
        "Live GPU FPM calibration is pending; scripts/aikosh_20g_live_cal.sh holds an unrun 2-worker vLLM lifecycle/SIGKILL script.",
        "",
        "## Headline results",
        "",
        f"- **agg-4 p99 group latency, homogeneous workers:** straggler_aware {drills['agg4_straggler_aware_p99_ms']} ms "
        f"vs cache_sticky {drills['agg4_cache_sticky_p99_ms']} ms (**{drills['p99_reduction_pct']}%** lower); "
        f"queue_only {drills['agg4_queue_only_p99_ms']} ms.",
        f"- **agg-4 p99 group latency, one 0.5x straggler worker:** straggler_aware {drills['agg4_slow_straggler_aware_p99_ms']} ms "
        f"vs cache_sticky {drills['agg4_slow_cache_sticky_p99_ms']} ms (**{drills['slow_p99_reduction_pct']}%** lower); "
        f"queue_only {drills['agg4_slow_queue_only_p99_ms']} ms.",
        f"- **Post-flush TTFT spike:** {drills['step_flush_spike_ms']} ms (median).",
        f"- **SIGKILL failover:** re-dispatch starts in {drills['sigkill_failover_redispatch_s']} s; "
        f"affected requests finish in {drills['sigkill_failover_recovery_s']} s (median, includes 250 ms detect delay).",
        "",
        "## Policy x Topology Sweep - homogeneous workers",
        "",
        "| Policy | Topology | Prefix Hit Rate | Mean TTFT (ms) | p99 TTFT (ms) | p99 Group Latency (ms) | Tag |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in summary_rows:
        if row["profile"] != "homogeneous":
            continue
        md_lines.append(
            f"| {row['policy']} | {row['topology']} | {row['prefix_hit_rate']} | "
            f"{row['mean_ttft_ms']} | {row['p99_ttft_ms']} | {row['p99_group_latency_ms']} | {row['tag']} |"
        )
    md_lines += [
        "",
        "## Policy x Topology Sweep - one 0.5x worker",
        "",
        "| Policy | Topology | Prefix Hit Rate | Mean TTFT (ms) | p99 TTFT (ms) | p99 Group Latency (ms) | Tag |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in summary_rows:
        if row["profile"] != "straggler-0.5x":
            continue
        md_lines.append(
            f"| {row['policy']} | {row['topology']} | {row['prefix_hit_rate']} | "
            f"{row['mean_ttft_ms']} | {row['p99_ttft_ms']} | {row['p99_group_latency_ms']} | {row['tag']} |"
        )
    md_lines += [
        "",
        "## lambda_group sweep (agg-4, homogeneous)",
        "",
        "| lambda_group | Prefix Hit Rate | Mean TTFT (ms) | p99 Group Latency (ms) | Tag |",
        "|---|---|---|---|---|",
    ]
    for item in drills["lambda_group_sweep"]:
        md_lines.append(
            f"| {item['lambda_group']} | {item['prefix_hit_rate']} | "
            f"{item['mean_ttft_ms']} | {item['p99_group_latency_ms']} | Analytical/Simulated |"
        )
    md_lines += [
        "",
        "## Reading the numbers",
        "",
        "- cache_sticky packs a whole GRPO group onto the worker holding its prefix. "
        "Prefix hit rate is high (~0.94) but one worker absorbs 16 concurrent long decodes, "
        "so decode TPOT and group tail latency blow up.",
        "- queue_only spreads a group across workers and is the strongest p99 baseline here; "
        "straggler_aware is within ~3-5% on p99 and keeps the same hit rate because queue ties "
        "break toward cached workers. The cache-pressure trade-off shows up mainly in TTFT and in "
        "the lambda_group sweep, not as a p99 win over queue_only in this saturated burst trace.",
        "- In disaggregated pools with one prefill worker (1P3D) every routing policy gives the "
        "same result because there is no P worker choice; with 2-3 P workers routing moves TTFT "
        "(e.g. 3P1D with a slow P0), while p99 is dominated by the decode pool size.",
    ]
    (out_dir / "SUMMARY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return drills


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P3 Mooncake GRPO sweeps.")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-count", type=int, default=3)
    args = parser.parse_args()
    drills = run_all_sweeps(out_dir=args.out_dir, seed=args.seed, seed_count=args.seed_count)
    print(json.dumps(drills, indent=2))


if __name__ == "__main__":
    main()
