"""Tests for Pareto sweep and lifecycle drill runner."""

import csv
import json
from pathlib import Path

from p3_router.sweep import run_all_sweeps


def test_run_all_sweeps_generates_pareto_and_lifecycle_artifacts(tmp_path: Path):
    summary = run_all_sweeps(out_dir=tmp_path, seed=42)

    pareto_csv = tmp_path / "pareto_sweep.csv"
    lifecycle_json = tmp_path / "lifecycle_drills.json"
    summary_md = tmp_path / "SUMMARY.md"
    trace_jsonl = tmp_path / "grpo_trace.jsonl"

    assert pareto_csv.exists()
    assert lifecycle_json.exists()
    assert summary_md.exists()
    assert trace_jsonl.exists()

    with pareto_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # 4 policies x 4 topologies (agg-4, 1P3D, 2P2D, 3P1D) = 16 rows + lambda grid
    assert len(rows) >= 16
    assert {
        "profile",
        "policy",
        "topology",
        "prefix_hit_rate",
        "p99_group_latency_ms",
        "p99_ttft_ms",
        "tag",
    } <= set(rows[0].keys())
    assert {r["profile"] for r in rows} == {"homogeneous", "straggler-0.5x"}

    summary_csv = tmp_path / "policy_summary.csv"
    assert summary_csv.exists()
    with summary_csv.open("r", encoding="utf-8") as f:
        summary_rows = list(csv.DictReader(f))
    # 2 profiles x 4 topologies x 4 policies = 32 aggregated rows
    assert len(summary_rows) == 32
    assert summary_rows[0]["seeds"] == "3"

    drills = json.loads(lifecycle_json.read_text(encoding="utf-8"))
    assert "step_flush_spike_ms" in drills
    assert "sigkill_failover_recovery_s" in drills
    assert drills["tag"] == "Analytical/Simulated"
    assert summary["p99_reduction_pct"] > 0.0
    assert summary["slow_p99_reduction_pct"] > 0.0
    assert summary["sigkill_failover_redispatch_s"] >= 0.25
    assert summary["sigkill_failover_recovery_s"] > 0.0
    assert summary["failover_completed_requests"] == summary["failover_expected_requests"]
    assert len(summary["lambda_group_sweep"]) == 4
