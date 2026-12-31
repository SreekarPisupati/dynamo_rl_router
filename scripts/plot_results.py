"""Render P3 sweep figures from results/policy_summary.csv and Pareto rows."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path("results")
FIGURES = RESULTS / "figures"

POLICY_ORDER = ["round_robin", "cache_sticky", "queue_only", "straggler_aware"]
COLORS = {
    "round_robin": "#7f7f7f",
    "cache_sticky": "#d62728",
    "queue_only": "#1f77b4",
    "straggler_aware": "#2ca02c",
}


def _load_summary() -> list[dict]:
    with (RESULTS / "policy_summary.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_policy_topology(rows: list[dict]) -> None:
    profiles = ["homogeneous", "straggler-0.5x"]
    topologies = ["agg-4", "1P3D", "2P2D", "3P1D"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    width = 0.2
    for ax, profile in zip(axes, profiles):
        for pi, pol in enumerate(POLICY_ORDER):
            vals = []
            for topo in topologies:
                match = [
                    r
                    for r in rows
                    if r["profile"] == profile
                    and r["topology"] == topo
                    and r["policy"] == pol
                ]
                vals.append(float(match[0]["p99_group_latency_ms"]) / 1000.0 if match else 0.0)
            xs = [i + (pi - 1.5) * width for i in range(len(topologies))]
            ax.bar(xs, vals, width=width, label=pol, color=COLORS[pol])
        ax.set_yscale("log")
        ax.set_xticks(range(len(topologies)))
        ax.set_xticklabels(topologies)
        ax.set_title(f"p99 group latency - {profile}")
        ax.set_ylabel("p99 group latency (s, log scale)")
        ax.grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("P3 simulated GRPO p99 group latency (Analytical/Simulated, 5 seeds, median)")
    fig.tight_layout()
    fig.savefig(FIGURES / "p3_pareto_topology.png", dpi=150)
    fig.savefig(FIGURES / "p3_pareto_topology.svg")
    plt.close(fig)


def plot_lambda_sweep(rows: list[dict]) -> None:
    lams = sorted({float(r["lambda_group"]) for r in rows if r["policy"].startswith("straggler_aware(lg=")})
    p99 = []
    hit = []
    for lam in lams:
        vals = [
            r
            for r in rows
            if r["policy"].startswith("straggler_aware(lg=") and float(r["lambda_group"]) == lam
        ]
        p99.append(sum(float(v["p99_group_latency_ms"]) for v in vals) / len(vals) / 1000.0)
        hit.append(sum(float(v["prefix_hit_rate"]) for v in vals) / len(vals))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(lams, p99, marker="o", color=COLORS["straggler_aware"], label="p99 group latency")
    ax.set_xlabel("lambda_group")
    ax.set_ylabel("p99 group latency (s)")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(lams, hit, marker="s", linestyle="--", color="#7f7f7f", label="prefix hit rate")
    ax2.set_ylabel("prefix hit rate")
    ax.set_title("P3 lambda_group sweep (agg-4, homogeneous, Analytical/Simulated)")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES / "p3_lambda_group_sweep.png", dpi=150)
    fig.savefig(FIGURES / "p3_lambda_group_sweep.svg")
    plt.close(fig)


def plot_hit_vs_tail(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for pol in POLICY_ORDER:
        xs = [float(r["prefix_hit_rate"]) for r in rows if r["policy"] == pol]
        ys = [float(r["p99_group_latency_ms"]) / 1000.0 for r in rows if r["policy"] == pol]
        ax.scatter(xs, ys, label=pol, color=COLORS[pol], alpha=0.75, s=32)
    ax.set_xlabel("prefix hit rate")
    ax.set_ylabel("p99 group latency (s)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.set_title("P3 cache affinity vs group tail across topologies/profiles (Analytical/Simulated)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "p3_hit_vs_tail.png", dpi=150)
    fig.savefig(FIGURES / "p3_hit_vs_tail.svg")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = _load_summary()
    with (RESULTS / "pareto_sweep.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    plot_policy_topology(summary)
    plot_lambda_sweep(rows)
    plot_hit_vs_tail(summary)
    print("wrote figures to", FIGURES)


if __name__ == "__main__":
    main()
