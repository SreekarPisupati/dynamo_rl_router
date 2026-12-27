"""Tests for Mooncake-format GRPO trace & lifecycle event generator."""

import json
import math
from pathlib import Path

import pytest

from p3_router.trace_gen import (
    GrpoTraceConfig,
    generate_grpo_trace,
    write_mooncake_jsonl,
)


def test_mooncake_schema_and_shared_prefix_blocks():
    cfg = GrpoTraceConfig(
        num_steps=1,
        groups_per_step=2,
        group_size=8,
        prefix_tokens_min=4096,
        prefix_tokens_max=8192,
        shared_system_tokens=2048,
        block_size=512,
        seed=42,
    )
    requests, events = generate_grpo_trace(cfg)
    assert len(requests) == 2 * 8

    # Group 0 rollouts must share identical prefix hash_ids up to prefix_blocks
    g0 = [r for r in requests if r.group_id == "step0_g0"]
    assert len(g0) == 8
    min_blocks = cfg.prefix_tokens_min // cfg.block_size
    prefix0 = g0[0].hash_ids[:min_blocks]
    for r in g0[1:]:
        assert r.hash_ids[:min_blocks] == prefix0

    # Different groups may share system prefix, but diverge on task-specific prefix blocks
    g1 = [r for r in requests if r.group_id == "step0_g1"]
    assert g1[0].hash_ids[:min_blocks] != g0[0].hash_ids[:min_blocks]

    # Required Mooncake fields
    for r in requests:
        rec = r.to_mooncake_dict()
        assert set(rec.keys()) == {"timestamp", "input_length", "output_length", "hash_ids"}
        assert isinstance(rec["timestamp"], int) and rec["timestamp"] >= 0
        assert rec["input_length"] >= cfg.prefix_tokens_min
        assert rec["output_length"] >= 1
        assert len(rec["hash_ids"]) == math.ceil(rec["input_length"] / cfg.block_size)


def test_heavy_tailed_and_bimodal_distributions():
    cfg = GrpoTraceConfig(
        num_steps=1,
        groups_per_step=4,
        group_size=16,
        heavy_tail_alpha=1.6,
        bimodal_prob=0.5,
        seed=7,
    )
    requests, _ = generate_grpo_trace(cfg)
    outputs = [r.output_length for r in requests]
    assert max(outputs) > 3 * min(outputs), "Expected heavy-tailed/bimodal spread"


def test_step_flush_and_worker_kill_events_and_jsonl_io(tmp_path: Path):
    cfg = GrpoTraceConfig(
        num_steps=2,
        groups_per_step=2,
        group_size=8,
        kill_at_step=1,
        kill_worker_id=0,
        seed=123,
    )
    requests, events = generate_grpo_trace(cfg)
    event_types = [e.event_type for e in events]
    assert "step_flush" in event_types
    assert "worker_kill" in event_types

    req_path = tmp_path / "trace.jsonl"
    evt_path = tmp_path / "trace.events.jsonl"
    write_mooncake_jsonl(requests, events, req_path, evt_path)

    lines = req_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(requests)
    parsed = json.loads(lines[0])
    assert {"timestamp", "input_length", "output_length", "hash_ids"} <= set(parsed.keys())

    evt_lines = evt_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(evt_lines) == len(requests) + len(events)
