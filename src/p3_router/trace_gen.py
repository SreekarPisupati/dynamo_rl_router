"""Mooncake-format GRPO rollout trace and lifecycle event generator."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class GrpoTraceConfig:
    """Configuration for synthetic GRPO Mooncake-format traces."""

    num_steps: int = 3
    groups_per_step: int = 4
    group_size: int = 16
    prefix_tokens_min: int = 4096
    prefix_tokens_max: int = 16384
    shared_system_tokens: int = 4096
    suffix_tokens_min: int = 64
    suffix_tokens_max: int = 512
    block_size: int = 512
    inter_group_ms: int = 250
    intra_group_jitter_ms: int = 25
    heavy_tail_alpha: float = 1.5
    base_output_tokens: int = 64
    max_output_tokens: int = 4096
    bimodal_prob: float = 0.25
    agentic_burst_multiplier: float = 4.0
    step_refresh_ms: int = 1200
    kill_at_step: int | None = None
    kill_worker_id: int = 0
    kill_offset_ms: int = 150
    seed: int = 42


@dataclass(frozen=True)
class RolloutRequest:
    """Single rollout request compatible with Mooncake JSONL + RL metadata."""

    request_id: str
    group_id: str
    step_id: int
    group_size: int
    timestamp: int
    input_length: int
    output_length: int
    hash_ids: list[int]

    def to_mooncake_dict(self) -> dict:
        """Return strict kvcache-ai/Mooncake JSONL schema."""
        return {
            "timestamp": self.timestamp,
            "input_length": self.input_length,
            "output_length": self.output_length,
            "hash_ids": self.hash_ids,
        }

    def to_event_dict(self) -> dict:
        """Return companion RL metadata dictionary."""
        return {
            "event_type": "request",
            "request_id": self.request_id,
            "group_id": self.group_id,
            "step_id": self.step_id,
            "group_size": self.group_size,
            **self.to_mooncake_dict(),
        }


@dataclass(frozen=True)
class LifecycleEvent:
    """Synchronous step-boundary flush or mid-step worker kill event."""

    event_type: Literal["step_flush", "worker_kill"]
    step_id: int
    timestamp: int
    duration_ms: int = 0
    worker_id: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _sample_output_length(rng: random.Random, cfg: GrpoTraceConfig) -> int:
    # Pareto heavy tail + optional bimodal agentic reasoning burst
    pareto = (rng.paretovariate(cfg.heavy_tail_alpha) - 1.0) * cfg.base_output_tokens
    length = cfg.base_output_tokens + int(pareto)
    if rng.random() < cfg.bimodal_prob:
        length = int(length * cfg.agentic_burst_multiplier)
    return max(1, min(cfg.max_output_tokens, length))


def generate_grpo_trace(
    cfg: GrpoTraceConfig,
) -> tuple[list[RolloutRequest], list[LifecycleEvent]]:
    """Generate deterministic Mooncake-format GRPO requests and lifecycle events."""
    rng = random.Random(cfg.seed)
    requests: list[RolloutRequest] = []
    events: list[LifecycleEvent] = []

    next_hash_id = 1
    current_ts = 0

    for step_id in range(cfg.num_steps):
        step_start_ts = current_ts
        sys_blocks = math.ceil(cfg.shared_system_tokens / cfg.block_size) if cfg.shared_system_tokens > 0 else 0
        sys_hashes = list(range(next_hash_id, next_hash_id + sys_blocks))
        next_hash_id += sys_blocks

        for g_idx in range(cfg.groups_per_step):
            group_id = f"step{step_id}_g{g_idx}"
            prefix_len = rng.randint(cfg.prefix_tokens_min, cfg.prefix_tokens_max)
            num_prefix_blocks = math.ceil(prefix_len / cfg.block_size)
            task_blocks = max(0, num_prefix_blocks - sys_blocks)
            prefix_hashes = sys_hashes + list(range(next_hash_id, next_hash_id + task_blocks))
            next_hash_id += task_blocks

            group_base_ts = current_ts
            for r_idx in range(cfg.group_size):
                suffix_len = rng.randint(cfg.suffix_tokens_min, cfg.suffix_tokens_max)
                input_len = prefix_len + suffix_len
                total_blocks = math.ceil(input_len / cfg.block_size)
                suffix_blocks = max(0, total_blocks - num_prefix_blocks)
                req_hashes = prefix_hashes + list(
                    range(next_hash_id, next_hash_id + suffix_blocks)
                )
                next_hash_id += suffix_blocks

                ts = group_base_ts + rng.randint(0, cfg.intra_group_jitter_ms)
                out_len = _sample_output_length(rng, cfg)
                requests.append(
                    RolloutRequest(
                        request_id=f"{group_id}_r{r_idx}",
                        group_id=group_id,
                        step_id=step_id,
                        group_size=cfg.group_size,
                        timestamp=ts,
                        input_length=input_len,
                        output_length=out_len,
                        hash_ids=req_hashes,
                    )
                )
            current_ts += cfg.inter_group_ms

        if cfg.kill_at_step is not None and step_id == cfg.kill_at_step:
            events.append(
                LifecycleEvent(
                    event_type="worker_kill",
                    step_id=step_id,
                    timestamp=step_start_ts + cfg.kill_offset_ms,
                    worker_id=cfg.kill_worker_id,
                )
            )

        if step_id < cfg.num_steps - 1:
            events.append(
                LifecycleEvent(
                    event_type="step_flush",
                    step_id=step_id,
                    timestamp=current_ts,
                    duration_ms=cfg.step_refresh_ms,
                )
            )
            current_ts += cfg.step_refresh_ms

    requests.sort(key=lambda r: (r.timestamp, r.request_id))
    events.sort(key=lambda e: (e.timestamp, e.event_type))
    return requests, events


def write_mooncake_jsonl(
    requests: list[RolloutRequest],
    events: list[LifecycleEvent],
    requests_path: Path,
    events_path: Path | None = None,
) -> None:
    """Write standard Mooncake JSONL and optional companion lifecycle events JSONL."""
    requests_path.parent.mkdir(parents=True, exist_ok=True)
    with requests_path.open("w", encoding="utf-8") as f:
        for req in requests:
            f.write(json.dumps(req.to_mooncake_dict()) + "\n")

    if events_path is not None:
        events_path.parent.mkdir(parents=True, exist_ok=True)
        combined = [req.to_event_dict() for req in requests] + [
            evt.to_dict() for evt in events
        ]
        combined.sort(key=lambda item: item["timestamp"])
        with events_path.open("w", encoding="utf-8") as f:
            for item in combined:
                f.write(json.dumps(item) + "\n")
