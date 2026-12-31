"""KV-aware and straggler-aware routing policies matching Dynamo lib/router/kv-router."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class RoutingPolicy(str, Enum):
    ROUND_ROBIN = "round_robin"
    CACHE_STICKY = "cache_sticky"
    QUEUE_ONLY = "queue_only"
    STRAGGLER_AWARE = "straggler_aware"


@dataclass(frozen=True)
class RouterConfig:
    """Scoring weights for Dynamo KV + straggler-aware routing."""

    policy: RoutingPolicy = RoutingPolicy.STRAGGLER_AWARE
    lambda_cache: float = 1.0
    lambda_queue: float = 0.35
    lambda_group: float = 0.85


class StragglerAwareRouter:
    """Selects workers using overlap scores, queue depth, and group tail pressure."""

    def __init__(self, cfg: RouterConfig | None = None) -> None:
        self.cfg = cfg or RouterConfig()
        self._rr_cursor = 0

    def select_worker(
        self,
        overlap_blocks: dict[int, int],
        total_blocks: int,
        queue_load_norm: dict[int, float],
        group_tail_pressure: float = 0.0,
    ) -> int:
        """Return the selected worker_id from candidate workers."""
        candidates = sorted(queue_load_norm.keys())
        if not candidates:
            raise ValueError("No candidate workers available")

        policy = self.cfg.policy
        if policy == RoutingPolicy.ROUND_ROBIN:
            wid = candidates[self._rr_cursor % len(candidates)]
            self._rr_cursor += 1
            return wid

        if policy == RoutingPolicy.CACHE_STICKY:
            return max(
                candidates,
                key=lambda w: (overlap_blocks.get(w, 0), -queue_load_norm[w], -w),
            )

        if policy == RoutingPolicy.QUEUE_ONLY:
            return min(candidates, key=lambda w: (queue_load_norm[w], -overlap_blocks.get(w, 0), w))

        # STRAGGLER_AWARE: penalize excess queue load relative to least-loaded worker
        denom = max(1, total_blocks)
        p_tail = max(0.0, min(1.0, group_tail_pressure))
        min_q = min(queue_load_norm[w] for w in candidates)
        best_w = candidates[0]
        best_score = float("-inf")
        for w in candidates:
            c_saved = overlap_blocks.get(w, 0) / denom
            q_excess = queue_load_norm[w] - min_q
            score = (
                self.cfg.lambda_cache * c_saved
                - (self.cfg.lambda_queue + self.cfg.lambda_group * p_tail) * q_excess
            )
            if score > best_score:
                best_score = score
                best_w = w
        return best_w
