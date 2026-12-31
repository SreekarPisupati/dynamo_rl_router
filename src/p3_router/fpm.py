"""Forward-Pass Metrics (FPM) analytical latency model for TTFT and TPOT."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FpmConfig:
    """Analytical FPM timing parameters.

    These are hand-set defaults, NOT calibrated against live vLLM/SGLang. The
    calibration bundle lives in scripts/aikosh_20g_live_cal.sh; every reported
    number stays tagged Analytical/Simulated until that has been run.
    """

    prefill_base_ms: float = 8.0
    prefill_ms_per_1k_tokens: float = 11.5
    prefill_contention_ms_per_1k_active: float = 2.0
    tpot_base_ms: float = 12.0
    tpot_ms_per_active_seq: float = 1.4
    tpot_ms_per_1k_kv_tokens: float = 0.25
    kv_transfer_base_ms: float = 3.5
    kv_transfer_ms_per_1k_tokens: float = 1.2


class FpmModel:
    """Computes prefill TTFT, decode TPOT, and disaggregated P->D KV transfer latency."""

    def __init__(self, cfg: FpmConfig | None = None) -> None:
        self.cfg = cfg or FpmConfig()

    def prefill_ms(self, uncached_tokens: int, active_prefill_tokens: int = 0) -> float:
        """Compute prefill latency for uncached tokens under current prefill load."""
        uncached_k = max(0, uncached_tokens) / 1000.0
        active_k = max(0, active_prefill_tokens) / 1000.0
        return (
            self.cfg.prefill_base_ms
            + self.cfg.prefill_ms_per_1k_tokens * uncached_k
            + self.cfg.prefill_contention_ms_per_1k_active * active_k
        )

    def kv_transfer_ms(self, kv_tokens: int) -> float:
        """Compute disaggregated P->D KV cache handoff time."""
        if kv_tokens <= 0:
            return 0.0
        return self.cfg.kv_transfer_base_ms + self.cfg.kv_transfer_ms_per_1k_tokens * (
            kv_tokens / 1000.0
        )

    def tpot_ms(self, active_seqs: int, active_kv_tokens: int) -> float:
        """Compute per-output-token latency for continuous batching decode."""
        seqs = max(1, active_seqs)
        kv_k = max(0, active_kv_tokens) / 1000.0
        return (
            self.cfg.tpot_base_ms
            + self.cfg.tpot_ms_per_active_seq * seqs
            + self.cfg.tpot_ms_per_1k_kv_tokens * kv_k
        )
