"""Tests for worker radix-tree KV cache and FPM analytical timing model."""

import pytest

from p3_router.fpm import FpmConfig, FpmModel
from p3_router.radix import RadixClusterIndex, WorkerRadixCache


def test_radix_prefix_overlap_lru_eviction_and_flush():
    cache = WorkerRadixCache(capacity_blocks=4)
    # Insert 3 blocks [10, 20, 30]
    cache.insert_prefix([10, 20, 30], now_ms=1.0)
    assert cache.match_prefix_blocks([10, 20, 30, 40]) == 3
    # Prefix must be contiguous from block 0!
    assert cache.match_prefix_blocks([10, 99, 30]) == 1

    # Insert [50, 60] -> total 5 blocks > capacity 4 -> evicts LRU leaf/oldest [10,20,30] tail
    cache.insert_prefix([50, 60], now_ms=2.0)
    assert cache.used_blocks <= 4
    # [50, 60] should remain cached
    assert cache.match_prefix_blocks([50, 60]) == 2

    # Flush invalidates all KV blocks
    evicted = cache.invalidate_all()
    assert evicted > 0
    assert cache.used_blocks == 0
    assert cache.match_prefix_blocks([50, 60]) == 0


def test_radix_cluster_get_overlap_scores():
    cluster = RadixClusterIndex(num_workers=3, capacity_blocks_per_worker=16)
    cluster.insert(worker_id=1, hash_ids=[1, 2, 3, 4], now_ms=1.0)
    cluster.insert(worker_id=2, hash_ids=[1, 2], now_ms=1.0)

    scores = cluster.get_overlap_scores([1, 2, 3, 4, 5])
    assert scores == {0: 0, 1: 4, 2: 2}

    cluster.flush_all()
    assert cluster.get_overlap_scores([1, 2, 3, 4, 5]) == {0: 0, 1: 0, 2: 0}


def test_fpm_ttft_and_tpot_monotonicity():
    fpm = FpmModel(FpmConfig())
    t_cold = fpm.prefill_ms(uncached_tokens=4096, active_prefill_tokens=0)
    t_warm = fpm.prefill_ms(uncached_tokens=512, active_prefill_tokens=0)
    assert t_cold > t_warm > 0.0

    t_disagg = fpm.kv_transfer_ms(kv_tokens=4096)
    assert t_disagg > 0.0

    tpot_low = fpm.tpot_ms(active_seqs=2, active_kv_tokens=2048)
    tpot_high = fpm.tpot_ms(active_seqs=16, active_kv_tokens=32768)
    assert tpot_high > tpot_low > 0.0
