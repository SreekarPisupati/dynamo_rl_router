"""Block-level radix-tree KV cache index matching Dynamo get_overlap_scores."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class _RadixNode:
    block_hash: int | None
    parent: _RadixNode | None = None
    children: dict[int, _RadixNode] = field(default_factory=dict)
    last_access_ms: float = 0.0


class WorkerRadixCache:
    """Per-worker prefix radix tree with leaf-level LRU eviction."""

    def __init__(self, capacity_blocks: int) -> None:
        if capacity_blocks <= 0:
            raise ValueError("capacity_blocks must be > 0")
        self.capacity_blocks = capacity_blocks
        self._root = _RadixNode(block_hash=None)
        self._used_blocks = 0

    @property
    def used_blocks(self) -> int:
        return self._used_blocks

    def match_prefix_blocks(self, hash_ids: list[int], now_ms: float | None = None) -> int:
        """Return contiguous prefix block count matched from block 0."""
        node = self._root
        matched = 0
        for h in hash_ids:
            child = node.children.get(h)
            if child is None:
                break
            if now_ms is not None:
                child.last_access_ms = now_ms
            node = child
            matched += 1
        return matched

    def insert_prefix(self, hash_ids: list[int], now_ms: float) -> int:
        """Insert prefix blocks into radix tree, evicting LRU leaves if over capacity."""
        node = self._root
        inserted = 0
        for h in hash_ids:
            child = node.children.get(h)
            if child is None:
                if self._used_blocks >= self.capacity_blocks:
                    if not self._evict_one_leaf():
                        break
                child = _RadixNode(block_hash=h, parent=node, last_access_ms=now_ms)
                node.children[h] = child
                self._used_blocks += 1
                inserted += 1
            else:
                child.last_access_ms = now_ms
            node = child
        return inserted

    def _evict_one_leaf(self) -> bool:
        """Evict the least-recently-used leaf node from the radix tree."""
        leaves: list[_RadixNode] = []
        stack = list(self._root.children.values())
        while stack:
            cur = stack.pop()
            if not cur.children:
                leaves.append(cur)
            else:
                stack.extend(cur.children.values())
        if not leaves:
            return False
        victim = min(leaves, key=lambda n: n.last_access_ms)
        if victim.parent is not None and victim.block_hash is not None:
            victim.parent.children.pop(victim.block_hash, None)
            self._used_blocks -= 1
            return True
        return False

    def invalidate_all(self) -> int:
        """Flush all cached KV blocks (e.g. step-boundary weight refresh)."""
        evicted = self._used_blocks
        self._root = _RadixNode(block_hash=None)
        self._used_blocks = 0
        return evicted


class RadixClusterIndex:
    """Cluster-wide KV overlap tracker exposing Dynamo get_overlap_scores semantics."""

    def __init__(self, num_workers: int, capacity_blocks_per_worker: int) -> None:
        self.workers: dict[int, WorkerRadixCache] = {
            wid: WorkerRadixCache(capacity_blocks=capacity_blocks_per_worker)
            for wid in range(num_workers)
        }

    def get_overlap_scores(
        self, hash_ids: list[int], active_workers: set[int] | None = None
    ) -> dict[int, int]:
        """Return matched prefix block counts per worker."""
        target_ids = (
            sorted(active_workers) if active_workers is not None else sorted(self.workers.keys())
        )
        return {
            wid: self.workers[wid].match_prefix_blocks(hash_ids)
            for wid in target_ids
            if wid in self.workers
        }

    def insert(self, worker_id: int, hash_ids: list[int], now_ms: float) -> int:
        return self.workers[worker_id].insert_prefix(hash_ids, now_ms=now_ms)

    def flush_worker(self, worker_id: int) -> int:
        if worker_id in self.workers:
            return self.workers[worker_id].invalidate_all()
        return 0

    def flush_all(self) -> int:
        return sum(cache.invalidate_all() for cache in self.workers.values())
