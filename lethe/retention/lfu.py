"""LFU policy (DESIGN2.md §5).

Evicts the *least-frequently-accessed* memories first. Tracks each
memory's access count in an internal dict, updated via ``on_access``.
Per spec: ties broken by age (oldest of the tied group goes first).

LFU requires bookkeeping the protocol doesn't otherwise expose: a
count per item id. We keep that state here rather than on the
``MemoryItem`` because ``access_count`` already exists on the item
and is updated by ``MemoryStore.recall`` — we read from that field
rather than maintaining a parallel counter.

``score()`` returns ``None`` — LFU has no continuous importance
number. The Forget Log will record ``importance_score`` as
``None`` for LFU evictions.

Workload it suits: caches with a stable set of "hot" items that
get asked for repeatedly. LFU on durable-fact retention can
outperform LRU when the same durable fact gets queried
repeatedly (it dominates retrieval by inertia). The benchmark
documents where this works and where it doesn't.
"""

from __future__ import annotations

from datetime import datetime

from lethe.memory_item import MemoryItem


class LFUPolicy:
    """Least-Frequently-Used retention policy.

    Eviction rule: drop the items with the lowest ``access_count``,
    oldest-first among ties.
    """

    name = "lfu"

    def on_capture(self, memory: MemoryItem, now: datetime) -> None:
        """LFU reads ``access_count`` from the item directly — no
        external state to update on capture."""
        return

    def on_access(self, memory: MemoryItem, now: datetime) -> None:
        """``MemoryStore.recall`` already increments ``access_count``;
        nothing to track here."""
        return

    def score(self, memory: MemoryItem, now: datetime) -> float | None:
        """LFU has no continuous importance score. Return ``None``."""
        return None

    def select_for_eviction(
        self,
        candidates: list[MemoryItem],
        capacity: int,
        now: datetime,
    ) -> list[str]:
        """Return IDs of the least-frequently-accessed items.

        Sort key: ``(access_count, created_at, id)`` ascending. Ties
        on access_count are broken by age (oldest first), per spec.
        """
        if len(candidates) <= capacity:
            return []
        ordered = sorted(
            candidates,
            key=lambda m: (m.access_count, m.created_at, m.id),
        )
        n_to_evict = len(candidates) - capacity
        return [m.id for m in ordered[:n_to_evict]]
