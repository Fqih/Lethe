"""LRU policy (DESIGN2.md §5).

Evicts the *least-recently-accessed* memories first. Tracks each
memory's ``last_accessed_at`` via the ``on_access`` hook. The
initial capture counts as an access, so a freshly captured memory
has ``last_accessed_at = created_at`` and is "recent" until it
falls behind.

Per the spec, ``score()`` returns ``None`` — LRU has no continuous
importance number. The Forget Log will record ``importance_score``
as ``None`` for LRU evictions.

Workload it suits: read-heavy caches where hot items should stay
hot (most recently read), but write-once-and-never items should
age out. On durable-fact retention, LRU typically outperforms FIFO
on the benchmark because the recall questions actually touch the
facts, refreshing their last-accessed time.
"""

from __future__ import annotations

from datetime import datetime

from lethe.memory_item import MemoryItem


class LRUPolicy:
    """Least-Recently-Used retention policy.

    Eviction rule: drop the items whose ``last_accessed_at`` is the
    earliest. We do not maintain a separate bookkeeping dict —
    ``MemoryItem.last_accessed_at`` is already authoritative and
    updated by ``MemoryStore.recall`` on every hit.
    """

    name = "lru"

    def on_capture(self, memory: MemoryItem, now: datetime) -> None:
        """Capture counts as an initial access; ``MemoryStore.remember``
        has already set ``last_accessed_at = created_at``, so this hook
        has nothing to do."""
        return

    def on_access(self, memory: MemoryItem, now: datetime) -> None:
        """The store refreshes ``last_accessed_at`` on each recall; we
        don't need to track anything externally."""
        return

    def score(self, memory: MemoryItem, now: datetime) -> float | None:
        """LRU has no continuous score. Return ``None``.

        Forgetting log entries will carry ``importance_score=None``
        for LRU-driven evictions.
        """
        return None

    def select_for_eviction(
        self,
        candidates: list[MemoryItem],
        capacity: int,
        now: datetime,
    ) -> list[str]:
        """Return IDs of the least-recently-accessed items.

        Ties on ``last_accessed_at`` are broken by ``created_at``
        (older first) and then by id, for determinism.
        """
        if len(candidates) <= capacity:
            return []
        # Earliest last_accessed_at first; tie-break by created_at then id.
        ordered = sorted(
            candidates,
            key=lambda m: (m.last_accessed_at, m.created_at, m.id),
        )
        n_to_evict = len(candidates) - capacity
        return [m.id for m in ordered[:n_to_evict]]
