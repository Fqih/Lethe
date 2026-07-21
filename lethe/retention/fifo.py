"""FIFO policy (DESIGN2.md §5).

Evicts the *oldest-captured* memories first. Track nothing except
the capture time, which is already on ``MemoryItem.created_at``.

Per the spec's "no fabricated scores" rule: FIFO has no continuous
importance number. ``score()`` returns ``None`` so the consolidation
pass's promote/demote logic (which calls ``policy.score``) is
correctly a no-op for FIFO — there's no continuous importance scale
to threshold against.

Workload it suits: simple caches where age correlates with
irrelevance and you don't have access-time signals. Generally
dominated by ScoreDecayPolicy on durable-fact retention (see
benchmark).
"""

from __future__ import annotations

from datetime import datetime

from lethe.memory_item import MemoryItem


class FIFOPolicy:
    """First-In, First-Out retention policy.

    Eviction rule: drop the items whose ``created_at`` is the
    earliest, oldest first. Within a single timestamp, ties are
    broken by string-id ordering for determinism (insertion-order
    is not preserved by ``MemoryItem``).
    """

    name = "fifo"

    def on_capture(self, memory: MemoryItem, now: datetime) -> None:
        """FIFO needs nothing beyond what's already on the item."""
        return

    def on_access(self, memory: MemoryItem, now: datetime) -> None:
        """FIFO ignores access time — that's LRU's job."""
        return

    def score(self, memory: MemoryItem, now: datetime) -> float | None:
        """FIFO has no continuous importance score. Return ``None``.

        The Forget Log will record ``importance_score=None`` for
        FIFO-driven evictions — see DESIGN2.md §8.
        """
        return None

    def select_for_eviction(
        self,
        candidates: list[MemoryItem],
        capacity: int,
        now: datetime,
    ) -> list[str]:
        """Return IDs of the oldest-captured items, oldest first.

        Eviction count = ``max(0, len(candidates) - capacity)``.
        Ties on ``created_at`` are broken by id (lexicographic) for
        determinism.
        """
        if len(candidates) <= capacity:
            return []
        # Sort by created_at ascending, then id ascending for tie-break.
        ordered = sorted(candidates, key=lambda m: (m.created_at, m.id))
        n_to_evict = len(candidates) - capacity
        return [m.id for m in ordered[:n_to_evict]]
