"""FIFO policy (DESIGN2.md §5).

Implemented in Step 2 of the spec. This stub exists only so the
``RetentionPolicy`` protocol tests can import ``FIFOPolicy``; it
will be replaced with the real implementation once the protocol
tests are green and the ScoreDecay refactor is committed.
"""

from __future__ import annotations

from datetime import datetime

from lethe.memory_item import MemoryItem


class FIFOPolicy:
    """Stub. Real FIFO eviction logic lands in Step 2."""

    name = "fifo"

    def on_capture(self, memory: MemoryItem, now: datetime) -> None:
        return

    def on_access(self, memory: MemoryItem, now: datetime) -> None:
        return

    def score(self, memory: MemoryItem, now: datetime) -> float | None:
        return None

    def select_for_eviction(
        self,
        candidates: list[MemoryItem],
        capacity: int,
        now: datetime,
    ) -> list[str]:
        if len(candidates) <= capacity:
            return []
        # Placeholder: evict the first N items by insertion order.
        # Step 2 replaces this with created_at-based ordering.
        return [c.id for c in candidates[capacity:]][: max(0, len(candidates) - capacity)]