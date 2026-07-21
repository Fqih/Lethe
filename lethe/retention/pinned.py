"""PinnedOverlay (DESIGN2.md §6).

Wraps any ``RetentionPolicy`` to exempt a set of memories from
eviction. The wrapped policy never sees the pinned candidates.

Pinning is a *wrapper*, not a seventh policy, because "never forget
this" is orthogonal to whichever base policy is active. The same
overlay should work over ScoreDecayPolicy, FIFOPolicy, or anything
else we ship.
"""

from __future__ import annotations

from datetime import datetime
from typing import Callable

from lethe.memory_item import MemoryItem
from lethe.retention.base import RetentionPolicy


class PinnedOverlay:
    """Decorator-style wrapper: delegate to an inner policy, except
    for items that match the pin predicate.

    The pin predicate is a plain ``Callable[[MemoryItem], bool]``
    that returns True for items that should never be evicted.
    Callers can pin by id, by tag, by content prefix — whatever
    fits the use case.
    """

    name = "pinned"

    def __init__(
        self,
        inner: RetentionPolicy,
        is_pinned: Callable[[MemoryItem], bool],
    ) -> None:
        self.inner = inner
        self._is_pinned = is_pinned

    # The overlay does not capture or access anything itself; it just
    # forwards the hooks to the inner policy so the inner policy's
    # bookkeeping stays consistent (e.g. LFU's access counts still
    # increment even for pinned items).
    def on_capture(self, memory: MemoryItem, now: datetime) -> None:
        self.inner.on_capture(memory, now)

    def on_access(self, memory: MemoryItem, now: datetime) -> None:
        self.inner.on_access(memory, now)

    def score(self, memory: MemoryItem, now: datetime) -> float | None:
        return self.inner.score(memory, now)

    def select_for_eviction(
        self,
        candidates: list[MemoryItem],
        capacity: int,
        now: datetime,
    ) -> list[str]:
        """Delegate to the inner policy on the unpinned subset.

        Important: ``capacity`` is the *post-eviction* target for
        the whole candidate set, including pinned items. If pinning
        forces the inner policy to evict fewer than
        ``len(candidates) - capacity``, the surplus stays — by
        design, since pinned items are immune.
        """
        pinned = [c for c in candidates if self._is_pinned(c)]
        unpinned = [c for c in candidates if not self._is_pinned(c)]
        # Pass capacity = desired total kept (pinned + unpinned) minus
        # the pinned count, so the inner policy evicts down to that.
        adjusted_capacity = max(0, capacity - len(pinned))
        evicted_ids = self.inner.select_for_eviction(
            unpinned, capacity=adjusted_capacity, now=now
        )
        return evicted_ids
