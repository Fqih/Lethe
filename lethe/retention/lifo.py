"""LIFO policy (DESIGN2.md §5).

Evicts the *newest-captured* memories first. The opposite of FIFO.

Per the spec, this is "the outlier/niche case" — included as a
documented technique, not a general recommendation. It is expected
to perform worse than every other policy on durable-fact retention,
and the benchmark shows that rather than hides it.

Per the "no fabricated scores" rule: LIFO has no continuous
importance number. ``score()`` returns ``None``. The Forget Log
will record ``importance_score=None`` for LIFO evictions.

Workload it suits: essentially none, in practice. LIFO is included
here because it is the natural counterpart to FIFO and because
some pathological workloads (a flood of new captures that should
immediately displace older, less-recent material) can benefit from
it. The benchmark documents where this is the wrong choice.
"""

from __future__ import annotations

from datetime import datetime

from lethe.memory_item import MemoryItem


class LIFOPolicy:
    """Last-In, First-Out retention policy.

    Eviction rule: drop the items whose ``created_at`` is the
    latest, newest first. Within a single timestamp, ties are
    broken by string-id ordering (descending) for determinism.
    """

    name = "lifo"

    def on_capture(self, memory: MemoryItem, now: datetime) -> None:
        return

    def on_access(self, memory: MemoryItem, now: datetime) -> None:
        return

    def score(self, memory: MemoryItem, now: datetime) -> float | None:
        """LIFO has no continuous importance score. Return ``None``."""
        return None

    def select_for_eviction(
        self,
        candidates: list[MemoryItem],
        capacity: int,
        now: datetime,
    ) -> list[str]:
        if len(candidates) <= capacity:
            return []
        # Newest created_at first; id-descending tie-break for determinism.
        ordered = sorted(
            candidates,
            key=lambda m: (m.created_at, m.id),
            reverse=True,
        )
        n_to_evict = len(candidates) - capacity
        return [m.id for m in ordered[:n_to_evict]]
