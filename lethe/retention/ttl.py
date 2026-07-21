"""TTL policy (DESIGN2.md §5).

Hard expiry after a fixed ``max_age`` regardless of access or
importance. Memories past ``max_age`` are always eviction candidates
ahead of anything within the window. Within-window ordering falls
back to insertion order.

Per spec: this policy has no continuous importance number, so
``score()`` returns ``None``. The Forget Log will record
``importance_score`` as ``None`` for TTL-driven evictions.

Workload it suits: compliance-sensitive deployments (memory must be
gone after a fixed time no matter how important it scored) and
ephemeral sessions where age alone is the eviction rule. The
benchmark documents how badly this fares on durable-fact
retention when facts aren't queried in the TTL window — exactly
the failure mode the spec wants documented.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from lethe.memory_item import MemoryItem


class TTLPolicy:
    """Time-To-Live retention policy.

    Eviction rule: drop any item whose age (relative to
    ``now``) exceeds ``max_age``. ``max_age`` is expressed in
    seconds and defaults to 1 day.
    """

    name = "ttl"

    def __init__(self, max_age_seconds: float = 86_400.0) -> None:
        if max_age_seconds < 0:
            raise ValueError(
                f"max_age_seconds must be non-negative; got {max_age_seconds}"
            )
        # ``max_age_seconds=0`` is allowed: every item is past TTL on the
        # first call. Useful for "never remember anything" test cases
        # and as a degenerate upper bound.
        self.max_age_seconds = max_age_seconds

    def on_capture(self, memory: MemoryItem, now: datetime) -> None:
        """TTL needs nothing beyond what's already on the item."""
        return

    def on_access(self, memory: MemoryItem, now: datetime) -> None:
        """TTL ignores access time — that's LRU's job."""
        return

    def score(self, memory: MemoryItem, now: datetime) -> float | None:
        """TTL has no continuous importance score. Return ``None``.

        Forgetting log entries will carry ``importance_score=None``
        for TTL-driven evictions.
        """
        return None

    def select_for_eviction(
        self,
        candidates: list[MemoryItem],
        capacity: int,
        now: datetime,
    ) -> list[str]:
        """Return IDs of items older than ``max_age_seconds``.

        Sort: oldest-first within the expired set, so the most
        overdue items go first. Within-window items are kept (we
        return at most ``len(candidates) - capacity`` items).
        """
        if len(candidates) <= capacity:
            return []
        # Compute ages; only items past max_age are evict-eligible.
        # For determinism, sort expired items by created_at ascending
        # (most overdue first) then by id.
        expired: list[MemoryItem] = []
        for item in candidates:
            age = (now - item.created_at).total_seconds()
            if age >= self.max_age_seconds:
                expired.append(item)
        expired.sort(key=lambda m: (m.created_at, m.id))
        n_to_evict = len(candidates) - capacity
        return [m.id for m in expired[:n_to_evict]]