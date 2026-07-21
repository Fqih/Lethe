"""ScoreDecayPolicy: the default retention strategy (DESIGN2.md §5).

This wraps the existing ``DecayConfig`` math verbatim. The point of
the refactor is *not* to change behavior — it is to prove that the
``RetentionPolicy`` abstraction can host today's behavior without
modification. If this policy produces identical numbers to the
pre-refactor ``MemoryStore``, every other policy can slot in
without disturbing the public API.

Behavior:
  - ``score(item, now)`` returns the decayed importance score
    (``score_0 * access_count_bonus * e^(-λΔt)``), same as
    ``lethe.decay.decay_score``.
  - ``on_capture`` is a no-op (initial scoring happens in
    ``MemoryStore.remember``).
  - ``on_access`` is a no-op (reinforcement happens in
    ``MemoryStore.recall`` via ``scorer.reinforce``).
  - ``select_for_eviction`` returns the IDs of cold-tier items
    whose grace period has elapsed. The caller passes
    ``capacity=0`` to evict all eligible items, matching today's
    ``plan_cold_expirations`` behavior.
"""

from __future__ import annotations

from datetime import datetime

from lethe.decay import DecayConfig, decay_score
from lethe.memory_item import MemoryItem


class ScoreDecayPolicy:
    """Decay-and-reinforce retention policy.

    This is the policy that produces today's default behavior. It
    exists as a ``RetentionPolicy`` implementation so the
    MemoryStore integration has a single code path that always
    goes through the policy interface — but the math is identical
    to what shipped before the refactor.
    """

    name = "score_decay"

    def __init__(self, config: DecayConfig) -> None:
        self.config = config

    def on_capture(self, memory: MemoryItem, now: datetime) -> None:
        # Initial scoring is performed by ``MemoryStore.remember``
        # before this hook fires. We do not double-count it here.
        return

    def on_access(self, memory: MemoryItem, now: datetime) -> None:
        # Retrieval-time reinforcement is performed by
        # ``MemoryStore.recall`` before this hook fires. No-op here.
        return

    def score(self, memory: MemoryItem, now: datetime) -> float | None:
        """Continuous decayed importance score."""
        return decay_score(memory, now=now, config=self.config)

    def select_for_eviction(
        self,
        candidates: list[MemoryItem],
        capacity: int,
        now: datetime,
    ) -> list[str]:
        """Evict any cold-tier candidate whose grace period has elapsed.

        Mirrors ``plan_cold_expirations`` exactly: an item is
        eviction-eligible iff ``tier == 'cold'`` and
        ``(now - cold_since) >= cold_grace_period_seconds``.

        ``capacity`` is honored: we never return more IDs than
        needed to reach it. Pass ``capacity=0`` to evict all
        eligible items (the typical consolidation call).
        """
        evict: list[str] = []
        for item in candidates:
            if item.tier != "cold" or item.cold_since is None:
                continue
            age = (now - item.cold_since).total_seconds()
            if age >= self.config.cold_grace_period_seconds:
                evict.append(item.id)
        # Honor capacity invariant — never evict more than needed.
        max_evictable = max(0, len(candidates) - capacity)
        return evict[:max_evictable]
