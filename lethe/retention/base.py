"""RetentionPolicy protocol (DESIGN2.md §4).

The seam between ``MemoryStore`` and any individual retention
strategy. ``MemoryStore`` does not know about half-lives or
frequencies or TTLs — it just calls these four methods.

Four contracts:

  - ``on_capture``  — a new memory was stored. Policy may record
                      initial state (e.g. capture timestamp).
  - ``on_access``   — a memory was returned by ``recall``. Policy
                      may record access time/count.
  - ``score``       — return a continuous importance number if the
                      policy has one, else ``None``. Used by the
                      consolidation pass for promote/demote decisions;
                      policies without a score are passed over for
                      those calls.
  - ``select_for_eviction`` — given a candidate set and a target
                      capacity, return the IDs to remove. The
                      invariant ``len(returned) <= len(candidates) - capacity``
                      must hold for every implementation.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable

from lethe.memory_item import MemoryItem


@runtime_checkable
class RetentionPolicy(Protocol):
    """Strategy for deciding which memories survive and which are pruned.

    Implementations are small, independently testable, and free to
    keep whatever internal bookkeeping they need (LRU timestamps,
    LFU counts, etc.) — the four methods below are the only contract
    ``MemoryStore`` relies on.

    Why a ``Protocol`` rather than an ABC: callers can implement a
    policy with a plain class and still satisfy the type checker.
    For tests we still want ``@runtime_checkable`` so
    ``isinstance(obj, RetentionPolicy)`` works without inheritance.
    """

    def on_capture(self, memory: MemoryItem, now: datetime) -> None:
        """Called once when a memory is first stored."""

    def on_access(self, memory: MemoryItem, now: datetime) -> None:
        """Called whenever a memory is returned by ``recall()``."""

    def score(self, memory: MemoryItem, now: datetime) -> float | None:
        """A continuous importance number, or ``None`` if the policy
        has none. Used for logging/inspection and for the
        promote/demote pass; policies returning ``None`` are skipped
        over by consolidation.

        Eviction decisions do NOT flow from this score — they flow
        from ``select_for_eviction``."""

    def select_for_eviction(
        self,
        candidates: list[MemoryItem],
        capacity: int,
        now: datetime,
    ) -> list[str]:
        """Return IDs to remove to bring ``candidates`` back to
        ``capacity``. Empty list if no eviction needed.

        Invariant: ``len(returned) <= max(0, len(candidates) - capacity)``.
        """
        ...  # Protocol method body is implicit; concrete impls define behavior.


__all__ = ["RetentionPolicy"]
