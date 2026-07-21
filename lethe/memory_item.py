"""MemoryItem: the persistent record Lethe stores and retrieves.

This module is intentionally tiny. All scoring, decay, and lifecycle
decisions live in ``scorer.py``, ``decay.py``, and ``store.py``. MemoryItem
itself is a passive value object: it holds data and validates its own
shape, and that's it.

Why frozen: a memory record should be a value. Updates go through
``dataclasses.replace`` so every change produces a new record rather than
mutating shared state — this makes forgetting, recall, and forgetting-log
reasoning much easier to reason about.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Literal

# Allowed tiers. ``Literal`` is a static-type-checker hint; we also enforce
# the same set at runtime in ``__post_init__`` so misbehaving callers fail
# loudly instead of silently storing an unknown tier.
Tier = Literal["short_term", "long_term", "cold"]
_ALLOWED_TIERS: tuple[Tier, ...] = ("short_term", "long_term", "cold")

# Embedding vectors can be hundreds or thousands of floats; printing the
# full list in a repr makes logs unreadable. Truncate for readability.
_REPR_EMBEDDING_HEAD = 6


@dataclass(frozen=True)
class MemoryItem:
    """A single memory record (DESIGN.md §5).

    ``id`` is unique within a store. ``embedding`` is whatever vector the
    configured ``Embedder`` returned — a list of floats. ``tier`` starts
    as ``"short_term"`` and only moves to ``"long_term"`` or ``"cold"``
    through the consolidation/demotion logic (Phase 2).
    """

    id: str
    content: str
    embedding: list[float] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.fromtimestamp(0))
    last_accessed_at: datetime = field(
        default_factory=lambda: datetime.fromtimestamp(0)
    )
    access_count: int = 0
    importance_score: float = 0.0
    source_session_id: str = ""
    tags: list[str] = field(default_factory=list)
    tier: Tier = "short_term"
    # ``cold_since`` is set when an item is demoted from long_term to
    # cold storage by consolidation (Phase 2). It is the anchor for
    # the cold grace period — after ``cold_grace_period_seconds`` has
    # elapsed, the item is deleted (and a ForgetLogEntry is written).
    # ``None`` means the item has never been cold.
    cold_since: datetime | None = None

    def __post_init__(self) -> None:
        if self.tier not in _ALLOWED_TIERS:
            raise ValueError(
                f"invalid tier {self.tier!r}; must be one of {_ALLOWED_TIERS}"
            )
        if not 0.0 <= self.importance_score <= 1.0:
            raise ValueError(
                f"importance_score must be in [0.0, 1.0]; got {self.importance_score}"
            )

    def __repr__(self) -> str:
        head = self.embedding[:_REPR_EMBEDDING_HEAD]
        suffix = "" if len(self.embedding) <= _REPR_EMBEDDING_HEAD else ", ...]"
        embed_repr = "[" + ", ".join(f"{x:.3f}" for x in head) + suffix
        return (
            "MemoryItem("
            f"id={self.id!r}, "
            f"tier={self.tier!r}, "
            f"score={self.importance_score:.3f}, "
            f"access_count={self.access_count}, "
            f"cold_since={self.cold_since!r}, "
            f"embedding={embed_repr}"
            ")"
        )

    def with_updates(self, **changes) -> "MemoryItem":
        """Return a copy with the given fields replaced.

        Convenience wrapper around ``dataclasses.replace`` so callers do
        not need to import ``dataclasses`` themselves. Validation still
        runs on the new instance.
        """
        return replace(self, **changes)
