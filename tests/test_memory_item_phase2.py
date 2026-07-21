"""Phase 2 tests for the MemoryItem dataclass extensions.

These are additive — they cover the new ``cold_since`` field without
breaking Phase 1 behavior. Kept in a separate file so a regression in
either phase is easy to localize.
"""

from __future__ import annotations

from datetime import datetime, timezone

from lethe.memory_item import MemoryItem


def _base(**overrides) -> MemoryItem:
    base = dict(
        id="m1",
        content="x",
        embedding=[0.0],
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        last_accessed_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        access_count=0,
        importance_score=0.5,
        source_session_id="s",
        tags=[],
        tier="short_term",
    )
    base.update(overrides)
    return MemoryItem(**base)


def test_cold_since_defaults_to_none():
    """A fresh item has never been cold, so cold_since is None."""
    item = _base()
    assert item.cold_since is None


def test_cold_since_can_be_set():
    t = datetime(2026, 1, 2, tzinfo=timezone.utc)
    item = _base(cold_since=t)
    assert item.cold_since == t


def test_phase1_field_order_unchanged():
    """Adding cold_since at the end preserves Phase 1 positional ordering.

    Other modules construct MemoryItem positionally in a few places; we
    want this change to be purely additive.
    """
    expected_fields = [
        "id",
        "content",
        "embedding",
        "created_at",
        "last_accessed_at",
        "access_count",
        "importance_score",
        "source_session_id",
        "tags",
        "tier",
        "cold_since",
    ]
    actual = [f.name for f in MemoryItem.__dataclass_fields__.values()]
    assert actual == expected_fields
