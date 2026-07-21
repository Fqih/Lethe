"""Tests for FIFOPolicy."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


from lethe.memory_item import MemoryItem
from lethe.retention.fifo import FIFOPolicy


def _item(
    id_: str,
    created_at: datetime,
    *,
    last_accessed_at: datetime | None = None,
    importance_score: float = 0.5,
) -> MemoryItem:
    la = last_accessed_at or created_at
    return MemoryItem(
        id=id_,
        content="x",
        embedding=[0.0],
        created_at=created_at,
        last_accessed_at=la,
        access_count=0,
        importance_score=importance_score,
        source_session_id="s",
    )


# ---------- Hooks ----------


def test_on_capture_is_noop():
    FIFOPolicy().on_capture(
        _item("a", datetime.now(timezone.utc)), datetime.now(timezone.utc)
    )


def test_on_access_is_noop():
    FIFOPolicy().on_access(
        _item("a", datetime.now(timezone.utc)), datetime.now(timezone.utc)
    )


def test_score_returns_none():
    """FIFO has no continuous score — that's the design."""
    p = FIFOPolicy()
    assert (
        p.score(_item("a", datetime.now(timezone.utc)), datetime.now(timezone.utc))
        is None
    )


def test_policy_name_is_fifo():
    assert FIFOPolicy().name == "fifo"


# ---------- select_for_eviction ----------


def test_evicts_strictly_oldest_first():
    """Three items with known timestamps; capacity 2 → evict 1 oldest."""
    p = FIFOPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("newer", now - timedelta(days=1)),
        _item("older", now - timedelta(days=10)),
        _item("newest", now - timedelta(hours=1)),
    ]
    result = p.select_for_eviction(candidates, capacity=2, now=now)
    assert result == ["older"]


def test_evicts_in_chronological_order():
    """Five items, capacity 2 → evict the 3 oldest in order."""
    p = FIFOPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("c", now - timedelta(days=3)),
        _item("a", now - timedelta(days=5)),
        _item("e", now - timedelta(hours=1)),
        _item("b", now - timedelta(days=4)),
        _item("d", now - timedelta(days=2)),
    ]
    result = p.select_for_eviction(candidates, capacity=2, now=now)
    # Sorted by created_at ascending: a (5d), b (4d), c (3d), d (2d), e (1h)
    # Capacity 2 → evict a, b, c in that order
    assert result == ["a", "b", "c"]


def test_returns_empty_when_at_capacity():
    p = FIFOPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [_item("a", now - timedelta(days=i)) for i in range(3)]
    result = p.select_for_eviction(candidates, capacity=3, now=now)
    assert result == []


def test_returns_empty_when_under_capacity():
    p = FIFOPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [_item("a", now - timedelta(days=i)) for i in range(2)]
    result = p.select_for_eviction(candidates, capacity=10, now=now)
    assert result == []


def test_respects_capacity_invariant():
    """len(evicted) <= len(candidates) - capacity."""
    p = FIFOPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [_item(f"m{i}", now - timedelta(days=i)) for i in range(10)]
    for cap in range(11):
        result = p.select_for_eviction(candidates, capacity=cap, now=now)
        assert len(result) <= max(0, len(candidates) - cap)


def test_ties_broken_by_id_lexicographic():
    """Two items with identical created_at — order is deterministic."""
    p = FIFOPolicy()
    t = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("z", t),
        _item("a", t),
        _item("m", t),
    ]
    result = p.select_for_eviction(candidates, capacity=1, now=t)
    # Same created_at → evict by id ascending: a, m → keep z
    assert result == ["a", "m"]


def test_does_not_evict_more_than_needed():
    """Capacity equal to candidates size → empty."""
    p = FIFOPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [_item(f"m{i}", now) for i in range(5)]
    result = p.select_for_eviction(candidates, capacity=5, now=now)
    assert result == []


def test_empty_candidates_returns_empty():
    p = FIFOPolicy()
    result = p.select_for_eviction([], capacity=0, now=datetime.now(timezone.utc))
    assert result == []
