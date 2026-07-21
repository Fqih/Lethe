"""Tests for LIFOPolicy.

LIFO is included as the outlier/niche case per the spec. Tests
verify the eviction order is correctly newest-first; the README
explains why you probably don't want this for real workloads.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


from lethe.memory_item import MemoryItem
from lethe.retention.fifo import FIFOPolicy
from lethe.retention.lifo import LIFOPolicy


def _item(
    id_: str,
    created_at: datetime,
) -> MemoryItem:
    return MemoryItem(
        id=id_,
        content="x",
        embedding=[0.0],
        created_at=created_at,
        last_accessed_at=created_at,
        access_count=0,
        importance_score=0.5,
        source_session_id="s",
    )


def test_policy_name_is_lifo():
    assert LIFOPolicy().name == "lifo"


def test_score_returns_none():
    p = LIFOPolicy()
    assert (
        p.score(_item("a", datetime.now(timezone.utc)), datetime.now(timezone.utc))
        is None
    )


def test_on_capture_is_noop():
    LIFOPolicy().on_capture(
        _item("a", datetime.now(timezone.utc)), datetime.now(timezone.utc)
    )


def test_on_access_is_noop():
    LIFOPolicy().on_access(
        _item("a", datetime.now(timezone.utc)), datetime.now(timezone.utc)
    )


def test_evicts_strictly_newest_first():
    """Opposite of FIFO. Newest captured item is the first to go."""
    p = LIFOPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("older", now - timedelta(days=10)),
        _item("newer", now - timedelta(days=1)),
        _item("newest", now - timedelta(hours=1)),
    ]
    # Capacity 2 → evict 1 newest.
    result = p.select_for_eviction(candidates, capacity=2, now=now)
    assert result == ["newest"]


def test_evicts_in_reverse_chronological_order():
    p = LIFOPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("c", now - timedelta(days=3)),
        _item("a", now - timedelta(days=5)),
        _item("e", now - timedelta(hours=1)),
        _item("b", now - timedelta(days=4)),
        _item("d", now - timedelta(days=2)),
    ]
    result = p.select_for_eviction(candidates, capacity=2, now=now)
    # Reverse chronological: e, d, c, b, a. Evict 3 newest: e, d, c.
    assert result == ["e", "d", "c"]


def test_lifo_disagrees_with_fifo():
    """Sanity check that LIFO really is the opposite of FIFO."""
    p = LIFOPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("ancient", now - timedelta(days=10)),
        _item("recent", now - timedelta(days=1)),
    ]
    fifo = FIFOPolicy()
    fifo_result = fifo.select_for_eviction(candidates, capacity=1, now=now)
    lifo_result = p.select_for_eviction(candidates, capacity=1, now=now)
    # FIFO evicts the oldest; LIFO evicts the newest.
    assert fifo_result == ["ancient"]
    assert lifo_result == ["recent"]
    assert fifo_result != lifo_result


def test_returns_empty_at_capacity():
    p = LIFOPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [_item(f"m{i}", now - timedelta(days=i)) for i in range(3)]
    assert p.select_for_eviction(candidates, capacity=3, now=now) == []


def test_returns_empty_under_capacity():
    p = LIFOPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [_item(f"m{i}", now) for i in range(2)]
    assert p.select_for_eviction(candidates, capacity=10, now=now) == []


def test_respects_capacity_invariant():
    p = LIFOPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [_item(f"m{i}", now - timedelta(days=i)) for i in range(10)]
    for cap in range(11):
        result = p.select_for_eviction(candidates, capacity=cap, now=now)
        assert len(result) <= max(0, len(candidates) - cap)


def test_ties_broken_by_id_descending():
    """Same created_at → reverse-id order (mirror of FIFO)."""
    p = LIFOPolicy()
    t = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("a", t),
        _item("z", t),
        _item("m", t),
    ]
    result = p.select_for_eviction(candidates, capacity=1, now=t)
    # Reverse order: z, m → keep a
    assert result == ["z", "m"]


def test_empty_candidates_returns_empty():
    p = LIFOPolicy()
    assert p.select_for_eviction([], capacity=0, now=datetime.now(timezone.utc)) == []
