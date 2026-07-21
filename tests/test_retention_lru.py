"""Tests for LRUPolicy.

Includes a "plain FIFO would pick differently" test that proves
LRU's distinction from FIFO actually matters.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


from lethe.memory_item import MemoryItem
from lethe.retention.fifo import FIFOPolicy
from lethe.retention.lru import LRUPolicy


def _item(
    id_: str,
    created_at: datetime,
    *,
    last_accessed_at: datetime | None = None,
) -> MemoryItem:
    la = last_accessed_at or created_at
    return MemoryItem(
        id=id_,
        content="x",
        embedding=[0.0],
        created_at=created_at,
        last_accessed_at=la,
        access_count=0,
        importance_score=0.5,
        source_session_id="s",
    )


# ---------- Hooks ----------


def test_on_capture_is_noop():
    LRUPolicy().on_capture(
        _item("a", datetime.now(timezone.utc)), datetime.now(timezone.utc)
    )


def test_on_access_is_noop():
    LRUPolicy().on_access(
        _item("a", datetime.now(timezone.utc)), datetime.now(timezone.utc)
    )


def test_score_returns_none():
    p = LRUPolicy()
    assert (
        p.score(_item("a", datetime.now(timezone.utc)), datetime.now(timezone.utc))
        is None
    )


def test_policy_name_is_lru():
    assert LRUPolicy().name == "lru"


# ---------- select_for_eviction ----------


def test_evicts_least_recently_accessed():
    """Three items, different last_accessed_at — LRU evicts the stalest."""
    p = LRUPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item(
            "hot", now - timedelta(days=1), last_accessed_at=now - timedelta(hours=1)
        ),
        _item(
            "cold", now - timedelta(days=2), last_accessed_at=now - timedelta(days=2)
        ),
        _item(
            "warm", now - timedelta(days=1), last_accessed_at=now - timedelta(hours=12)
        ),
    ]
    result = p.select_for_eviction(candidates, capacity=2, now=now)
    assert result == ["cold"]


def test_lru_picks_differently_from_fifo():
    """A scenario where FIFO and LRU must disagree on which item
    survives when forced to evict two of three.

    Setup:
      - "ancient":     created 100 days ago, never re-accessed
      - "old_recent":  created 50 days ago, accessed 1 hour ago
      - "fresh":       created 1 day ago, never re-accessed

    FIFO sorts by ``created_at`` → evicts ancient + old_recent
    (the two oldest captures), keeps fresh.

    LRU sorts by ``last_accessed_at`` → evicts ancient + fresh
    (the two stalest accesses), keeps old_recent.
    """
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item(
            "ancient",
            now - timedelta(days=100),
            last_accessed_at=now - timedelta(days=100),
        ),
        _item(
            "old_recent",
            now - timedelta(days=50),
            last_accessed_at=now - timedelta(hours=1),
        ),
        _item(
            "fresh", now - timedelta(days=1), last_accessed_at=now - timedelta(days=1)
        ),
    ]

    fifo = FIFOPolicy()
    fifo_keeps = sorted(
        c.id
        for c in candidates
        if c.id not in fifo.select_for_eviction(candidates, capacity=1, now=now)
    )

    lru = LRUPolicy()
    lru_keeps = sorted(
        c.id
        for c in candidates
        if c.id not in lru.select_for_eviction(candidates, capacity=1, now=now)
    )

    assert fifo_keeps == ["fresh"], f"FIFO should keep 'fresh', got {fifo_keeps}"
    assert lru_keeps == ["old_recent"], f"LRU should keep 'old_recent', got {lru_keeps}"
    # The whole point: the two policies disagree on what survives.
    assert fifo_keeps != lru_keeps


def test_returns_empty_at_capacity():
    p = LRUPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("a", now - timedelta(days=i), last_accessed_at=now - timedelta(hours=i))
        for i in range(3)
    ]
    assert p.select_for_eviction(candidates, capacity=3, now=now) == []


def test_returns_empty_under_capacity():
    p = LRUPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [_item(f"m{i}", now) for i in range(2)]
    assert p.select_for_eviction(candidates, capacity=10, now=now) == []


def test_respects_capacity_invariant():
    p = LRUPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item(
            f"m{i}",
            now - timedelta(days=i),
            last_accessed_at=now - timedelta(seconds=i),
        )
        for i in range(10)
    ]
    for cap in range(11):
        result = p.select_for_eviction(candidates, capacity=cap, now=now)
        assert len(result) <= max(0, len(candidates) - cap)


def test_ties_broken_by_created_at_then_id():
    """Two items with identical last_accessed_at — fall back to created_at."""
    p = LRUPolicy()
    t = datetime(2026, 1, 10, tzinfo=timezone.utc)
    earlier = t - timedelta(days=1)
    candidates = [
        _item("z", t, last_accessed_at=t),  # newer created
        _item("a", earlier, last_accessed_at=t),  # older created, same access
    ]
    # LRU order: a (older created_at first), then z
    # capacity=1 → evict 1 → evict a
    result = p.select_for_eviction(candidates, capacity=1, now=t)
    assert result == ["a"]


def test_empty_candidates_returns_empty():
    p = LRUPolicy()
    assert p.select_for_eviction([], capacity=0, now=datetime.now(timezone.utc)) == []
