"""Tests for LFUPolicy.

Includes a "plain FIFO would pick differently" test that proves
LFU's distinction from FIFO actually matters.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from lethe.memory_item import MemoryItem
from lethe.retention.fifo import FIFOPolicy
from lethe.retention.lfu import LFUPolicy


def _item(
    id_: str,
    *,
    access_count: int = 0,
    created_at: datetime | None = None,
) -> MemoryItem:
    t = created_at or datetime(2026, 1, 10, tzinfo=timezone.utc)
    return MemoryItem(
        id=id_,
        content="x",
        embedding=[0.0],
        created_at=t,
        last_accessed_at=t,
        access_count=access_count,
        importance_score=0.5,
        source_session_id="s",
    )


# ---------- Hooks ----------

def test_on_capture_is_noop():
    LFUPolicy().on_capture(_item("a"), datetime.now(timezone.utc))


def test_on_access_is_noop():
    LFUPolicy().on_access(_item("a"), datetime.now(timezone.utc))


def test_score_returns_none():
    p = LFUPolicy()
    assert p.score(_item("a"), datetime.now(timezone.utc)) is None


def test_policy_name_is_lfu():
    assert LFUPolicy().name == "lfu"


# ---------- select_for_eviction ----------

def test_evicts_least_frequently_accessed():
    """Three items with different access counts — LFU evicts the lowest."""
    p = LFUPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("hot", access_count=10),
        _item("cold", access_count=1),
        _item("warm", access_count=5),
    ]
    result = p.select_for_eviction(candidates, capacity=2, now=now)
    assert result == ["cold"]


def test_ties_broken_by_age_oldest_first():
    """Two items with same access count: oldest goes first."""
    p = LFUPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("newer", access_count=0, created_at=now - timedelta(days=1)),
        _item("older", access_count=0, created_at=now - timedelta(days=10)),
    ]
    result = p.select_for_eviction(candidates, capacity=1, now=now)
    assert result == ["older"]


def test_lfu_picks_differently_from_fifo():
    """A scenario where FIFO and LFU must disagree.

    - "ancient": 100 days old, accessed 10 times
    - "fresh":   1 day old, accessed 0 times
    - "old_popular": 50 days old, accessed 5 times

    FIFO (by created_at): ancient, old_popular, fresh
    LFU (by access_count): fresh (0), old_popular (5), ancient (10)

    Capacity 2 → FIFO keeps fresh, LFU keeps ancient. They disagree.
    """
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("ancient",      access_count=10, created_at=now - timedelta(days=100)),
        _item("fresh",        access_count=0,  created_at=now - timedelta(days=1)),
        _item("old_popular",  access_count=5,  created_at=now - timedelta(days=50)),
    ]
    fifo = FIFOPolicy()
    fifo_keeps = sorted(
        c.id for c in candidates
        if c.id not in fifo.select_for_eviction(candidates, capacity=1, now=now)
    )
    lfu = LFUPolicy()
    lfu_keeps = sorted(
        c.id for c in candidates
        if c.id not in lfu.select_for_eviction(candidates, capacity=1, now=now)
    )

    assert fifo_keeps == ["fresh"]
    assert lfu_keeps == ["ancient"]
    assert fifo_keeps != lfu_keeps


def test_returns_empty_at_capacity():
    p = LFUPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [_item(f"m{i}", access_count=i) for i in range(3)]
    assert p.select_for_eviction(candidates, capacity=3, now=now) == []


def test_returns_empty_under_capacity():
    p = LFUPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [_item(f"m{i}", access_count=i) for i in range(2)]
    assert p.select_for_eviction(candidates, capacity=10, now=now) == []


def test_respects_capacity_invariant():
    p = LFUPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [_item(f"m{i}", access_count=i) for i in range(10)]
    for cap in range(11):
        result = p.select_for_eviction(candidates, capacity=cap, now=now)
        assert len(result) <= max(0, len(candidates) - cap)


def test_zero_access_count_is_valid():
    """Newly captured items have access_count=0; LFU must handle this."""
    p = LFUPolicy()
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("a", access_count=0),
        _item("b", access_count=0),
    ]
    # Tie on access_count → oldest first. Same created_at → id ascending.
    result = p.select_for_eviction(candidates, capacity=1, now=now)
    assert result == ["a"]


def test_empty_candidates_returns_empty():
    p = LFUPolicy()
    assert p.select_for_eviction([], capacity=0, now=datetime.now(timezone.utc)) == []