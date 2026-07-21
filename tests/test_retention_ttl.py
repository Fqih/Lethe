"""Tests for TTLPolicy.

Includes the spec's "evicts past max_age regardless of high access
count" test that proves TTL's distinction from frequency-based
policies.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from lethe.memory_item import MemoryItem
from lethe.retention.ttl import TTLPolicy


def _item(
    id_: str,
    created_at: datetime | None = None,
    *,
    access_count: int = 0,
) -> MemoryItem:
    t = created_at or datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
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


# ---------- Construction ----------


def test_default_max_age_is_one_day():
    p = TTLPolicy()
    assert p.max_age_seconds == 86_400.0


def test_max_age_must_be_non_negative():
    with pytest.raises(ValueError):
        TTLPolicy(max_age_seconds=-1)
    # Zero is allowed (immediate expiry — every item is past TTL).


def test_policy_name_is_ttl():
    assert TTLPolicy().name == "ttl"


# ---------- Hooks ----------


def test_on_capture_is_noop():
    TTLPolicy().on_capture(
        _item("a", datetime.now(timezone.utc)), datetime.now(timezone.utc)
    )


def test_on_access_is_noop():
    TTLPolicy().on_access(
        _item("a", datetime.now(timezone.utc)), datetime.now(timezone.utc)
    )


def test_score_returns_none():
    p = TTLPolicy()
    assert (
        p.score(_item("a", datetime.now(timezone.utc)), datetime.now(timezone.utc))
        is None
    )


# ---------- select_for_eviction ----------


def test_evicts_items_past_max_age_regardless_of_high_access_count():
    """Per spec: TTL evicts past max_age *regardless* of how many
    times the item was accessed. A 1000-access-count item past its
    TTL still gets evicted ahead of an unexpired 0-access item.
    """
    p = TTLPolicy(max_age_seconds=3600.0)  # 1 hour
    now = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
    candidates = [
        # Old but heavily-accessed — TTL still drops it
        _item("ancient_hot", created_at=now - timedelta(hours=2), access_count=1000),
        # Recent but never accessed — TTL keeps it
        _item("fresh_cold", created_at=now - timedelta(minutes=30), access_count=0),
    ]
    result = p.select_for_eviction(candidates, capacity=1, now=now)
    assert result == ["ancient_hot"]


def test_keeps_items_within_max_age():
    p = TTLPolicy(max_age_seconds=3600.0)
    now = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
    candidates = [
        _item("young", created_at=now - timedelta(minutes=30)),
        _item("recent", created_at=now - timedelta(minutes=5)),
    ]
    assert p.select_for_eviction(candidates, capacity=2, now=now) == []


def test_evicts_oldest_first_among_expired():
    """Multiple expired items → most overdue first."""
    p = TTLPolicy(max_age_seconds=3600.0)
    now = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
    candidates = [
        _item("younger_expired", created_at=now - timedelta(hours=2)),
        _item("oldest_expired", created_at=now - timedelta(days=2)),
        _item("middle_expired", created_at=now - timedelta(hours=12)),
    ]
    result = p.select_for_eviction(candidates, capacity=0, now=now)
    # Sort: oldest_expired (2d), middle_expired (12h), younger_expired (2h)
    assert result == ["oldest_expired", "middle_expired", "younger_expired"]


def test_respects_capacity_invariant():
    """Even if all candidates are expired, don't evict more than needed."""
    p = TTLPolicy(max_age_seconds=0.0)  # everything is expired
    now = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
    candidates = [
        _item(f"m{i}", created_at=now - timedelta(seconds=i)) for i in range(1, 11)
    ]
    for cap in range(11):
        result = p.select_for_eviction(candidates, capacity=cap, now=now)
        assert len(result) <= max(0, len(candidates) - cap)


def test_returns_empty_at_capacity():
    p = TTLPolicy(max_age_seconds=0.0)
    now = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
    candidates = [
        _item(f"m{i}", created_at=now - timedelta(seconds=i)) for i in range(3)
    ]
    assert p.select_for_eviction(candidates, capacity=3, now=now) == []


def test_returns_empty_under_capacity_with_no_expired_items():
    """Capacity > candidates but no items are past TTL → empty."""
    p = TTLPolicy(max_age_seconds=3600.0)
    now = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
    candidates = [
        _item(f"m{i}", created_at=now - timedelta(seconds=10)) for i in range(2)
    ]
    assert p.select_for_eviction(candidates, capacity=10, now=now) == []


def test_max_age_boundary_is_inclusive():
    """An item exactly at max_age (now - max_age = created_at) IS expired."""
    p = TTLPolicy(max_age_seconds=3600.0)
    t = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
    candidates = [_item("boundary", created_at=t - timedelta(seconds=3600))]
    result = p.select_for_eviction(candidates, capacity=0, now=t)
    assert result == ["boundary"]


def test_empty_candidates_returns_empty():
    p = TTLPolicy()
    assert p.select_for_eviction([], capacity=0, now=datetime.now(timezone.utc)) == []
