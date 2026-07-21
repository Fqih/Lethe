"""Tests for PinnedOverlay.

Includes the spec-required test: pinned memories are never returned
by the inner policy's eviction list (the overlay filters them out
before delegating).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


from lethe.memory_item import MemoryItem
from lethe.retention.fifo import FIFOPolicy
from lethe.retention.lfu import LFUPolicy
from lethe.retention.lru import LRUPolicy
from lethe.retention.pinned import PinnedOverlay
from lethe.retention.score_decay import ScoreDecayPolicy
from lethe.decay import DecayConfig
from lethe.retention.ttl import TTLPolicy


def _item(
    id_: str,
    *,
    created_at: datetime | None = None,
    last_accessed_at: datetime | None = None,
    access_count: int = 0,
    tier: str = "short_term",
    tags: tuple[str, ...] = (),
) -> MemoryItem:
    t = created_at or datetime(2026, 1, 10, tzinfo=timezone.utc)
    la = last_accessed_at or t
    return MemoryItem(
        id=id_,
        content="x",
        embedding=[0.0],
        created_at=t,
        last_accessed_at=la,
        access_count=access_count,
        importance_score=0.5,
        source_session_id="s",
        tags=list(tags),
        tier=tier,
    )


# ---------- Construction ----------


def test_overlay_wraps_any_inner_policy():
    """Pinning is orthogonal to the base policy — work with all five."""
    for inner in (
        FIFOPolicy(),
        LRUPolicy(),
        LFUPolicy(),
        TTLPolicy(),
        ScoreDecayPolicy(DecayConfig()),
    ):
        overlay = PinnedOverlay(inner, is_pinned=lambda m: False)
        assert overlay.inner is inner


def test_policy_name_is_pinned():
    overlay = PinnedOverlay(FIFOPolicy(), is_pinned=lambda m: False)
    assert overlay.name == "pinned"


# ---------- Hooks forward to inner ----------


def test_on_capture_forwards_to_inner():
    """The inner policy's bookkeeping should still happen for pinned
    items — pinning is about eviction, not about observation."""
    captured = []

    class _SpyPolicy:
        name = "spy"

        def on_capture(self, memory, now):
            captured.append(memory.id)

        def on_access(self, memory, now):
            pass

        def score(self, memory, now):
            return None

        def select_for_eviction(self, candidates, capacity, now):
            return []

    overlay = PinnedOverlay(_SpyPolicy(), is_pinned=lambda m: True)
    overlay.on_capture(_item("a"), datetime.now(timezone.utc))
    assert captured == ["a"]


def test_on_access_forwards_to_inner():
    captured = []

    class _SpyPolicy:
        name = "spy"

        def on_capture(self, memory, now):
            pass

        def on_access(self, memory, now):
            captured.append(memory.id)

        def score(self, memory, now):
            return None

        def select_for_eviction(self, candidates, capacity, now):
            return []

    overlay = PinnedOverlay(_SpyPolicy(), is_pinned=lambda m: False)
    overlay.on_access(_item("a"), datetime.now(timezone.utc))
    assert captured == ["a"]


def test_score_forwards_to_inner():
    """score() must return whatever the inner returns (including None)."""
    overlay = PinnedOverlay(FIFOPolicy(), is_pinned=lambda m: False)
    assert overlay.score(_item("a"), datetime.now(timezone.utc)) is None

    decay_overlay = PinnedOverlay(
        ScoreDecayPolicy(DecayConfig()),
        is_pinned=lambda m: False,
    )
    item = _item("a")
    assert decay_overlay.score(item, datetime.now(timezone.utc)) is not None


# ---------- select_for_eviction: pinned items never returned ----------


def test_pinned_items_never_in_eviction_list_fifo():
    """The spec-required test: pinned memories are never returned
    by the inner policy's eviction list."""
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("ancient", created_at=now - timedelta(days=10)),
        _item("pinned", created_at=now - timedelta(days=20)),  # older, pinned
        _item("recent", created_at=now - timedelta(days=1)),
    ]
    overlay = PinnedOverlay(
        FIFOPolicy(),
        is_pinned=lambda m: m.id == "pinned",
    )
    evicted = overlay.select_for_eviction(candidates, capacity=1, now=now)
    # The pinned id never appears in the eviction list.
    assert "pinned" not in evicted
    # Capacity 1 with 1 pinned → adjusted capacity 0 → both unpinned
    # are evicted in FIFO order (oldest created_at first).
    assert evicted == ["ancient", "recent"]


def test_pinned_items_never_in_eviction_list_lru():
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("stale", last_accessed_at=now - timedelta(days=20)),
        _item("pinned", last_accessed_at=now - timedelta(days=30)),  # older
        _item("recent", last_accessed_at=now - timedelta(hours=1)),
    ]
    overlay = PinnedOverlay(
        LRUPolicy(),
        is_pinned=lambda m: m.id == "pinned",
    )
    evicted = overlay.select_for_eviction(candidates, capacity=1, now=now)
    assert "pinned" not in evicted
    # Both unpinned evicted in LRU order: stale (20d ago), recent (1h ago).
    assert evicted == ["stale", "recent"]


def test_pinned_items_never_in_eviction_list_lfu():
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("popular", access_count=100),
        _item("pinned", access_count=50),  # less popular, pinned
        _item("rare", access_count=1),
    ]
    overlay = PinnedOverlay(
        LFUPolicy(),
        is_pinned=lambda m: m.id == "pinned",
    )
    evicted = overlay.select_for_eviction(candidates, capacity=1, now=now)
    assert "pinned" not in evicted
    # Both unpinned evicted in LFU order: rare (1 access), popular (100).
    assert evicted == ["rare", "popular"]


def test_pinned_items_never_in_eviction_list_ttl():
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("expired_old", created_at=now - timedelta(days=10)),
        _item("pinned", created_at=now - timedelta(days=20)),  # past TTL, pinned
    ]
    overlay = PinnedOverlay(
        TTLPolicy(max_age_seconds=3600.0),
        is_pinned=lambda m: m.id == "pinned",
    )
    evicted = overlay.select_for_eviction(candidates, capacity=0, now=now)
    assert "pinned" not in evicted


def test_pinning_by_tag():
    """is_pinned is a free-form predicate — pinning by tag works."""
    overlay = PinnedOverlay(
        FIFOPolicy(),
        is_pinned=lambda m: "permanent" in m.tags,
    )
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("a", created_at=now - timedelta(days=10), tags=("permanent",)),
        _item("b", created_at=now - timedelta(days=5)),
    ]
    evicted = overlay.select_for_eviction(candidates, capacity=0, now=now)
    # Only b is evictable; a is pinned and survives.
    assert evicted == ["b"]


def test_overlay_capacity_unchanged_when_nothing_pinned():
    """If no items are pinned, the overlay must produce the same
    eviction list as the inner policy would."""
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [
        _item("ancient", created_at=now - timedelta(days=10)),
        _item("recent", created_at=now - timedelta(days=1)),
    ]
    inner = FIFOPolicy()
    overlay = PinnedOverlay(inner, is_pinned=lambda m: False)

    inner_result = inner.select_for_eviction(candidates, capacity=1, now=now)
    overlay_result = overlay.select_for_eviction(candidates, capacity=1, now=now)
    assert overlay_result == inner_result


def test_capacity_adjusted_for_pinned_count():
    """When items are pinned, the inner policy operates on a smaller
    candidate set and a smaller capacity. The total post-eviction size
    = pinned + unpinned kept = len(pinned) + adjusted_capacity."""
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [_item(f"m{i}", created_at=now - timedelta(days=i)) for i in range(5)]
    # Pin the two oldest by id (m3, m4) — they're the most overdue.
    overlay = PinnedOverlay(
        FIFOPolicy(),
        is_pinned=lambda m: m.id in {"m3", "m4"},
    )
    # Capacity 3 means: keep 3 in total. m3 and m4 are pinned.
    # The inner policy keeps at most 1 unpinned item.
    # FIFO sorts unpinned by created_at ascending: m2 (2d ago), m1 (1d), m0 (now)
    # Capacity after pinning = 3 - 2 = 1 → evict 2 unpinned: m2 and m1.
    # m0, m3, m4 survive.
    evicted = overlay.select_for_eviction(candidates, capacity=3, now=now)
    assert evicted == ["m2", "m1"]


def test_empty_candidates_returns_empty():
    overlay = PinnedOverlay(FIFOPolicy(), is_pinned=lambda m: False)
    assert (
        overlay.select_for_eviction([], capacity=0, now=datetime.now(timezone.utc))
        == []
    )


def test_all_pinned_returns_empty():
    """If everything is pinned, nothing is evicted."""
    overlay = PinnedOverlay(FIFOPolicy(), is_pinned=lambda m: True)
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    candidates = [_item(f"m{i}", created_at=now - timedelta(days=i)) for i in range(5)]
    assert overlay.select_for_eviction(candidates, capacity=0, now=now) == []
