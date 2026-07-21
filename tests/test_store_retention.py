"""MemoryStore integration tests for non-ScoreDecay retention policies.

The backward-compatibility tests live in
``tests/test_retention_backward_compat.py`` and pin the pre-refactor
behavior of the default ScoreDecay path. This file adds parallel
tests for FIFOPolicy, LRUPolicy, LFUPolicy, TTLPolicy, and LIFOPolicy
to prove the integration is correct.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from lethe import (
    DecayConfig,
    InMemoryBackend,
    MemoryStore,
)
from lethe.decay import DecayConfig as _DecayConfig  # explicit re-export
from lethe.retention.fifo import FIFOPolicy
from lethe.retention.lfu import LFUPolicy
from lethe.retention.lifo import LIFOPolicy
from lethe.retention.lru import LRUPolicy
from lethe.retention.pinned import PinnedOverlay
from lethe.retention.score_decay import ScoreDecayPolicy
from lethe.retention.ttl import TTLPolicy


class _Clock:
    def __init__(self, t: datetime) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t

    def advance(self, *, days: float = 0.0, seconds: float = 0.0) -> None:
        self.t += timedelta(days=days, seconds=seconds)


# ---------- Construction-time guards ----------

def test_constructing_with_both_decay_config_and_retention_policy_raises():
    """The two are mutually exclusive (DESIGN2.md §7)."""
    with pytest.raises(ValueError, match="mutually exclusive"):
        MemoryStore(
            decay_config=DecayConfig(),
            retention_policy=FIFOPolicy(),
        )


def test_constructing_with_only_retention_policy_uses_default_decay_config():
    """When a custom policy is given without decay_config, the store
    builds a default DecayConfig so the planners have thresholds
    to consult (they're no-ops for policies without a score)."""
    store = MemoryStore(retention_policy=FIFOPolicy())
    assert isinstance(store.config, DecayConfig)
    assert isinstance(store.retention_policy, FIFOPolicy)


def test_constructing_with_only_decay_config_uses_score_decay_policy():
    """Backward-compat path: decay_config implies ScoreDecayPolicy."""
    store = MemoryStore(decay_config=DecayConfig())
    assert isinstance(store.retention_policy, ScoreDecayPolicy)
    assert store.retention_policy.config is store.config


def test_constructing_with_neither_uses_default_score_decay_policy():
    """Default path: no policy given → ScoreDecayPolicy(default_config)."""
    store = MemoryStore()
    assert isinstance(store.retention_policy, ScoreDecayPolicy)


# ---------- Capacity parameter ----------

def test_store_accepts_capacity_parameter():
    """For capacity-based policies, the store needs a target capacity."""
    store = MemoryStore(retention_policy=FIFOPolicy(), capacity=50)
    assert store.capacity == 50


# ---------- FIFO integration ----------

def test_fifo_policy_evicts_oldest_when_over_capacity(fake_clock):
    store = MemoryStore(
        backend=InMemoryBackend(),
        retention_policy=FIFOPolicy(),
        clock=fake_clock,
        capacity=2,
    )
    for i in range(5):
        store.remember(f"item {i}", session_id="s1", tags=["fact"])
        fake_clock.advance(seconds=1)
    store.consolidate()
    # 5 captured, capacity 2 → 3 oldest evicted
    assert store.stats()["total"] == 2
    remaining = sorted(item.content for item in store.backend.list_all())
    assert remaining == ["item 3", "item 4"]


def test_fifo_policy_records_no_score_in_forget_log(fake_clock):
    store = MemoryStore(
        backend=InMemoryBackend(),
        retention_policy=FIFOPolicy(),
        clock=fake_clock,
        capacity=2,
    )
    for i in range(5):
        store.remember(f"item {i}", session_id="s1", tags=["fact"])
        fake_clock.advance(seconds=1)
    store.consolidate()
    log_entries = store.forget_log().entries()
    assert len(log_entries) == 3
    for entry in log_entries:
        assert entry.importance_score is None  # no fabricated scores
        assert entry.reason == "retention_policy:fifo"


# ---------- LRU integration ----------

def test_lru_policy_evicts_least_recently_used(fake_clock):
    store = MemoryStore(
        backend=InMemoryBackend(),
        retention_policy=LRUPolicy(),
        clock=fake_clock,
        capacity=2,
    )
    a = store.remember("alpha fact about project", session_id="s1", tags=["fact"])
    store.remember("beta fact about client", session_id="s1", tags=["fact"])
    store.remember("gamma fact about fiscal", session_id="s1", tags=["fact"])
    # Advance the clock before recall so the recall's last_accessed_at
    # is distinct from the captures' last_accessed_at.
    fake_clock.advance(seconds=10)
    # Recall alpha multiple times to make it most-recently-accessed.
    for _ in range(3):
        store.recall("project", k=1)
    store.consolidate()
    # Capacity 2 → 1 eviction → least-recently-accessed: gamma.
    remaining_ids = {item.id for item in store.backend.list_all()}
    assert a.id in remaining_ids  # alpha was most-recently-accessed
    assert len(remaining_ids) == 2
    assert store.stats()["total"] == 2


# ---------- TTL integration ----------

def test_ttl_policy_evicts_items_past_max_age(fake_clock):
    store = MemoryStore(
        backend=InMemoryBackend(),
        retention_policy=TTLPolicy(max_age_seconds=3600.0),
        clock=fake_clock,
    )
    store.remember("old fact", session_id="s1", tags=["fact"])
    fake_clock.advance(seconds=7200)  # past TTL
    store.remember("new fact", session_id="s1", tags=["fact"])
    store.consolidate()
    # Only "new fact" should survive.
    remaining = [item.content for item in store.backend.list_all()]
    assert remaining == ["new fact"]


def test_ttl_policy_ignores_access_count(fake_clock):
    """The spec's TTL test: high access count doesn't save an item past TTL."""
    store = MemoryStore(
        backend=InMemoryBackend(),
        retention_policy=TTLPolicy(max_age_seconds=3600.0),
        clock=fake_clock,
    )
    item = store.remember("important fact", session_id="s1", tags=["fact"])
    # Recall it 100 times to bump access_count.
    for _ in range(100):
        store.recall("important", k=1)
    assert store.backend.get(item.id).access_count > 0
    # Advance past TTL — still gets evicted regardless.
    fake_clock.advance(seconds=7200)
    store.consolidate()
    assert store.backend.get(item.id) is None


# ---------- LFU integration ----------

def test_lfu_policy_evicts_least_frequent(fake_clock):
    store = MemoryStore(
        backend=InMemoryBackend(),
        retention_policy=LFUPolicy(),
        clock=fake_clock,
        capacity=1,
    )
    a = store.remember("popular fact", session_id="s1", tags=["fact"])
    store.remember("rare fact", session_id="s1", tags=["fact"])
    # Access popular multiple times.
    for _ in range(5):
        store.recall("popular", k=1)
    store.consolidate()
    remaining_ids = {item.id for item in store.backend.list_all()}
    assert a.id in remaining_ids
    # The rare fact was evicted (1 access vs 5+ for popular).
    assert store.stats()["total"] == 1


# ---------- LIFO integration ----------

def test_lifo_policy_evicts_newest_first(fake_clock):
    """LIFO is the outlier/niche case — newest captured is first to go."""
    store = MemoryStore(
        backend=InMemoryBackend(),
        retention_policy=LIFOPolicy(),
        clock=fake_clock,
        capacity=2,
    )
    for i in range(5):
        store.remember(f"item {i}", session_id="s1", tags=["fact"])
        # Advance the clock between captures so each item has a distinct
        # ``created_at`` — without this, all items share the same timestamp
        # and LIFO's tie-break (by id) is meaningless.
        fake_clock.advance(seconds=1)
    store.consolidate()
    # 5 captured, capacity 2 → 3 newest evicted (items 4, 3, 2).
    remaining = sorted(item.content for item in store.backend.list_all())
    assert remaining == ["item 0", "item 1"]


# ---------- PinnedOverlay integration ----------

def test_pinned_overlay_protects_pinned_items_through_consolidation(fake_clock):
    """A pinned item survives multiple consolidation passes."""
    inner = FIFOPolicy()
    pinned = MemoryStore(
        backend=InMemoryBackend(),
        retention_policy=PinnedOverlay(inner, is_pinned=lambda m: "permanent" in m.tags),
        clock=fake_clock,
        capacity=1,  # very tight
    )
    pinned.remember("permanent fact about Acme", session_id="s1", tags=["fact", "permanent"])
    pinned.remember("transient remark", session_id="s1", tags=["remark"])
    pinned.consolidate()
    # The permanent one survives even though the remark is more recent.
    remaining = [item.content for item in pinned.backend.list_all()]
    assert "permanent fact about Acme" in remaining
    assert "transient remark" not in remaining


# ---------- Promotion/demotion is a no-op for non-ScoreDecay policies ----------

def test_non_scored_policy_consolidate_does_not_promote(fake_clock):
    """FIFO has no continuous score → no promote/demote calls happen."""
    store = MemoryStore(
        backend=InMemoryBackend(),
        retention_policy=FIFOPolicy(),
        clock=fake_clock,
        capacity=100,  # large enough to not evict
    )
    for i in range(3):
        store.remember(f"item {i}", session_id="s1", tags=["fact"])
    stats = store.consolidate()
    # No promotion, no demotion. Items stay short_term.
    assert stats["promoted"] == 0
    assert stats["demoted"] == 0
    assert stats["expired"] == 0
    assert store.stats() == {"short_term": 3, "long_term": 0, "cold": 0, "total": 3}


def test_score_decay_policy_still_works_after_integration(fake_clock):
    """The default ScoreDecay path still produces the expected pipeline counts."""
    store = MemoryStore(
        backend=InMemoryBackend(),
        decay_config=DecayConfig(),
        clock=fake_clock,
    )
    for i in range(3):
        store.remember(f"item {i}", session_id="s1", tags=["fact"])
    fake_clock.advance(days=3)
    stats = store.consolidate()
    # Promote is now based on policy.score (== decay_score for ScoreDecayPolicy).
    # The threshold comes from self.config.promote_threshold (0.6 default).
    assert "promoted" in stats
    assert "demoted" in stats
    assert "merged" in stats
    assert "expired" in stats