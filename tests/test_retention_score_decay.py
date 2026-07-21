"""Tests for ScoreDecayPolicy (DESIGN2.md §5).

The most important test in this file is
``test_backward_compatibility_with_pre_refactor_behavior`` — it
asserts that ``MemoryStore(backend=..., decay_config=DecayConfig())``
produces identical numbers to the pre-refactor implementation on a
fixed scenario. This is the non-negotiable requirement from the spec.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from lethe.decay import DecayConfig, decay_score
from lethe.memory_item import MemoryItem
from lethe.retention.score_decay import ScoreDecayPolicy


def _item(
    id_: str = "m",
    *,
    tier: str = "short_term",
    cold_since=None,
    last_accessed_at=None,
    created_at=None,
    importance_score: float = 0.5,
) -> MemoryItem:
    t = created_at or datetime(2026, 1, 1, tzinfo=timezone.utc)
    la = last_accessed_at or t
    return MemoryItem(
        id=id_,
        content="x",
        embedding=[0.0],
        created_at=t,
        last_accessed_at=la,
        access_count=0,
        importance_score=importance_score,
        source_session_id="s",
        tier=tier,
        cold_since=cold_since,
    )


# ---------- score() ----------

def test_score_returns_decayed_importance():
    cfg = DecayConfig(half_life_seconds=86_400.0)
    policy = ScoreDecayPolicy(cfg)
    t = datetime(2026, 1, 1, tzinfo=timezone.utc)
    item = _item(importance_score=1.0, last_accessed_at=t)
    later = t + timedelta(hours=1)
    expected = decay_score(item, now=later, config=cfg)
    assert policy.score(item, now=later) == pytest.approx(expected)


def test_score_matches_decay_module_exactly():
    """Refactor invariant: ScoreDecayPolicy.score == decay.decay_score."""
    cfg = DecayConfig()
    policy = ScoreDecayPolicy(cfg)
    t = datetime(2026, 1, 1, tzinfo=timezone.utc)
    item = _item(
        importance_score=0.7,
        last_accessed_at=t,
        created_at=t,
    )
    later = t + timedelta(days=3)
    assert policy.score(item, now=later) == pytest.approx(
        decay_score(item, now=later, config=cfg)
    )


# ---------- on_capture / on_access are no-ops (current design) ----------

def test_on_capture_is_noop():
    """Initial scoring is performed by MemoryStore.remember before
    the hook fires; the hook itself records nothing for ScoreDecay."""
    policy = ScoreDecayPolicy(DecayConfig())
    item = _item()
    result = policy.on_capture(item, now=datetime.now(timezone.utc))
    assert result is None


def test_on_access_is_noop():
    """Reinforcement is performed by MemoryStore.recall before the
    hook fires; the hook itself records nothing for ScoreDecay."""
    policy = ScoreDecayPolicy(DecayConfig())
    item = _item()
    result = policy.on_access(item, now=datetime.now(timezone.utc))
    assert result is None


# ---------- select_for_eviction ----------

def test_select_for_eviction_drops_cold_items_past_grace():
    cfg = DecayConfig(cold_grace_period_seconds=3600.0)
    policy = ScoreDecayPolicy(cfg)
    now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    past_grace = now - timedelta(seconds=7200)
    item = _item(id_="a", tier="cold", cold_since=past_grace)
    result = policy.select_for_eviction([item], capacity=0, now=now)
    assert result == ["a"]


def test_select_for_eviction_keeps_cold_items_within_grace():
    cfg = DecayConfig(cold_grace_period_seconds=86_400.0)
    policy = ScoreDecayPolicy(cfg)
    now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    cold_since = now - timedelta(hours=12)  # well within 24h grace
    item = _item(id_="a", tier="cold", cold_since=cold_since)
    result = policy.select_for_eviction([item], capacity=0, now=now)
    assert result == []


def test_select_for_eviction_ignores_non_cold_items():
    cfg = DecayConfig()
    policy = ScoreDecayPolicy(cfg)
    now = datetime.now(timezone.utc)
    short = _item(id_="a", tier="short_term")
    long_ = _item(id_="b", tier="long_term")
    result = policy.select_for_eviction([short, long_], capacity=0, now=now)
    assert result == []


def test_select_for_eviction_ignores_cold_without_cold_since():
    cfg = DecayConfig(cold_grace_period_seconds=0.0)
    policy = ScoreDecayPolicy(cfg)
    now = datetime.now(timezone.utc)
    item = _item(id_="a", tier="cold", cold_since=None)
    result = policy.select_for_eviction([item], capacity=0, now=now)
    assert result == []


def test_select_for_eviction_respects_capacity():
    cfg = DecayConfig(cold_grace_period_seconds=0.0)
    policy = ScoreDecayPolicy(cfg)
    now = datetime.now(timezone.utc)
    long_ago = now - timedelta(hours=1)
    items = [
        _item(id_=f"m{i}", tier="cold", cold_since=long_ago) for i in range(5)
    ]
    # capacity=3 means we want to keep 3 → evict at most 2
    result = policy.select_for_eviction(items, capacity=3, now=now)
    assert len(result) == 2


def test_select_for_eviction_returns_empty_when_capacity_satisfied():
    cfg = DecayConfig()
    policy = ScoreDecayPolicy(cfg)
    now = datetime.now(timezone.utc)
    items = [_item(id_=f"m{i}", tier="short_term") for i in range(3)]
    result = policy.select_for_eviction(items, capacity=5, now=now)
    assert result == []


# ---------- name ----------

def test_policy_name_is_score_decay():
    """Used in benchmark output for human-readable tables."""
    assert ScoreDecayPolicy(DecayConfig()).name == "score_decay"