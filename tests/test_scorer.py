"""Tests for the Scorer (DESIGN.md §6).

The Scorer is the *math* of scoring. It does not know about the store,
the clock, or embeddings — those concerns live elsewhere. That separation
is what lets us change the scoring formula without touching the storage
layer (and vice versa).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from lethe.decay import DecayConfig
from lethe.memory_item import MemoryItem
from lethe.scorer import (
    initial_score,
    mark_important,
    reinforce,
    source_signal_for_tags,
)


# ---------- initial_score ----------


def test_initial_score_with_zero_components_is_zero():
    cfg = DecayConfig()
    assert initial_score(0.0, 0.0, 0.0, cfg) == 0.0


def test_initial_score_with_full_components_is_clamped_to_one():
    cfg = DecayConfig(w_recency=0.2, w_source=0.5, w_explicit=0.3)
    # All three components = 1.0 → weighted sum = 1.0 → no clamping needed
    assert initial_score(1.0, 1.0, 1.0, cfg) == pytest.approx(1.0)


def test_initial_score_clamps_above_one():
    """If weights happen to sum > 1.0 (which we allow), clamp at 1.0."""
    cfg = DecayConfig(w_recency=1.5, w_source=2.0, w_explicit=1.0)
    assert initial_score(1.0, 1.0, 1.0, cfg) == pytest.approx(1.0)


def test_initial_score_floors_at_zero():
    cfg = DecayConfig()
    # Negative inputs should be clamped, not silently propagated
    assert initial_score(-1.0, 0.5, 0.0, cfg) == pytest.approx(0.5 * cfg.w_source)


def test_initial_score_uses_config_weights():
    """Two configs with different weights must give different scores."""
    low = DecayConfig(w_recency=0.0, w_source=0.0, w_explicit=1.0)
    high = DecayConfig(w_recency=0.0, w_source=0.0, w_explicit=0.1)
    assert initial_score(0.0, 0.0, 1.0, low) > initial_score(0.0, 0.0, 1.0, high)


# ---------- mark_important ----------


def _item(score: float) -> MemoryItem:
    return MemoryItem(
        id="m",
        content="x",
        embedding=[0.0],
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        last_accessed_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        access_count=0,
        importance_score=score,
        source_session_id="s",
    )


def test_mark_important_adds_boost():
    cfg = DecayConfig()
    item = _item(score=0.3)
    updated = mark_important(item, boost=0.4, config=cfg)
    assert updated.importance_score == pytest.approx(0.7)


def test_mark_important_caps_at_one():
    cfg = DecayConfig()
    item = _item(score=0.9)
    updated = mark_important(item, boost=0.5, config=cfg)
    assert updated.importance_score == pytest.approx(1.0)


def test_mark_important_returns_new_item_not_mutate():
    """mark_important returns a new MemoryItem; the original is untouched."""
    cfg = DecayConfig()
    item = _item(score=0.3)
    _ = mark_important(item, boost=0.4, config=cfg)
    assert item.importance_score == 0.3


# ---------- reinforce (retrieval-time) ----------


def test_reinforce_uses_relevance_to_scale_bump():
    cfg = DecayConfig(reinforcement_rate=0.2)
    item = _item(score=0.5)
    bumped = reinforce(item, relevance=1.0, config=cfg)
    assert bumped.importance_score == pytest.approx(0.7)


def test_reinforce_zero_relevance_leaves_score():
    """A retrieved-but-irrelevant hit should not falsely boost score."""
    cfg = DecayConfig(reinforcement_rate=0.2)
    item = _item(score=0.5)
    bumped = reinforce(item, relevance=0.0, config=cfg)
    assert bumped.importance_score == pytest.approx(0.5)


def test_reinforce_increments_access_count():
    """Reinforcement is a feedback signal — every reinforcement is also
    an access and should bump ``access_count``."""
    cfg = DecayConfig()
    item = _item(score=0.5)
    bumped = reinforce(item, relevance=1.0, config=cfg)
    assert bumped.access_count == item.access_count + 1


def test_reinforce_caps_at_one():
    cfg = DecayConfig(reinforcement_rate=1.0)
    item = _item(score=0.95)
    bumped = reinforce(item, relevance=1.0, config=cfg)
    assert bumped.importance_score == pytest.approx(1.0)


def test_reinforce_returns_new_item():
    cfg = DecayConfig()
    item = _item(score=0.5)
    _ = reinforce(item, relevance=1.0, config=cfg)
    assert item.importance_score == 0.5


# ---------- source_signal_for_tags (heuristic) ----------


def test_source_signal_prefers_explicit_facts():
    """A memory tagged as 'fact' should outrank a free-form remark."""
    assert source_signal_for_tags(["fact"]) > source_signal_for_tags(["remark"])


def test_source_signal_default_is_neutral():
    """An item with no tags should get a neutral (mid-range) signal."""
    s = source_signal_for_tags([])
    assert 0.0 < s < 1.0


def test_source_signal_in_unit_interval():
    for tags in ([], ["fact"], ["remark"], ["preference"], ["fact", "preference"]):
        s = source_signal_for_tags(tags)
        assert 0.0 <= s <= 1.0
