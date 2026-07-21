"""Tests for DecayConfig and the decay function (DESIGN.md §6).

Decay is a *pure* function: same inputs → same output, no side effects.
That is what makes the whole memory system testable without sleeping for
hours. The store calls these functions; the store never re-derives the
math itself.
"""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

import pytest

from lethe.decay import DecayConfig, decay_score, access_count_bonus
from lethe.memory_item import MemoryItem


# ---------- DecayConfig shape ----------


def test_decay_config_has_expected_fields():
    """All tunables from DESIGN.md §6 must live on DecayConfig.

    If a field is missing here, business logic will leak into the store —
    the whole point of putting these on DecayConfig is to keep them in
    one place. ``decay_lambda`` is a derived property (see
    ``test_lambda_derived_from_half_life``), not a stored field, so it
    is checked separately.
    """
    cfg = DecayConfig()
    expected = {
        "half_life_seconds",
        "access_count_bonus_scale",
        "access_count_bonus_max",
        "reinforcement_rate",
        "promote_threshold",
        "forget_threshold",
        "cold_grace_period_seconds",
        "w_recency",
        "w_source",
        "w_explicit",
    }
    assert expected.issubset(cfg.__dataclass_fields__.keys())
    # decay_lambda exists as an attribute even though it isn't a field
    assert hasattr(cfg, "decay_lambda")


def test_decay_config_defaults_are_sane():
    """Defaults should not be zero, NaN, or obviously broken."""
    cfg = DecayConfig()
    assert cfg.half_life_seconds > 0
    assert cfg.decay_lambda > 0
    assert 0.0 <= cfg.reinforcement_rate <= 1.0
    assert 0.0 < cfg.forget_threshold < cfg.promote_threshold <= 1.0
    assert cfg.cold_grace_period_seconds > 0
    # weights sum to something sane (we do not require exactly 1.0 —
    # they are weights of a weighted-sum, not a probability distribution)
    total = cfg.w_recency + cfg.w_source + cfg.w_explicit
    assert total > 0


def test_decay_config_is_frozen():
    """Config should be immutable so it cannot drift mid-session."""
    cfg = DecayConfig()
    with pytest.raises(FrozenInstanceError):
        cfg.half_life_seconds = 1.0  # type: ignore[misc]


def test_lambda_derived_from_half_life():
    """Decay rate must agree with the half-life. Mismatch = silent bug."""
    cfg = DecayConfig(half_life_seconds=100.0)
    assert math.isclose(cfg.decay_lambda, math.log(2) / 100.0, rel_tol=1e-9)


# ---------- access_count_bonus ----------


def test_access_count_bonus_zero_when_unused():
    assert access_count_bonus(0, DecayConfig()) == 1.0


def test_access_count_bonus_grows_with_accesses():
    cfg = DecayConfig(access_count_bonus_scale=0.1, access_count_bonus_max=1.0)
    assert access_count_bonus(1, cfg) > access_count_bonus(0, cfg)
    assert access_count_bonus(5, cfg) > access_count_bonus(1, cfg)


def test_access_count_bonus_caps_at_max():
    cfg = DecayConfig(access_count_bonus_scale=0.1, access_count_bonus_max=0.5)
    # bonus = 1 + min(scale * n, max)
    assert access_count_bonus(1000, cfg) == pytest.approx(1.5)


# ---------- decay_score ----------


def _item_at(t: datetime, *, score: float = 0.8, accesses: int = 0) -> MemoryItem:
    """A MemoryItem created at t with no accesses."""
    return MemoryItem(
        id="m",
        content="x",
        embedding=[0.0],
        created_at=t,
        last_accessed_at=t,
        access_count=accesses,
        importance_score=score,
        source_session_id="s",
    )


def test_decay_score_full_at_last_accessed_time():
    """At t = last_accessed, decay factor is 1.0 → score is preserved."""
    t = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    item = _item_at(t, score=0.8, accesses=0)
    cfg = DecayConfig()
    assert decay_score(item, now=t, config=cfg) == pytest.approx(0.8)


def test_decay_score_halves_after_one_half_life():
    """After one half-life, score should drop by ~50% (ignoring the access bonus)."""
    t = datetime(2026, 1, 1, tzinfo=timezone.utc)
    item = _item_at(t, score=1.0, accesses=0)
    cfg = DecayConfig(half_life_seconds=3600.0)
    later = t + timedelta(hours=1)
    assert decay_score(item, now=later, config=cfg) == pytest.approx(0.5, rel=1e-6)


def test_decay_score_grows_with_access_count():
    """Each access adds a multiplicative bonus (within cap)."""
    t = datetime(2026, 1, 1, tzinfo=timezone.utc)
    cfg = DecayConfig()
    later = t + timedelta(seconds=10)  # small but non-zero elapsed
    base = decay_score(_item_at(t, score=1.0, accesses=0), now=later, config=cfg)
    used = decay_score(_item_at(t, score=1.0, accesses=5), now=later, config=cfg)
    assert used > base


def test_decay_score_decreases_monotonically_in_time():
    """Older items should always decay more than newer ones."""
    t = datetime(2026, 1, 1, tzinfo=timezone.utc)
    item = _item_at(t, score=1.0, accesses=0)
    cfg = DecayConfig()
    scores = [
        decay_score(item, now=t + timedelta(seconds=s), config=cfg)
        for s in (0, 100, 1_000, 10_000, 100_000)
    ]
    assert scores == sorted(scores, reverse=True)


def test_decay_score_floors_at_zero():
    """Score cannot go negative — exponential decay is positive but score
    is bounded below by 0."""
    t = datetime(2026, 1, 1, tzinfo=timezone.utc)
    item = _item_at(t, score=0.0, accesses=0)
    cfg = DecayConfig()
    later = t + timedelta(days=365)
    assert decay_score(item, now=later, config=cfg) == 0.0


def test_decay_score_caps_bonus_at_max():
    """Even very-accessed items shouldn't exceed the bonus cap."""
    t = datetime(2026, 1, 1, tzinfo=timezone.utc)
    cfg = DecayConfig(access_count_bonus_scale=0.1, access_count_bonus_max=0.5)
    item = _item_at(t, score=1.0, accesses=10_000)
    later = t + timedelta(seconds=10)
    # bonus is capped at 1 + 0.5 = 1.5, decay factor is ~1.0 (small Δt)
    assert decay_score(item, now=later, config=cfg) == pytest.approx(1.5, rel=1e-3)
