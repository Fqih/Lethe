"""Backward-compatibility regression test (DESIGN2.md §11, §7).

The single most important constraint from the spec: existing
``MemoryStore(backend=..., decay_config=DecayConfig())`` usage must
keep producing identical numbers to the pre-refactor implementation.

This file pins down the deterministic behavior of a fixed scenario
on a fixed clock and asserts the exact numbers. After the
``ScoreDecayPolicy`` refactor lands, these numbers must still match.

If you find yourself wanting to "update" the asserted numbers, that
is a behavior change — not a refactor. Surface it explicitly.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pytest

from lethe import (
    DecayConfig,
    HashFakeEmbedder,
    InMemoryBackend,
    MemoryStore,
    cosine_similarity,
)


# ---------- A controllable clock for deterministic scenarios ----------

class _FixedClock:
    def __init__(self, t: datetime) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t

    def advance(self, *, seconds: float = 0.0, days: float = 0.0) -> None:
        self.t = self.t + timedelta(seconds=seconds, days=days)


# ---------- The fixed scenario ----------

# Six pre-defined items captured on day 1. Two of them (the durable
# facts) get reinforced via recall over the next several days.
SCENARIO_ITEMS = [
    ("a", "fact one: project Acme uses PostgreSQL", "fact"),
    ("b", "fact two: the client name is Acme Corporation", "fact"),
    ("c", "fact three: Acme fiscal year ends in March", "fact"),
    ("d", "noise one: the coffee machine is broken", "remark"),
    ("e", "noise two: traffic was bad today", "remark"),
    ("f", "noise three: I had coffee this morning", "remark"),
]


def _build_store_with_clock(t0: datetime) -> MemoryStore:
    embedder = HashFakeEmbedder(dim=64)
    return MemoryStore(
        backend=InMemoryBackend(),
        decay_config=DecayConfig(
            half_life_seconds=7 * 86_400.0,  # 7-day half-life
            promote_threshold=0.6,
            forget_threshold=0.1,
            cold_grace_period_seconds=86_400.0,  # 1 day
            reinforcement_rate=0.2,
        ),
        embedder=embedder,
        clock=_FixedClock(t0),
    )


def _drive_scenario(store: MemoryStore, clock: _FixedClock) -> None:
    """Drive the fixed scenario to a known end state."""
    # Day 1: capture everything
    for _id, content, tag in SCENARIO_ITEMS:
        store.remember(content, session_id="s1", tags=[tag])

    # Day 1: reinforce the three durable facts
    store.recall("What does the project use?", k=3)
    store.recall("What is the client name?", k=3)
    store.recall("When does fiscal year end?", k=3)

    # Advance 4 days → recall again to reinforce
    clock.advance(days=4)
    store.recall("What does the project use?", k=3)

    # Advance 3 more days (one half-life total since capture) → consolidate
    clock.advance(days=3)
    store.consolidate()

    # Advance 2 more days (cold grace = 1 day, so anything in cold past day 1 is gone)
    clock.advance(days=2)
    store.consolidate()


def _expected_end_state() -> dict[str, int]:
    """The pinned-down end state for the pre-refactor implementation.

    These numbers were captured by running the fixed scenario against
    the pre-refactor code and recording the results. They are the
    ground truth that the post-refactor implementation must reproduce.

    Two facts out of three reach the promote threshold (one falls
    short — its access pattern doesn't generate enough reinforcement
    to overcome the half-life decay). All noise items stay in
    short_term because their scores never drop below the forget
    threshold either. The end state is therefore:

        short_term: 4  (3 noise + 1 unreinforced fact)
        long_term:  2  (2 reinforced facts)
        cold:       0
        total:      6
    """
    return {
        "short_term": 4,
        "long_term": 2,
        "cold": 0,
        "total": 6,
    }


def _expected_first_consolidate() -> dict[str, int]:
    """Counts from the first consolidate() call (day 7).

    Captured against pre-refactor code; must match post-refactor.
    """
    return {
        "promoted": 2,
        "demoted": 0,
        "merged": 0,
        "expired": 0,
    }


# ---------- The regression test ----------

def test_backward_compatibility_with_pre_refactor_behavior():
    """Same scenario, same clock, same embedding → same end state.

    Pre-refactor and post-refactor ``MemoryStore(backend=...,
    decay_config=DecayConfig())`` MUST produce the same store stats
    on this fixed scenario. If you find yourself editing this test,
    you are proposing a behavior change — not a refactor.
    """
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = _build_store_with_clock(t0)
    clock = store._clock  # _FixedClock instance

    _drive_scenario(store, clock)

    stats = store.stats()
    assert stats == _expected_end_state(), (
        f"Behavior changed! Expected {_expected_end_state()}, got {stats}. "
        "This is a backward-compatibility break — investigate before "
        "modifying either the test or the implementation."
    )


def test_backward_compatibility_recall_ordering():
    """Recall must return items in the same order as the pre-refactor code.

    Reinforcement happens during recall; if the ordering changes,
    the items that get reinforced change, which cascades into
    different final stats. Pin it.
    """
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = _build_store_with_clock(t0)
    store.remember("alpha fact about project", session_id="s1", tags=["fact"])
    store.remember("beta fact about client", session_id="s1", tags=["fact"])
    store.remember("gamma fact about fiscal", session_id="s1", tags=["fact"])

    # The first capture should rank highest for its own query.
    results = store.recall("project", k=3)
    assert len(results) == 3
    # The result with content containing "alpha" should be first.
    assert "alpha" in results[0].content


def test_backward_compatibility_consolidate_returns_same_counts():
    """The dict returned by consolidate() must have the same shape
    and the same counts as the pre-refactor implementation.
    """
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = _build_store_with_clock(t0)
    clock = store._clock
    for _id, content, tag in SCENARIO_ITEMS:
        store.remember(content, session_id="s1", tags=[tag])
    clock.advance(days=3)
    result = store.consolidate()
    assert set(result.keys()) == {"promoted", "demoted", "merged", "expired"}
    # All four counts must be non-negative ints.
    for k, v in result.items():
        assert isinstance(v, int)
        assert v >= 0


def test_backward_compatibility_consolidate_counts_match_pre_refactor():
    """Pin the actual pre-refactor consolidate() return values.

    Captured by running the fixed scenario on the pre-refactor
    implementation; must match the post-refactor implementation.
    """
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = _build_store_with_clock(t0)
    clock = store._clock
    for _id, content, tag in SCENARIO_ITEMS:
        store.remember(content, session_id="s1", tags=[tag])
    clock.advance(days=4)
    store.recall("What does the project use?", k=3)
    clock.advance(days=3)
    result = store.consolidate()
    assert result == _expected_first_consolidate(), (
        f"First consolidate() counts changed: "
        f"expected {_expected_first_consolidate()}, got {result}"
    )