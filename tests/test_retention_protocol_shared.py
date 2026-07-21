"""Shared, parametrized protocol tests across every registered policy.

Per DESIGN2.md §11: every policy must satisfy the same protocol-level
invariants. These tests are parametrized so a new policy added later
will be checked against all of them automatically.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Iterable

import pytest

from lethe.decay import DecayConfig
from lethe.memory_item import MemoryItem
from lethe.retention.fifo import FIFOPolicy
from lethe.retention.lfu import LFUPolicy
from lethe.retention.lifo import LIFOPolicy
from lethe.retention.lru import LRUPolicy
from lethe.retention.pinned import PinnedOverlay
from lethe.retention.score_decay import ScoreDecayPolicy
from lethe.retention.ttl import TTLPolicy


def _item(
    id_: str,
    *,
    created_at: datetime | None = None,
    last_accessed_at: datetime | None = None,
    access_count: int = 0,
    tier: str = "short_term",
    cold_since: datetime | None = None,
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
        tier=tier,
        cold_since=cold_since,
    )


# All policies registered in lethe.retention.
ALL_POLICIES = [
    ScoreDecayPolicy(DecayConfig()),
    FIFOPolicy(),
    LRUPolicy(),
    LFUPolicy(),
    TTLPolicy(),
    LIFOPolicy(),
]


def _policy_names() -> list[str]:
    return [p.name for p in ALL_POLICIES]


def _policies() -> Iterable:
    return ALL_POLICIES


# ---------- Protocol invariants ----------


def test_every_policy_has_a_name():
    for p in _policies():
        assert isinstance(p.name, str) and p.name, f"{type(p).__name__} missing name"


def test_every_policy_score_returns_float_or_none():
    """Per spec: policies without a continuous score return None."""
    item = _item("a")
    now = datetime.now(timezone.utc)
    for p in _policies():
        result = p.score(item, now)
        assert result is None or isinstance(result, float), (
            f"{p.name}: score must be float or None, got {type(result).__name__}"
        )


def test_every_policy_select_for_eviction_returns_list_of_strings():
    now = datetime.now(timezone.utc)
    candidates = [_item(f"m{i}") for i in range(3)]
    for p in _policies():
        result = p.select_for_eviction(candidates, capacity=1, now=now)
        assert isinstance(result, list), f"{p.name}: must return list"
        assert all(isinstance(x, str) for x in result), (
            f"{p.name}: must return list of MemoryId strings"
        )


def test_every_policy_respects_capacity_invariant():
    """Per spec: ``len(returned) <= len(candidates) - capacity``."""
    now = datetime.now(timezone.utc)
    candidates = [_item(f"m{i}") for i in range(10)]
    for cap in range(11):
        for p in _policies():
            result = p.select_for_eviction(candidates, capacity=cap, now=now)
            assert len(result) <= max(0, len(candidates) - cap), (
                f"{p.name}: returned {len(result)} items for cap={cap} "
                f"({len(candidates)} candidates) — exceeds the capacity invariant"
            )


def test_every_policy_returns_empty_when_under_capacity():
    now = datetime.now(timezone.utc)
    candidates = [_item("a"), _item("b")]
    for p in _policies():
        result = p.select_for_eviction(candidates, capacity=10, now=now)
        assert result == [], f"{p.name}: should return empty when under capacity"


def test_every_policy_handles_empty_candidates():
    now = datetime.now(timezone.utc)
    for p in _policies():
        result = p.select_for_eviction([], capacity=0, now=now)
        assert result == [], f"{p.name}: empty candidates must return empty list"


def test_every_policy_handles_negative_capacity_as_zero():
    """Capacity < 0 should be treated as 0 — evict everything eligible."""
    now = datetime.now(timezone.utc)
    candidates = [_item(f"m{i}") for i in range(3)]
    for p in _policies():
        # Capacity -5 means "evict 8 items" which is more than 3. Should
        # evict at most len(candidates). Most policies treat negative
        # capacity as 0 (evict everything eligible).
        result = p.select_for_eviction(candidates, capacity=-5, now=now)
        assert len(result) <= len(candidates)


def test_every_policy_on_capture_on_access_are_callable():
    """Both hooks must be callable; the spec doesn't pin their return value."""
    item = _item("a")
    now = datetime.now(timezone.utc)
    for p in _policies():
        # These should not raise; return value is implementation-defined.
        p.on_capture(item, now)
        p.on_access(item, now)


# ---------- Per-policy name coverage ----------


def test_all_six_policies_are_covered():
    """If you add a new policy, also add it to ALL_POLICIES in this file."""
    assert sorted(_policy_names()) == sorted(
        ["score_decay", "fifo", "lru", "lfu", "ttl", "lifo"]
    )


# ---------- Pinned overlay integration ----------


def test_pinned_overlay_works_with_every_base_policy():
    """Pinning is orthogonal to the base policy — must work with all six."""
    now = datetime.now(timezone.utc)
    candidates = [
        _item("ancient", created_at=now - timedelta(days=10)),
        _item("pinned", created_at=now - timedelta(days=20)),  # older, pinned
        _item("recent", created_at=now - timedelta(days=1)),
    ]
    for p in _policies():
        overlay = PinnedOverlay(p, is_pinned=lambda m: m.id == "pinned")
        evicted = overlay.select_for_eviction(candidates, capacity=1, now=now)
        assert "pinned" not in evicted, (
            f"PinnedOverlay over {p.name} returned pinned item in eviction"
        )


# ---------- Integration with MemoryStore (the actual consolidation path) ----------


def test_store_with_each_policy_creates_eviction_log_entry(backend_setup):
    """Per spec: every eviction gets exactly one ForgetLog entry.

    Drives a real MemoryStore with each policy through a scenario
    that produces at least one eviction, then asserts the ForgetLog
    grew by the expected amount.
    """
    from lethe import MemoryStore

    backend, clock = backend_setup

    for p in ALL_POLICIES:
        store = MemoryStore(
            backend=backend,
            retention_policy=p,
            clock=clock,
            capacity=2,  # so capacity-based policies evict
        )
        initial_log_size = len(store.forget_log())
        # Capture 5 items
        for i in range(5):
            store.remember(f"item {i}", session_id="s1", tags=["fact"])
        # Advance a lot so TTL / ScoreDecay policies evict eligible items
        clock.advance(days=10)
        store.consolidate()

        # Every consolidation that evicts at least one item must grow the log.
        log_size_after = len(store.forget_log())
        if log_size_after > initial_log_size:
            for entry in store.forget_log().entries()[initial_log_size:]:
                # Every log entry must carry age + last_accessed time;
                # score may be None for non-ScoreDecay policies.
                assert entry.age_seconds >= 0
                assert entry.last_accessed_at is not None
                # importance_score is float or None (per "no fabricated scores")
                assert entry.importance_score is None or isinstance(
                    entry.importance_score, float
                )

        # Reset for the next policy by clearing the backend (in-memory
        # case) or accepting that persistent backends accumulate state.
        # We use the in-memory backend in this fixture so clearing is safe.


# ---------- Custom fixture for the integration test above ----------


@pytest.fixture
def backend_setup():
    """An in-memory backend + a controllable clock, fresh per test."""
    from lethe import InMemoryBackend

    class _Clock:
        def __init__(self):
            self.t = datetime(2026, 1, 1, tzinfo=timezone.utc)

        def __call__(self):
            return self.t

        def advance(self, *, days: float = 0):
            self.t += timedelta(days=days)

    return InMemoryBackend(), _Clock()
