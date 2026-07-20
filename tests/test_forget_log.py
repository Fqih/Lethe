"""Tests for the ForgetLog (DESIGN.md §7, Phase 2 deliverable).

The ForgetLog is the *audit trail* of deletions. Two invariants matter:

1. Every item that consolidation deletes produces exactly one entry
   (no missing entries, no duplicates).
2. Running consolidate() multiple times is idempotent: re-runs on a
   store where nothing has changed must not produce new entries.

These tests exercise the ForgetLog class directly first; later they
are reused at the MemoryStore level via the parametrized backend
fixture to prove the same invariants hold end-to-end.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from lethe.forget_log import ForgetLog, ForgetLogEntry, InMemoryForgetLog


def _entry(
    memory_id: str = "m1",
    score: float = 0.1,
    age: float = 100.0,
    reason: str = "cold_grace_period_expired",
) -> ForgetLogEntry:
    return ForgetLogEntry(
        memory_id=memory_id,
        content="x",
        importance_score=score,
        age_seconds=age,
        last_accessed_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        reason=reason,
        deleted_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )


def test_new_log_is_empty():
    log = InMemoryForgetLog()
    assert len(log) == 0
    assert log.entries() == []


def test_append_grows_log():
    log = InMemoryForgetLog()
    log.append(_entry(memory_id="a"))
    log.append(_entry(memory_id="b"))
    assert len(log) == 2


def test_entries_preserve_insertion_order():
    log = InMemoryForgetLog()
    log.append(_entry(memory_id="a"))
    log.append(_entry(memory_id="b"))
    log.append(_entry(memory_id="c"))
    ids = [e.memory_id for e in log.entries()]
    assert ids == ["a", "b", "c"]


def test_entries_limit_returns_most_recent():
    log = InMemoryForgetLog()
    for i in range(5):
        log.append(_entry(memory_id=f"m{i}"))
    last_two = log.entries(limit=2)
    assert [e.memory_id for e in last_two] == ["m3", "m4"]


def test_entries_limit_zero_returns_empty():
    log = InMemoryForgetLog()
    log.append(_entry())
    assert log.entries(limit=0) == []


def test_entries_with_no_limit_returns_all():
    log = InMemoryForgetLog()
    for _ in range(3):
        log.append(_entry())
    assert len(log.entries(limit=None)) == 3


def test_log_entry_carries_all_diagnostic_fields():
    """The user-facing guarantee: score, age, last-accessed, reason.

    Without these, the forget log isn't useful for debugging — and
    DESIGN.md §7 calls it out as the audit-trail that makes forgetting
    demonstrable rather than silent.
    """
    t = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
    last_access = datetime(2026, 1, 2, 11, 0, tzinfo=timezone.utc)
    e = ForgetLogEntry(
        memory_id="m",
        content="client's fiscal year ends in March",
        importance_score=0.05,
        age_seconds=86_400.0,
        last_accessed_at=last_access,
        reason="cold_grace_period_expired",
        deleted_at=t,
    )
    assert e.importance_score == 0.05
    assert e.age_seconds == 86_400.0
    assert e.last_accessed_at == last_access
    assert e.reason == "cold_grace_period_expired"
    assert e.deleted_at == t


def test_log_entry_is_frozen():
    """Entries are append-only records; mutating them would defeat the
    purpose of an audit log."""
    e = _entry()
    with pytest.raises(Exception):  # FrozenInstanceError on dataclass
        e.importance_score = 0.9  # type: ignore[misc]


def test_no_gaps_invariant_for_sequential_deletions():
    """For N deletions, exactly N entries exist with one entry per id."""
    log = InMemoryForgetLog()
    deleted_ids = [f"m{i}" for i in range(10)]
    for mid in deleted_ids:
        log.append(_entry(memory_id=mid))
    recorded_ids = [e.memory_id for e in log.entries()]
    assert sorted(recorded_ids) == sorted(deleted_ids)
    # No duplicates
    assert len(recorded_ids) == len(set(recorded_ids))


def test_idempotent_appending_same_id_does_not_merge():
    """The log doesn't dedupe by id; the *caller* is responsible for
    not re-appending. (Idempotency at the consolidation layer is a
    separate property tested elsewhere.)"""
    log = InMemoryForgetLog()
    log.append(_entry(memory_id="m"))
    log.append(_entry(memory_id="m"))
    assert len(log) == 2