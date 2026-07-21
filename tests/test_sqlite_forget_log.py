"""Tests for SQLiteForgetLog.

The SQLite-backed log must satisfy the same ForgetLog contract as
InMemoryForgetLog, with the additional property of durability across
process restarts. We test both: a contract smoke test (mirroring
InMemoryForgetLog) and persistence-specific tests.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from lethe.forget_log import (
    ForgetLog,
    ForgetLogEntry,
    InMemoryForgetLog,
    SQLiteForgetLog,
)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "forget_log_test.db"


@pytest.fixture
def log(db_path: Path):
    log = SQLiteForgetLog(db_path)
    yield log
    log.close()


def _entry(
    memory_id: str = "m",
    *,
    score: float = 0.1,
    reason: str = "cold_grace_period_expired",
    merged_into_id: str | None = None,
    content: str = "x",
) -> ForgetLogEntry:
    return ForgetLogEntry(
        memory_id=memory_id,
        content=content,
        importance_score=score,
        age_seconds=100.0,
        last_accessed_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        reason=reason,
        deleted_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
        merged_into_id=merged_into_id,
    )


# ---------- contract shape ----------


def test_sqlite_log_is_a_forget_log(log):
    """A SQLiteForgetLog must satisfy the ForgetLog ABC."""
    assert isinstance(log, ForgetLog)


def test_sqlite_log_matches_in_memory_shape(log):
    """Same surface area as InMemoryForgetLog. If this drifts, downstream
    code (e.g. ``MemoryStore.consolidate``) breaks."""
    in_mem = InMemoryForgetLog()
    in_mem.append(_entry(memory_id="x"))
    log.append(_entry(memory_id="x"))

    # Both should produce the same shape of output for the same input.
    in_mem_entry = in_mem.entries()[0]
    sqlite_entry = log.entries()[0]
    assert in_mem_entry.memory_id == sqlite_entry.memory_id
    assert in_mem_entry.importance_score == sqlite_entry.importance_score
    assert in_mem_entry.reason == sqlite_entry.reason
    assert in_mem_entry.last_accessed_at == sqlite_entry.last_accessed_at
    assert in_mem_entry.deleted_at == sqlite_entry.deleted_at


# ---------- basic operations ----------


def test_empty_log_is_empty(log):
    assert len(log) == 0
    assert log.entries() == []


def test_append_and_read_back(log):
    log.append(_entry(memory_id="a"))
    log.append(_entry(memory_id="b"))
    log.append(_entry(memory_id="c"))
    ids = [e.memory_id for e in log.entries()]
    assert ids == ["a", "b", "c"]
    assert len(log) == 3


def test_limit_returns_most_recent_in_insertion_order(log):
    for i in range(5):
        log.append(_entry(memory_id=f"m{i}"))
    last_two = log.entries(limit=2)
    assert [e.memory_id for e in last_two] == ["m3", "m4"]


def test_merged_into_id_roundtrips_when_set(log):
    log.append(_entry(memory_id="loser", merged_into_id="winner"))
    e = log.entries()[0]
    assert e.merged_into_id == "winner"


def test_merged_into_id_roundtrips_when_none(log):
    log.append(_entry(memory_id="loser", merged_into_id=None))
    e = log.entries()[0]
    assert e.merged_into_id is None


def test_all_required_fields_roundtrip(log):
    """The user-visible guarantee: score, age, last-accessed, reason."""
    last_access = datetime(2026, 1, 2, 11, 0, tzinfo=timezone.utc)
    deleted_at = datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc)
    e = ForgetLogEntry(
        memory_id="m",
        content="the client's fiscal year ends in March",
        importance_score=0.05,
        age_seconds=86_400.0,
        last_accessed_at=last_access,
        reason="cold_grace_period_expired",
        deleted_at=deleted_at,
    )
    log.append(e)
    e2 = log.entries()[0]
    assert e2.importance_score == 0.05
    assert e2.age_seconds == 86_400.0
    assert e2.last_accessed_at == last_access
    assert e2.reason == "cold_grace_period_expired"
    assert e2.deleted_at == deleted_at
    assert e2.content == "the client's fiscal year ends in March"


def test_datetimes_with_different_timezones_roundtrip(log):
    """A tz-aware datetime must round-trip with its timezone preserved."""
    tz_a = timezone(timedelta(hours=5, minutes=30))  # India
    last_access = datetime(2026, 1, 2, 11, 0, tzinfo=tz_a)
    e = _entry(memory_id="m", merged_into_id=None)
    e = ForgetLogEntry(
        memory_id=e.memory_id,
        content=e.content,
        importance_score=e.importance_score,
        age_seconds=e.age_seconds,
        last_accessed_at=last_access,
        reason=e.reason,
        deleted_at=e.deleted_at,
        merged_into_id=e.merged_into_id,
    )
    log.append(e)
    e2 = log.entries()[0]
    assert e2.last_accessed_at == last_access
    assert e2.last_accessed_at.tzinfo == tz_a


# ---------- persistence (the headline reason this class exists) ----------


def test_data_persists_across_instances(db_path):
    """The whole point of SQLite vs in-memory: durable across restarts."""
    l1 = SQLiteForgetLog(db_path)
    l1.append(_entry(memory_id="a", score=0.42))
    l1.append(_entry(memory_id="b", reason="merged_into_another_memory"))
    l1.close()

    l2 = SQLiteForgetLog(db_path)
    try:
        assert len(l2) == 2
        entries = l2.entries()
        assert entries[0].memory_id == "a"
        assert entries[0].importance_score == pytest.approx(0.42)
        assert entries[1].memory_id == "b"
        assert entries[1].reason == "merged_into_another_memory"
    finally:
        l2.close()


def test_creates_schema_on_construction(db_path):
    """An empty file (or non-existent path) should work — schema created on open."""
    log = SQLiteForgetLog(db_path)
    try:
        assert log.entries() == []
    finally:
        log.close()


def test_appends_after_reload_continue_from_existing_count(db_path):
    """Re-opening and appending must extend the existing log, not replace it."""
    l1 = SQLiteForgetLog(db_path)
    l1.append(_entry(memory_id="a"))
    l1.close()

    l2 = SQLiteForgetLog(db_path)
    try:
        l2.append(_entry(memory_id="b"))
        l2.append(_entry(memory_id="c"))
        assert len(l2) == 3
        assert [e.memory_id for e in l2.entries()] == ["a", "b", "c"]
    finally:
        l2.close()


# ---------- integration with MemoryStore ----------


def test_memory_store_persists_log_through_sqlite_log(tmp_path):
    """End-to-end: MemoryStore uses SQLiteForgetLog, log survives restart."""
    from lethe.backends.in_memory import InMemoryBackend
    from lethe.decay import DecayConfig
    from lethe.store import MemoryStore

    cfg = DecayConfig(
        promote_threshold=0.0,
        forget_threshold=0.99,
        cold_grace_period_seconds=60.0,
    )
    log_path = tmp_path / "store_forget.db"

    # Phase 1: create store, capture an item, run consolidation, expire it
    log1 = SQLiteForgetLog(log_path)
    store = MemoryStore(
        backend=InMemoryBackend(),
        decay_config=cfg,
        forget_log=log1,
    )

    class FakeClock:
        def __init__(self):
            self.t = datetime(2026, 1, 1, tzinfo=timezone.utc)

        def __call__(self):
            return self.t

        def advance(self, *, seconds: float = 0):
            self.t += timedelta(seconds=seconds)

    clock = FakeClock()
    store._clock = clock

    store.remember("durable fact", session_id="s", tags=["fact"])
    store.consolidate()  # promote
    store.consolidate()  # demote
    clock.advance(seconds=120)
    store.consolidate()  # expire

    assert len(log1) == 1
    log1.close()

    # Phase 2: re-open the same log, verify the entry is still there
    log2 = SQLiteForgetLog(log_path)
    try:
        assert len(log2) == 1
        e = log2.entries()[0]
        assert e.reason == "cold_grace_period_expired"
        assert e.content == "durable fact"
    finally:
        log2.close()
