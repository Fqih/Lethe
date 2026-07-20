"""Cross-backend parametrized consolidation + forget-log tests.

Every test in this file uses the ``backend`` fixture from conftest.py,
which runs against *both* InMemoryBackend and SQLiteBackend. This is
the contract the Phase 2 acceptance criterion is built on: same
behavior regardless of which backend is in use.

The headline test is ``test_zero_gaps_invariant`` — it asserts the
property the user explicitly called out: every item that disappears
from the backend has exactly one matching ForgetLog entry, even when
consolidation runs many times in a row.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from lethe.decay import DecayConfig
from lethe.forget_log import REASON_COLD_EXPIRED, REASON_MERGED
from lethe.store import MemoryStore


# ---------- promotion ----------

def test_promotion_short_to_long(backend, fake_clock):
    cfg = DecayConfig(promote_threshold=0.5)
    store = MemoryStore(backend=backend, decay_config=cfg, clock=fake_clock)
    item = store.remember("client fiscal year ends March", session_id="s", tags=["fact"])

    store.consolidate()

    assert backend.get(item.id).tier == "long_term"


def test_promotion_leaves_low_score_short_term(backend, fake_clock):
    """A short-term item with a low decayed score stays short-term."""
    cfg = DecayConfig(promote_threshold=0.99)  # almost nothing promotes
    store = MemoryStore(backend=backend, decay_config=cfg, clock=fake_clock)
    item = store.remember("x", session_id="s", tags=["remark"])

    store.consolidate()

    assert backend.get(item.id).tier == "short_term"


# ---------- demotion ----------

def test_demotion_long_to_cold(backend, fake_clock):
    # Stage 1: promote-only config so the item lands in long_term and
    # stays. A single consolidate() with forget_threshold=0.99 would
    # *also* demote, so we can't test the transition in one pass.
    promote_only = DecayConfig(promote_threshold=0.0, forget_threshold=0.0)
    store = MemoryStore(backend=backend, decay_config=promote_only, clock=fake_clock)
    item = store.remember("x", session_id="s", tags=["fact"])
    store.consolidate()
    assert backend.get(item.id).tier == "long_term"

    # Stage 2: swap in a config with a very high forget_threshold.
    store.config = DecayConfig(promote_threshold=0.0, forget_threshold=0.99)
    stats = store.consolidate()
    refreshed = backend.get(item.id)
    assert refreshed.tier == "cold"
    assert refreshed.cold_since == fake_clock()
    assert stats["demoted"] == 1


def test_demotion_keeps_high_score_long_term(backend, fake_clock):
    cfg = DecayConfig(promote_threshold=0.0, forget_threshold=0.0)
    store = MemoryStore(backend=backend, decay_config=cfg, clock=fake_clock)
    item = store.remember("x", session_id="s", tags=["fact"])
    store.consolidate()
    assert backend.get(item.id).tier == "long_term"

    store.consolidate()  # second pass
    assert backend.get(item.id).tier == "long_term"


# ---------- cold expiry ----------

def test_cold_expired_after_grace_period(backend, fake_clock):
    cfg = DecayConfig(
        promote_threshold=0.0,
        forget_threshold=0.99,
        cold_grace_period_seconds=3600.0,
    )
    store = MemoryStore(backend=backend, decay_config=cfg, clock=fake_clock)
    item = store.remember("x", session_id="s", tags=["fact"])
    store.consolidate()  # promote
    store.consolidate()  # demote
    assert backend.get(item.id).tier == "cold"

    fake_clock.advance(seconds=3601)
    stats = store.consolidate()

    assert backend.get(item.id) is None
    assert stats["expired"] == 1
    assert len(store.forget_log()) == 1


def test_cold_kept_within_grace_period(backend, fake_clock):
    cfg = DecayConfig(
        promote_threshold=0.0,
        forget_threshold=0.99,
        cold_grace_period_seconds=3600.0,
    )
    store = MemoryStore(backend=backend, decay_config=cfg, clock=fake_clock)
    item = store.remember("x", session_id="s", tags=["fact"])
    store.consolidate()
    store.consolidate()
    assert backend.get(item.id).tier == "cold"

    # Only 30 minutes into grace — still cold.
    fake_clock.advance(seconds=1800)
    store.consolidate()
    assert backend.get(item.id) is not None
    assert backend.get(item.id).tier == "cold"
    assert len(store.forget_log()) == 0


# ---------- deduplication ----------

def test_dedup_collapses_near_duplicates(backend, fake_clock):
    cfg = DecayConfig(
        promote_threshold=0.0,
        forget_threshold=0.0,
        dedup_similarity_threshold=0.5,
    )
    store = MemoryStore(backend=backend, decay_config=cfg, clock=fake_clock)
    store.remember("client fiscal year ends March", session_id="s", tags=["fact"])
    store.remember("client fiscal year ends in March", session_id="s", tags=["fact"])

    store.consolidate()

    assert backend.count() == 1
    assert len(store.forget_log()) == 1


def test_dedup_keeps_dissimilar_items_separate(backend, fake_clock):
    cfg = DecayConfig(
        promote_threshold=0.0,
        forget_threshold=0.0,
        dedup_similarity_threshold=0.95,
    )
    store = MemoryStore(backend=backend, decay_config=cfg, clock=fake_clock)
    store.remember("client fiscal year ends March", session_id="s", tags=["fact"])
    store.remember("the weather in Tokyo is sunny today", session_id="s", tags=["remark"])

    store.consolidate()

    assert backend.count() == 2
    assert len(store.forget_log()) == 0


# ---------- forget log completeness (THE headline test) ----------

def test_zero_gaps_invariant(backend, fake_clock):
    """The user's explicit requirement.

    For every item that stops existing in the backend (across any number
    of consolidate() calls and any kind of lifecycle event), the
    ForgetLog contains exactly one matching entry.

    This test exercises the full lifecycle: promotions, demotions, cold
    expiries, AND merges. Re-running consolidate() multiple times must
    not produce duplicate or missing entries.
    """
    cfg = DecayConfig(
        promote_threshold=0.0,        # everything promotes
        forget_threshold=0.99,        # almost everything demotes eventually
        cold_grace_period_seconds=3600.0,
        dedup_similarity_threshold=0.5,
    )
    store = MemoryStore(backend=backend, decay_config=cfg, clock=fake_clock)

    # Capture an initial set: 5 durable facts (some near-duplicate pairs
    # to exercise dedup) + 2 short-term remarks.
    store.remember("client fiscal year ends March", session_id="s", tags=["fact"])
    store.remember("client fiscal year ends in March", session_id="s", tags=["fact"])
    store.remember("the project uses PostgreSQL database", session_id="s", tags=["fact"])
    store.remember("the project uses PostgreSQL DB", session_id="s", tags=["fact"])
    store.remember("client name is Acme Corporation", session_id="s", tags=["fact"])
    store.remember("it is raining today", session_id="s", tags=["remark"])
    store.remember("by the way the meeting moved to 3pm", session_id="s", tags=["remark"])

    initial_ids = {item.id for item in backend.list_all()}
    assert len(initial_ids) == 7

    # Run consolidate three times — the first pass does most of the work,
    # subsequent passes should be no-ops on a stable store (until time
    # advances).
    for _ in range(3):
        store.consolidate()

    # Advance past the cold grace period so all cold items expire.
    fake_clock.advance(seconds=7200)
    store.consolidate()
    store.consolidate()  # run twice — must NOT create duplicate log entries

    final_ids = {item.id for item in backend.list_all()}
    deleted_ids = initial_ids - final_ids

    # Build a map from id → list of log entries. Every deleted id should
    # appear exactly once. No surviving id should appear at all.
    by_id: dict[str, list] = {}
    for entry in store.forget_log().entries():
        by_id.setdefault(entry.memory_id, []).append(entry)

    # ---- The zero-gaps assertion ----
    for deleted_id in deleted_ids:
        entries = by_id.get(deleted_id, [])
        assert len(entries) == 1, (
            f"deleted id {deleted_id!r} has {len(entries)} log entries "
            f"(expected exactly 1). Reasons: {[e.reason for e in entries]}"
        )

    # ---- The no-spurious-entries assertion ----
    surviving_ids = initial_ids - deleted_ids
    for survived_id in surviving_ids:
        assert survived_id not in by_id, (
            f"surviving id {survived_id!r} has a log entry — should not be "
            f"in the forget log"
        )

    # ---- The no-duplicate-entries assertion (across re-runs) ----
    # If consolidate() ran twice after expiry, every still-deleted id
    # should still have exactly ONE entry. Multiple runs must not
    # multiply the log.
    for deleted_id in deleted_ids:
        assert len(by_id[deleted_id]) == 1, (
            f"deleted id {deleted_id!r} has multiple log entries: "
            f"{len(by_id[deleted_id])}"
        )


def test_forget_log_entries_carry_required_fields(backend, fake_clock):
    """The user said 'final score, age, last-access time' — assert it."""
    cfg = DecayConfig(
        promote_threshold=0.0,
        forget_threshold=0.99,
        cold_grace_period_seconds=60.0,
    )
    store = MemoryStore(backend=backend, decay_config=cfg, clock=fake_clock)
    item = store.remember("remembered content", session_id="s", tags=["fact"])
    store.consolidate()  # promote
    store.consolidate()  # demote

    fake_clock.advance(seconds=120)
    store.consolidate()  # expire

    entries = store.forget_log().entries()
    assert len(entries) == 1
    e = entries[0]
    # final score: stored importance_score at the moment of deletion
    assert isinstance(e.importance_score, float)
    # age: seconds between created_at and deleted_at
    assert e.age_seconds > 0
    # last access: carried verbatim from the item
    assert e.last_accessed_at == item.last_accessed_at
    # reason: identifies *why* the item was deleted
    assert e.reason == REASON_COLD_EXPIRED


def test_consolidate_idempotent_under_no_change(backend, fake_clock):
    """Re-running consolidate on a stable store must produce no new log
    entries — i.e. the pipeline is genuinely idempotent."""
    cfg = DecayConfig(promote_threshold=0.0, forget_threshold=0.0)
    store = MemoryStore(backend=backend, decay_config=cfg, clock=fake_clock)
    store.remember("x", session_id="s", tags=["fact"])
    store.remember("y", session_id="s", tags=["fact"])

    store.consolidate()
    log_after_first = len(store.forget_log())

    for _ in range(5):
        store.consolidate()

    assert len(store.forget_log()) == log_after_first


# ---------- cross-backend behavioral parity (Phase 2 acceptance) ----------

def test_same_scenario_produces_same_outcomes_across_backends(
    backend, fake_clock
):
    """Phase 2 acceptance: in-memory and SQLite produce the same
    consolidation behavior on the same scenario.

    The scenario traces the full lifecycle:

      - 6 inputs: 2 near-dup facts (pair A-B), 2 near-dup facts (pair
        C-D), 1 unique fact E, 1 remark F.
      - Config: promote ≤ 0 (everything promotes), forget < 0.625
        (facts stay long-term at t=0; remark demotes immediately
        because its raw score is 0.3), cold grace 1h, dedup at 0.5.
      - First consolidate promotes all, demotes the remark, merges
        A-B and C-D into 2 winners.
      - Time advance 7 days: remaining 3 long-term items decay below
        forget_threshold → demote to cold.
      - Time advance 2h past grace: all 4 cold items expire.

    Final state: 0 items in store, 6 log entries (2 merges + 4
    cold expiries). The numbers below are deterministic *and*
    identical between in-memory and SQLite — that's the contract.
    """
    cfg = DecayConfig(
        promote_threshold=0.0,
        forget_threshold=0.4,       # fact raw-score (0.625) stays; remark (0.3) demotes
        cold_grace_period_seconds=3600.0,
        dedup_similarity_threshold=0.5,
    )
    store = MemoryStore(backend=backend, decay_config=cfg, clock=fake_clock)

    inputs = [
        ("client fiscal year ends March", ["fact"]),           # A
        ("client fiscal year ends in March", ["fact"]),       # B (dup of A)
        ("project Acme uses PostgreSQL", ["fact"]),            # C
        ("project Acme uses Postgres database", ["fact"]),     # D (dup of C)
        ("the office is in Berlin", ["fact"]),                 # E (unique)
        ("it is raining today", ["remark"]),                   # F (low score)
    ]
    for content, tags in inputs:
        store.remember(content, session_id="s", tags=tags)

    # First wave: promotion + dedup + immediate demotion of remark.
    for _ in range(3):
        store.consolidate()

    # Time jump: facts decay below forget_threshold → demote.
    fake_clock.advance(days=7)
    store.consolidate()
    store.consolidate()  # idempotency check: no new log entries

    # Time jump past grace: all cold items expire.
    fake_clock.advance(seconds=7200)
    store.consolidate()
    store.consolidate()  # idempotency check on the expiry pass too

    stats = store.stats()
    log_size = len(store.forget_log())
    reasons = [e.reason for e in store.forget_log().entries()]

    assert stats == {"short_term": 0, "long_term": 0, "cold": 0, "total": 0}
    assert log_size == 6
    assert reasons.count(REASON_MERGED) == 2
    assert reasons.count(REASON_COLD_EXPIRED) == 4