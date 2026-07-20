"""Phase 2 tests for MemoryStore: consolidate() and forget_log().

These exercise the wiring between the store, the consolidation planners,
and the ForgetLog. The pure planners themselves are tested in
``test_consolidation.py``; the cross-backend behavioral parity tests
(in particular the zero-gaps invariant) live in
``test_consolidation_parametrized.py`` so they run against both
InMemoryBackend and SQLiteBackend.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from lethe.backends.in_memory import InMemoryBackend
from lethe.decay import DecayConfig
from lethe.forget_log import REASON_COLD_EXPIRED, REASON_MERGED
from lethe.store import MemoryStore


# ---------- forget_log() accessor ----------

def test_forget_log_starts_empty(fake_clock):
    store = MemoryStore(clock=fake_clock)
    assert len(store.forget_log()) == 0


def test_forget_log_returns_same_object_across_calls(fake_clock):
    """The store owns the log; accessor must return the same instance."""
    store = MemoryStore(clock=fake_clock)
    assert store.forget_log() is store.forget_log()


def test_forget_log_is_iterable(fake_clock):
    store = MemoryStore(clock=fake_clock)
    assert list(store.forget_log()) == []


# ---------- consolidate() smoke ----------

def test_consolidate_returns_action_counts(fake_clock):
    store = MemoryStore(clock=fake_clock)
    stats = store.consolidate()
    assert set(stats.keys()) == {"promoted", "demoted", "merged", "expired"}


def test_consolidate_empty_store_is_noop(fake_clock):
    store = MemoryStore(clock=fake_clock)
    stats = store.consolidate()
    assert stats == {"promoted": 0, "demoted": 0, "merged": 0, "expired": 0}
    assert len(store.forget_log()) == 0


def test_consolidate_promotes_high_scoring_short_term(fake_clock):
    cfg = DecayConfig(promote_threshold=0.5)
    store = MemoryStore(decay_config=cfg, clock=fake_clock)
    item = store.remember("the client's fiscal year ends in March", session_id="s", tags=["fact"])
    # fact tag → high source signal → initial score > 0.5

    stats = store.consolidate()
    assert stats["promoted"] == 1
    refreshed = store.backend.get(item.id)
    assert refreshed.tier == "long_term"


def test_consolidate_demotes_long_term_below_threshold(fake_clock):
    # Step 1: a config that promotes but never demotes, so the item
    # lands in long_term and stays.
    promote_only = DecayConfig(promote_threshold=0.0, forget_threshold=0.0)
    store = MemoryStore(decay_config=promote_only, clock=fake_clock)
    item = store.remember("x", session_id="s", tags=["fact"])
    store.consolidate()
    assert store.backend.get(item.id).tier == "long_term"

    # Step 2: swap in a config with a very high forget_threshold so
    # the decayed score is below it. The store's ``config`` attribute
    # is not frozen (the DecayConfig dataclass itself is), so this
    # reassignment is allowed.
    store.config = DecayConfig(promote_threshold=0.0, forget_threshold=0.99)
    stats = store.consolidate()
    assert stats["demoted"] == 1
    refreshed = store.backend.get(item.id)
    assert refreshed.tier == "cold"
    assert refreshed.cold_since == fake_clock()


def test_consolidate_expires_cold_after_grace(fake_clock):
    cfg = DecayConfig(
        promote_threshold=0.0,
        forget_threshold=0.99,
        cold_grace_period_seconds=3600.0,
    )
    store = MemoryStore(decay_config=cfg, clock=fake_clock)
    item = store.remember("x", session_id="s", tags=["fact"])
    store.consolidate()  # promote
    store.consolidate()  # demote (cold)
    assert store.backend.get(item.id).tier == "cold"

    # Advance past grace period
    fake_clock.advance(seconds=3601)
    stats = store.consolidate()
    assert stats["expired"] == 1
    assert store.backend.get(item.id) is None


def test_consolidate_merges_near_duplicates(fake_clock):
    """Two near-identical long-term items should collapse to one.

    Test note: the hash-fake embedder is brittle (paraphrases can drop
    below 0.95 cosine). We use a deliberately loose threshold so the
    merge *logic* is what's under test, not the embedder's quality.
    Production runs with the default 0.95 against a real embedding
    model where paraphrases cluster more tightly.
    """
    cfg = DecayConfig(
        promote_threshold=0.0,
        forget_threshold=0.0,  # never demote
        dedup_similarity_threshold=0.5,
    )
    store = MemoryStore(decay_config=cfg, clock=fake_clock)
    a = store.remember(
        "client fiscal year ends March", session_id="s", tags=["fact"]
    )
    b = store.remember(
        "client fiscal year ends in March", session_id="s", tags=["fact"]
    )
    # Items differ by one word — cosine ~0.80 with the fake embedder,
    # above the 0.5 threshold used here.

    stats = store.consolidate()  # promote + dedup in one pass
    assert stats["promoted"] == 2
    assert stats["merged"] == 1
    assert store.backend.count() == 1
    assert len(store.forget_log()) == 1


def test_consolidate_logs_cold_expiry_with_correct_fields(fake_clock):
    cfg = DecayConfig(
        promote_threshold=0.0,
        forget_threshold=0.99,
        cold_grace_period_seconds=3600.0,
    )
    store = MemoryStore(decay_config=cfg, clock=fake_clock)
    item = store.remember("remembered content", session_id="s", tags=["fact"])
    store.consolidate()
    store.consolidate()
    fake_clock.advance(seconds=3601)
    store.consolidate()

    entries = store.forget_log().entries()
    assert len(entries) == 1
    e = entries[0]
    assert e.memory_id == item.id
    assert e.content == item.content
    assert e.reason == REASON_COLD_EXPIRED
    assert e.merged_into_id is None
    assert e.last_accessed_at == item.created_at
    assert e.age_seconds > 0


def test_consolidate_logs_merge_with_winner_id(fake_clock):
    cfg = DecayConfig(
        promote_threshold=0.0,
        forget_threshold=0.0,
        dedup_similarity_threshold=0.5,
    )
    store = MemoryStore(decay_config=cfg, clock=fake_clock)
    a = store.remember(
        "client fiscal year ends March", session_id="s", tags=["fact"]
    )
    b = store.remember(
        "client fiscal year ends in March", session_id="s", tags=["fact"]
    )
    store.consolidate()  # promote + dedup in one pass
    entries = store.forget_log().entries()
    assert len(entries) == 1
    loser_entry = entries[0]
    winner_id = a.id if loser_entry.memory_id == b.id else b.id
    assert loser_entry.merged_into_id == winner_id
    assert loser_entry.reason == REASON_MERGED


# ---------- idempotency ----------

def test_consolidate_idempotent_when_no_state_change(fake_clock):
    """Running consolidate twice in a row on a stable store must
    produce no new log entries."""
    store = MemoryStore(clock=fake_clock)
    store.remember("durable fact", session_id="s", tags=["fact"])
    store.remember("transient remark", session_id="s", tags=["remark"])

    # First pass: state may move around
    store.consolidate()
    log_after_first = len(store.forget_log())

    # Second pass: nothing has changed → no new log entries
    store.consolidate()
    log_after_second = len(store.forget_log())

    assert log_after_second == log_after_first