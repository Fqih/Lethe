"""Tests for MemoryStore: the orchestration layer (DESIGN.md §4).

The store is glue: it does not compute scores, it does not implement
decay, it does not embed. It composes the embedder, the scorer, the
decay module, and a StorageBackend. Tests here focus on the *wiring*:
each public API should call the right collaborator with the right args
and write back through the backend.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from lethe.backends.in_memory import InMemoryBackend
from lethe.decay import DecayConfig
from lethe.embeddings import HashFakeEmbedder
from lethe.scorer import initial_score, source_signal_for_tags
from lethe.store import MemoryStore


# ---------- remember ----------

def test_remember_assigns_id_and_stores_item(fake_clock):
    store = MemoryStore(clock=fake_clock)
    item = store.remember("client's fiscal year ends in March", session_id="s1")
    assert item.id  # non-empty
    assert store.backend.count() == 1
    fetched = store.backend.get(item.id)
    assert fetched == item


def test_remember_uses_embedder(fake_clock):
    """The store should call the embedder on the captured content."""
    embedder = HashFakeEmbedder(dim=16)
    store = MemoryStore(embedder=embedder, clock=fake_clock)
    item = store.remember("hello world", session_id="s1")
    assert item.embedding == embedder.embed("hello world")


def test_remember_sets_initial_score(fake_clock):
    """Initial score is computed by the Scorer, not invented by the store."""
    cfg = DecayConfig()
    store = MemoryStore(decay_config=cfg, clock=fake_clock)
    item = store.remember(
        "client's fiscal year ends in March",
        session_id="s1",
        tags=["fact"],
    )
    expected = initial_score(
        recency_bias=1.0,
        source_signal=source_signal_for_tags(["fact"]),
        explicit_feedback=0.0,
        config=cfg,
    )
    assert item.importance_score == pytest.approx(expected)


def test_remember_starts_in_short_term_tier(fake_clock):
    store = MemoryStore(clock=fake_clock)
    item = store.remember("anything", session_id="s1")
    assert item.tier == "short_term"


def test_remember_records_session_id_and_tags(fake_clock):
    store = MemoryStore(clock=fake_clock)
    item = store.remember("x", session_id="session-42", tags=["fact", "explicit_feedback"])
    assert item.source_session_id == "session-42"
    assert item.tags == ["fact", "explicit_feedback"]


def test_remember_initial_access_count_is_zero(fake_clock):
    store = MemoryStore(clock=fake_clock)
    item = store.remember("x", session_id="s1")
    assert item.access_count == 0


def test_remember_initial_last_accessed_equals_created_at(fake_clock):
    store = MemoryStore(clock=fake_clock)
    item = store.remember("x", session_id="s1")
    assert item.last_accessed_at == item.created_at
    assert item.last_accessed_at == fake_clock()


# ---------- recall ----------

def test_recall_returns_top_k_by_similarity(fake_clock):
    store = MemoryStore(clock=fake_clock)
    store.remember("the client's fiscal year ends in March", session_id="s1")
    store.remember("it is raining in Tokyo today", session_id="s1")
    store.remember("the cat sat on the mat", session_id="s1")

    results = store.recall("when does the client's fiscal year end?", k=2)
    assert len(results) == 2
    top = results[0]
    assert "fiscal year" in top.content


def test_recall_empty_store_returns_empty_list(fake_clock):
    store = MemoryStore(clock=fake_clock)
    assert store.recall("anything", k=5) == []


def test_recall_reinforces_retrieved_items(fake_clock):
    """Retrieval is itself a usage signal: pulled items should be boosted."""
    store = MemoryStore(clock=fake_clock)
    item = store.remember("client's fiscal year ends in March", session_id="s1")
    before = store.backend.get(item.id)

    results = store.recall("fiscal year", k=1)

    after = store.backend.get(item.id)
    assert after.importance_score >= before.importance_score
    assert after.access_count == before.access_count + 1


def test_recall_updates_last_accessed(fake_clock):
    store = MemoryStore(clock=fake_clock)
    item = store.remember("client's fiscal year ends in March", session_id="s1")

    # Advance the clock by an hour, then recall.
    fake_clock.advance(seconds=3600)
    store.recall("fiscal year", k=1)

    refreshed = store.backend.get(item.id)
    assert refreshed.last_accessed_at == fake_clock()


def test_recall_returns_items_in_score_relevance_order(fake_clock):
    """Top result should be the closest by cosine similarity."""
    store = MemoryStore(clock=fake_clock)
    store.remember("the client's fiscal year ends in March", session_id="s1")
    store.remember("client fiscal year is March", session_id="s1")  # near-duplicate
    store.remember("rain in Tokyo today", session_id="s1")

    results = store.recall("client fiscal year", k=3)
    assert "fiscal year" in results[0].content


# ---------- mark_important ----------

def test_mark_important_boosts_score(fake_clock):
    store = MemoryStore(clock=fake_clock)
    item = store.remember("x", session_id="s1", tags=["remark"])
    # 'remark' tag starts with low source signal
    assert item.importance_score == pytest.approx(0.3, abs=1e-6)

    store.mark_important(item.id, boost=0.5)
    after = store.backend.get(item.id)
    assert after.importance_score == pytest.approx(0.8, abs=1e-6)


def test_mark_important_missing_id_is_no_op(fake_clock):
    """Asking to boost a missing memory must not raise — used by external callers."""
    store = MemoryStore(clock=fake_clock)
    store.mark_important("does-not-exist", boost=0.5)  # no raise


def test_mark_important_default_boost_is_sane(fake_clock):
    """The default boost value should be a noticeable, but not saturating, bump."""
    store = MemoryStore(clock=fake_clock)
    item = store.remember("x", session_id="s1")
    before = store.backend.get(item.id).importance_score
    store.mark_important(item.id)
    after = store.backend.get(item.id).importance_score
    assert after > before
    assert after <= 1.0


# ---------- stats ----------

def test_stats_empty_store_returns_zeros(fake_clock):
    store = MemoryStore(clock=fake_clock)
    assert store.stats() == {"short_term": 0, "long_term": 0, "cold": 0, "total": 0}


def test_stats_counts_by_tier(fake_clock):
    store = MemoryStore(clock=fake_clock)
    a = store.remember("a", session_id="s1")
    b = store.remember("b", session_id="s1")
    c = store.remember("c", session_id="s1")
    # Manually retier two items to exercise the count
    store.backend.put(a.with_updates(tier="long_term"))
    store.backend.put(c.with_updates(tier="cold"))

    stats = store.stats()
    assert stats == {"short_term": 1, "long_term": 1, "cold": 1, "total": 3}


# ---------- injection ----------

def test_store_uses_provided_backend():
    """A custom backend should be used as-is."""
    backend = InMemoryBackend()
    store = MemoryStore(backend=backend, clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc))
    store.remember("x", session_id="s1")
    assert backend.count() == 1


def test_store_uses_provided_clock(fake_clock):
    store = MemoryStore(clock=fake_clock)
    item = store.remember("x", session_id="s1")
    assert item.created_at == fake_clock()


def test_clock_defaults_to_real_datetime_when_not_provided():
    """If the caller doesn't supply a clock, real wall-clock time is used."""
    store = MemoryStore()
    item = store.remember("x", session_id="s1")
    now = datetime.now(timezone.utc)
    # Allow a generous tolerance for execution time
    assert abs((now - item.created_at).total_seconds()) < 5


# ---------- backend string factory (ergonomic shortcut) ----------

def test_backend_string_memory_resolves_to_in_memory():
    """The string 'memory' is shorthand for the in-memory backend."""
    from lethe.backends.in_memory import InMemoryBackend

    store = MemoryStore(backend="memory")
    assert isinstance(store.backend, InMemoryBackend)


def test_backend_string_sqlite_resolves_to_sqlite_backend(tmp_path):
    from lethe.backends.sqlite_backend import SQLiteBackend

    db = tmp_path / "factory_test.db"
    store = MemoryStore(backend=f"sqlite:{db}")
    assert isinstance(store.backend, SQLiteBackend)
    store.remember("x", session_id="s1")  # smoke
    store.backend.close()


def test_backend_string_unknown_raises_value_error():
    with pytest.raises(ValueError, match="unknown backend name"):
        MemoryStore(backend="redis")