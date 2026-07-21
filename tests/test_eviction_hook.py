"""Tests for the on_eviction hook (Issue #5).

Verifies:
- The hook fires once per eviction (the zero-gaps invariant extends to hooks).
- Multiple hooks all fire, in registration order.
- The hook receives the same ForgetLogEntry that was appended to the log.
- Hooks survive across multiple consolidate() calls.
- A buggy hook raises (the caller is expected to wrap in try/except if
  they want isolation — we don't silently swallow exceptions).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from lethe import DecayConfig, InMemoryBackend, MemoryStore
from lethe.forget_log import REASON_COLD_EXPIRED, REASON_MERGED, ForgetLogEntry
from lethe.retention.fifo import FIFOPolicy


class _Clock:
    def __init__(self, t: datetime) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t

    def advance(self, *, seconds: float = 0.0, days: float = 0.0) -> None:
        self.t += timedelta(seconds=seconds, days=days)


def test_hook_fires_once_per_cold_expiry():
    """Per spec: every eviction produces exactly one hook fire."""
    clock = _Clock(datetime(2026, 1, 1, tzinfo=timezone.utc))
    cfg = DecayConfig(
        promote_threshold=0.0,
        forget_threshold=0.99,
        cold_grace_period_seconds=60.0,
    )
    store = MemoryStore(
        backend=InMemoryBackend(),
        decay_config=cfg,
        clock=clock,
    )
    seen: list[ForgetLogEntry] = []

    def hook(entry: ForgetLogEntry) -> None:
        seen.append(entry)

    store.add_eviction_hook(hook)

    store.remember("durable fact", session_id="s", tags=["fact"])
    store.consolidate()  # promote
    store.consolidate()  # demote to cold
    clock.advance(seconds=120)
    store.consolidate()  # expire

    assert len(seen) == 1, f"expected 1 hook fire, got {len(seen)}"
    assert seen[0].reason == REASON_COLD_EXPIRED


def test_hook_fires_for_every_eviction_in_a_batch():
    """Multiple items expired in one consolidate() = multiple hook fires."""
    clock = _Clock(datetime(2026, 1, 1, tzinfo=timezone.utc))
    cfg = DecayConfig(
        promote_threshold=0.0,
        forget_threshold=0.99,
        cold_grace_period_seconds=60.0,
    )
    store = MemoryStore(
        backend=InMemoryBackend(),
        decay_config=cfg,
        clock=clock,
    )
    seen: list[ForgetLogEntry] = []
    store.add_eviction_hook(lambda e: seen.append(e))

    # Capture 3 items, consolidate twice to demote all to cold, advance past grace.
    for i in range(3):
        store.remember(f"item {i}", session_id="s", tags=["fact"])
    store.consolidate()  # promote all
    store.consolidate()  # demote all
    clock.advance(seconds=120)
    store.consolidate()  # expire all

    assert len(seen) == 3
    assert all(e.reason == REASON_COLD_EXPIRED for e in seen)


def test_hook_fires_in_registration_order():
    """Multiple hooks fire in the order they were registered."""
    # Need a capacity-based policy to trigger deterministic evictions.
    fifo_store = MemoryStore(
        backend=InMemoryBackend(),
        retention_policy=FIFOPolicy(),
        capacity=1,
        clock=_Clock(datetime(2026, 1, 1, tzinfo=timezone.utc)),
    )
    order: list[str] = []
    fifo_store.add_eviction_hook(lambda e: order.append("first"))
    fifo_store.add_eviction_hook(lambda e: order.append("second"))
    fifo_store.add_eviction_hook(lambda e: order.append("third"))
    for i in range(5):
        fifo_store.remember(f"item {i}", session_id="s", tags=["fact"])
        # Advance clock so each item has a distinct created_at —
        # otherwise LIFO/FIFO tie-break on UUIDs is non-deterministic.
        import time

        time.sleep(0.001)
    fifo_store.consolidate()

    # 5 captures, capacity 1 → 4 evictions × 3 hooks = 12 fires,
    # in registration order.
    assert (
        order
        == [
            "first",
            "second",
            "third",
        ]
        * 4
    )


def test_hook_receives_same_entry_as_forget_log():
    """The ForgetLogEntry the hook receives equals the one appended to the log."""
    clock = _Clock(datetime(2026, 1, 1, tzinfo=timezone.utc))
    cfg = DecayConfig(
        promote_threshold=0.0,
        forget_threshold=0.99,
        cold_grace_period_seconds=60.0,
    )
    store = MemoryStore(
        backend=InMemoryBackend(),
        decay_config=cfg,
        clock=clock,
    )
    hook_entries: list[ForgetLogEntry] = []
    store.add_eviction_hook(lambda e: hook_entries.append(e))

    store.remember("the content", session_id="s", tags=["fact"])
    store.consolidate()
    store.consolidate()
    clock.advance(seconds=120)
    store.consolidate()

    assert len(hook_entries) == 1
    log_entries = store.forget_log().entries()
    assert len(log_entries) == 1
    # The hook fires AFTER the log append, so the entry references are
    # equal but the hook's stored reference is the same one in the log.
    assert hook_entries[0] is log_entries[0]
    assert hook_entries[0].content == "the content"
    assert hook_entries[0].reason == REASON_COLD_EXPIRED


def test_hook_does_not_fire_for_promotions_or_demotions():
    """Only evictions (backend.delete) fire hooks; tier transitions don't."""
    clock = _Clock(datetime(2026, 1, 1, tzinfo=timezone.utc))
    cfg = DecayConfig(promote_threshold=0.5, forget_threshold=0.0)
    store = MemoryStore(
        backend=InMemoryBackend(),
        decay_config=cfg,
        clock=clock,
    )
    seen: list[ForgetLogEntry] = []
    store.add_eviction_hook(lambda e: seen.append(e))

    store.remember("a fact", session_id="s", tags=["fact"])  # initial score ~0.625
    store.consolidate()  # promote: tier transition, NOT eviction
    store.consolidate()  # no-op

    assert seen == []


def test_hook_fires_for_merge_loser():
    """When two near-duplicates are dedup-merged, the loser fires the hook."""
    clock = _Clock(datetime(2026, 1, 1, tzinfo=timezone.utc))
    cfg = DecayConfig(
        promote_threshold=0.0,
        forget_threshold=0.0,
        dedup_similarity_threshold=0.5,
    )
    store = MemoryStore(
        backend=InMemoryBackend(),
        decay_config=cfg,
        clock=clock,
    )
    seen: list[ForgetLogEntry] = []
    store.add_eviction_hook(lambda e: seen.append(e))

    store.remember("client fiscal year ends March", session_id="s", tags=["fact"])
    store.remember("client fiscal year ends in March", session_id="s", tags=["fact"])
    store.consolidate()

    assert len(seen) == 1
    assert seen[0].reason == REASON_MERGED
    assert seen[0].merged_into_id is not None


def test_hook_fires_for_capacity_based_eviction():
    """FIFO with capacity: evictions fire the hook."""
    clock = _Clock(datetime(2026, 1, 1, tzinfo=timezone.utc))
    store = MemoryStore(
        backend=InMemoryBackend(),
        retention_policy=FIFOPolicy(),
        capacity=1,
        clock=clock,
    )
    seen: list[ForgetLogEntry] = []
    store.add_eviction_hook(lambda e: seen.append(e))

    for i in range(5):
        store.remember(f"item {i}", session_id="s", tags=["fact"])
        clock.advance(seconds=1)
    store.consolidate()

    # 5 captures, capacity 1 → 4 evictions
    assert len(seen) == 4
    assert all(e.reason == "retention_policy:fifo" for e in seen)
    # No fabricated scores for FIFO
    assert all(e.importance_score is None for e in seen)


def test_buggy_hook_raises():
    """Hook exceptions are not silently swallowed — the caller sees them."""
    store = MemoryStore(backend=InMemoryBackend())

    def bad_hook(entry):
        raise RuntimeError("hook is buggy")

    store.add_eviction_hook(bad_hook)
    store.remember("x", session_id="s", tags=["fact"])

    # Use a capacity-based policy to force an eviction deterministically.
    fifo_store = MemoryStore(
        backend=InMemoryBackend(),
        retention_policy=FIFOPolicy(),
        capacity=1,
    )
    fifo_store.add_eviction_hook(bad_hook)
    fifo_store.remember("a", session_id="s", tags=["fact"])
    fifo_store.remember("b", session_id="s", tags=["fact"])

    with pytest.raises(RuntimeError, match="hook is buggy"):
        fifo_store.consolidate()


def test_no_hook_by_default():
    """Backward compatibility: no hook registered → no exception, no behavior change."""
    store = MemoryStore(backend=InMemoryBackend())
    store.remember("x", session_id="s", tags=["fact"])
    store.consolidate()
    # No hooks registered, no exception, no side effect.
    assert store.forget_log().entries() == []  # nothing evicted


def test_hook_registration_is_idempotent_per_call():
    """Registering the same hook twice fires it twice. That's intentional."""
    store = MemoryStore(
        backend=InMemoryBackend(),
        retention_policy=FIFOPolicy(),
        capacity=1,
    )
    seen: list[None] = []

    def hook(entry):
        seen.append(None)

    store.add_eviction_hook(hook)
    store.add_eviction_hook(hook)
    for i in range(3):
        store.remember(f"item {i}", session_id="s", tags=["fact"])
    store.consolidate()

    # 2 hooks × 2 evictions = 4 fires
    assert len(seen) == 4
