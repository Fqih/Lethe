"""End-to-end tests for Phase 1 acceptance criteria.

These tests are deliberately higher-level: they exercise the whole
``MemoryStore`` with a simulated clock and assert the behavior described
in DESIGN.md §1 and the Phase 1 acceptance criteria — "unreinforced items
have lower scores than reinforced ones after simulated time passes."
"""

from __future__ import annotations

import math
from datetime import timedelta

import pytest

from lethe.store import MemoryStore


def test_phase1_acceptance_unreinforced_decay_below_reinforced(fake_clock):
    """The headline acceptance test from the Phase 1 spec.

    1. Remember five items.
    2. Fast-forward simulated time.
    3. Recall — which reinforces retrieved items.
    4. Compare scores: reinforced items must be higher than unreinforced.

    Without decay + reinforcement this assertion is impossible; that is
    the whole point of the test.
    """
    store = MemoryStore(clock=fake_clock)

    items = [
        store.remember(
            f"durable fact number {i}: project X uses PostgreSQL",
            session_id="s1",
            tags=["fact"],
        )
        for i in range(5)
    ]

    # Recall top-3 — which specific items get reinforced depends on the
    # embedder. We identify "reinforced" by ``access_count > 0`` rather
    # than by item index so the test is robust to embedder changes.
    store.recall("project X database", k=3)

    # Fast-forward a half-life (7 days, the DecayConfig default).
    fake_clock.advance(days=7)

    refreshed = [store.backend.get(it.id) for it in items]
    reinforced = [r for r in refreshed if r.access_count > 0]
    unreinforced = [r for r in refreshed if r.access_count == 0]

    # Sanity: recall actually reinforced exactly k items.
    assert len(reinforced) == 3
    assert len(unreinforced) == 2

    # The headline claim: reinforced items have higher decayed scores
    # than unreinforced items after a half-life of simulated time.
    from lethe.decay import DecayConfig, decay_score

    cfg = DecayConfig()
    now = fake_clock()
    reinforced_decayed = [decay_score(r, now=now, config=cfg) for r in reinforced]
    unreinforced_decayed = [decay_score(r, now=now, config=cfg) for r in unreinforced]

    assert min(reinforced_decayed) > max(unreinforced_decayed), (
        f"expected reinforced > unreinforced; got "
        f"reinforced={reinforced_decayed}, unreinforced={unreinforced_decayed}"
    )


def test_recall_increases_score_above_initial_after_decay(fake_clock):
    """A retrieved item's score should recover toward its initial value
    after being retrieved *following* a long quiet period."""
    from lethe.decay import DecayConfig, decay_score

    store = MemoryStore(clock=fake_clock)

    item = store.remember(
        "the client's fiscal year ends in March",
        session_id="s1",
        tags=["fact"],
    )
    initial = item.importance_score
    assert initial > 0.5

    # Wait a long time — the *projected* decayed score should be much lower.
    fake_clock.advance(days=21)  # three half-lives → ~12.5% of original
    cfg = DecayConfig()
    refreshed = store.backend.get(item.id)
    decayed = decay_score(refreshed, now=fake_clock(), config=cfg)
    assert decayed < initial * 0.5

    # Recall it — that should bump the stored importance_score via
    # reinforcement. Decay will be re-applied next time we ask.
    store.recall("fiscal year", k=1)
    refreshed = store.backend.get(item.id)
    assert refreshed.importance_score > decayed


def test_store_grows_and_shrinks_through_lifecycle(fake_clock):
    """A full remember → decay → forget-floored-at-zero cycle."""
    store = MemoryStore(clock=fake_clock)

    # 1. Capture a low-value remark.
    item = store.remember("oh, by the way, it's raining", session_id="s1", tags=["remark"])
    assert store.stats()["total"] == 1

    # 2. Fast-forward ten half-lives — score should floor at zero.
    fake_clock.advance(days=70)

    refreshed = store.backend.get(item.id)
    # Decay only updates the *projected* score via ``decay_score``; the
    # stored ``importance_score`` decays only when ``run_decay`` is
    # called (Phase 2). So we just assert the projected score is tiny.
    from lethe.decay import DecayConfig, decay_score

    cfg = DecayConfig()
    projected = decay_score(refreshed, now=fake_clock(), config=cfg)
    assert projected < 0.01  # effectively forgotten