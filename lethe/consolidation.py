"""Consolidation: pure planners that propose tier transitions and dedups.

Everything in this module is a *pure function*. No backend, no I/O, no
logging, no clock mocking beyond the explicit ``now`` parameter. That
is what makes the consolidation logic backend-agnostic and trivially
testable: the same inputs give the same outputs regardless of where
the data lives, which is the property the Phase 2 acceptance test
hinges on.

Pipeline:

    items -> plan_promotions  -> updates (short_term -> long_term)
           -> plan_demotions   -> updates (long_term -> cold)
           -> plan_dedup_pairs -> updates + deletions (merge losers)
           -> plan_cold_expirations -> deletions (cold past grace)

The MemoryStore applies the plan in this order so that a single pass
over the data is enough.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

from lethe.decay import DecayConfig, decay_score
from lethe.embeddings import cosine_similarity
from lethe.memory_item import MemoryItem


@dataclass(frozen=True)
class ConsolidationPlan:
    """The output of all four planners, ready for the store to apply.

    Three kinds of action, three fields:

      - ``updates`` — ``(old, new)`` tier-transition pairs. The store
        calls ``backend.put(new)``.
      - ``merges``  — ``(winner_old, winner_new, loser)`` triples. The
        store calls ``backend.put(winner_new)`` and
        ``backend.delete(loser.id)`` *and* writes a ForgetLog entry
        for the loser.
      - ``deletions`` — items to delete outright (cold past grace).
        The store logs each one to the ForgetLog.

    Keeping the three kinds separate makes the store's apply loop
    easy to read and lets the log carry different ``reason`` strings
    for "expired" vs "merged".
    """

    updates: list[tuple[MemoryItem, MemoryItem]] = field(default_factory=list)
    merges: list[tuple[MemoryItem, MemoryItem, MemoryItem]] = field(
        default_factory=list
    )
    deletions: list[MemoryItem] = field(default_factory=list)


def plan_promotions(
    items: Iterable[MemoryItem],
    *,
    now: datetime,
    config: DecayConfig,
    score_fn: "callable | None" = None,
) -> ConsolidationPlan:
    """Propose tier transitions from ``short_term`` to ``long_term``.

    An item is promoted when its *decayed* score (DESIGN.md §6) is at
    or above ``promote_threshold``. Using the decayed score — not the
    raw ``importance_score`` — is what keeps promotion honest: a
    long-forgotten but originally-promising item should NOT be
    promoted just because it once mattered.

    If ``score_fn`` is provided, it is used instead of
    ``decay_score(item, now, config)``. ``None`` from ``score_fn``
    (a policy without a continuous score) skips the item — see
    DESIGN2.md §7.
    """
    updates: list[tuple[MemoryItem, MemoryItem]] = []
    for item in items:
        if item.tier != "short_term":
            continue
        if score_fn is not None:
            score = score_fn(item, now)
            if score is None:
                continue
        else:
            score = decay_score(item, now=now, config=config)
        if score >= config.promote_threshold:
            updates.append((item, item.with_updates(tier="long_term")))
    return ConsolidationPlan(updates=updates)


def plan_demotions(
    items: Iterable[MemoryItem],
    *,
    now: datetime,
    config: DecayConfig,
    score_fn: "callable | None" = None,
) -> ConsolidationPlan:
    """Propose tier transitions from ``long_term`` to ``cold``.

    An item is demoted when its decayed score drops below
    ``forget_threshold``. The new item carries ``cold_since=now`` so
    the cold-expiry planner can age it correctly.

    If ``score_fn`` is provided, it is used instead of
    ``decay_score(item, now, config)``. ``None`` from ``score_fn``
    skips the item.
    """
    updates: list[tuple[MemoryItem, MemoryItem]] = []
    for item in items:
        if item.tier != "long_term":
            continue
        if score_fn is not None:
            score = score_fn(item, now)
            if score is None:
                continue
        else:
            score = decay_score(item, now=now, config=config)
        if score < config.forget_threshold:
            updates.append(
                (item, item.with_updates(tier="cold", cold_since=now))
            )
    return ConsolidationPlan(updates=updates)


def plan_cold_expirations(
    items: Iterable[MemoryItem],
    *,
    now: datetime,
    config: DecayConfig,
) -> ConsolidationPlan:
    """Propose deletions for cold items whose grace period has elapsed.

    ``cold_since`` is the demotion timestamp; an item is deleted once
    ``(now - cold_since).total_seconds() >= cold_grace_period_seconds``.
    Items with ``cold_since is None`` are skipped defensively (we don't
    know how long they've been cold).
    """
    deletions: list[MemoryItem] = []
    for item in items:
        if item.tier != "cold" or item.cold_since is None:
            continue
        age = (now - item.cold_since).total_seconds()
        if age >= config.cold_grace_period_seconds:
            deletions.append(item)
    return ConsolidationPlan(deletions=deletions)


def plan_dedup_pairs(
    items: Iterable[MemoryItem],
    *,
    config: DecayConfig,
) -> ConsolidationPlan:
    """Propose merges for near-duplicate long-term items.

    Only ``long_term`` items are eligible. Pairs whose cosine
    similarity meets or exceeds ``dedup_similarity_threshold`` are
    merged: the higher-scoring item wins, the loser is marked for
    deletion. The winner carries the merged state (combined access
    count, union of tags, max of scores) via ``with_updates``.

    We process pairs in insertion order and skip any item already
    marked as a loser of a previous merge, so each loser appears in
    at most one merge.
    """
    long_items = [i for i in items if i.tier == "long_term"]
    losers: set[str] = set()
    merges: list[tuple[MemoryItem, MemoryItem, MemoryItem]] = []

    for i, a in enumerate(long_items):
        if a.id in losers:
            continue
        for b in long_items[i + 1 :]:
            if b.id in losers:
                continue
            sim = cosine_similarity(a.embedding, b.embedding)
            if sim >= config.dedup_similarity_threshold:
                if a.importance_score >= b.importance_score:
                    winner, loser = a, b
                else:
                    winner, loser = b, a
                merged = winner.with_updates(
                    access_count=winner.access_count + loser.access_count,
                    tags=sorted(set(winner.tags) | set(loser.tags)),
                    importance_score=max(
                        winner.importance_score, loser.importance_score
                    ),
                    last_accessed_at=max(
                        winner.last_accessed_at, loser.last_accessed_at
                    ),
                )
                merges.append((winner, merged, loser))
                losers.add(loser.id)

    return ConsolidationPlan(merges=merges)


# Re-export for callers that already have a DecayConfig import path.
__all__ = [
    "ConsolidationPlan",
    "plan_promotions",
    "plan_demotions",
    "plan_cold_expirations",
    "plan_dedup_pairs",
]