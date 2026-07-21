"""DecayConfig + pure decay functions (DESIGN.md §6).

Why this file is its own module: every tunable knob lives here, and only
here. If you find yourself writing ``0.5`` or ``0.7`` or any magic number
inside ``store.py`` or ``scorer.py``, that number belongs in ``DecayConfig``.

The decay function itself is pure — same inputs, same outputs, no side
effects, no I/O — so tests can fast-forward simulated time without any
monkey-patching of ``datetime``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lethe.memory_item import MemoryItem


@dataclass(frozen=True)
class DecayConfig:
    """Single source of truth for Lethe's tunable behavior.

    Defaults are chosen for a *general-purpose* conversational agent:
    things worth remembering tend to stay worth remembering for about a
    week unless reinforced, with strong reinforcement on retrieval and
    a steep drop-off for items that are never touched.

    Why a half-life rather than a raw ``lambda``:
    ``lambda`` is a math detail; ``half_life_seconds`` is the number a
    human can reason about ("do we want to remember facts for a day, a
    week, a month?"). We derive ``lambda`` from it so the two cannot
    drift apart.
    """

    # ---- Time decay (DESIGN.md §6 formula) ----
    # A memory's score halves every ``half_life_seconds`` of silence.
    # 7 days is a reasonable default for an agent's "working memory".
    half_life_seconds: float = 7.0 * 86_400.0

    # ---- Access-count bonus ----
    # ``bonus = 1 + min(scale * access_count, max_bonus)``. So an item
    # that's been accessed 10 times gets a 2x multiplier (scale=0.1,
    # max=1.0), and we never let the bonus exceed 2x regardless of how
    # popular a memory is.
    access_count_bonus_scale: float = 0.1
    access_count_bonus_max: float = 1.0

    # ---- Retrieval reinforcement ----
    # When a memory is retrieved and used, its score is bumped by
    # ``reinforcement_rate * relevance``. ``relevance`` is in [0, 1]
    # (cosine similarity, usually). Score is clamped at 1.0 so a hot
    # memory cannot exceed the bounded [0, 1] scale.
    reinforcement_rate: float = 0.2

    # ---- Default mark_important boost ----
    # Used by ``MemoryStore.mark_important(id)`` when the caller does
    # not supply a boost. Kept here so the default cannot drift from
    # the rest of the policy.
    default_mark_important_boost: float = 0.3

    # ---- Tier transition thresholds (used by Phase 2 promotion logic) ----
    # Items whose decayed score >= promote_threshold get moved from
    # short_term to long_term. Items whose decayed score < forget_threshold
    # get demoted to cold, then deleted after cold_grace_period_seconds.
    promote_threshold: float = 0.6
    forget_threshold: float = 0.1
    cold_grace_period_seconds: float = 86_400.0

    # ---- Deduplication threshold ----
    # Two long-term items whose cosine similarity exceeds this are
    # considered near-duplicates by ``consolidate()`` and merged into
    # one. Default 0.95 is intentionally strict — false merges are
    # far worse than missed merges because they destroy information.
    dedup_similarity_threshold: float = 0.95

    # ---- Initial-score weights (DESIGN.md §6) ----
    # score_0 = w_recency * recency_bias + w_source * source_signal
    #        + w_explicit * explicit_feedback
    # Weights need not sum to 1; they are blend factors on a [0,1] scale.
    w_recency: float = 0.2
    w_source: float = 0.5
    w_explicit: float = 0.3

    @property
    def decay_lambda(self) -> float:
        """Continuous-time decay rate derived from the half-life.

        The relationship ``score(t+half_life) = score(t) / 2`` implies
        ``e^(-λ * half_life) = 1/2`` → ``λ = ln(2) / half_life``. Exposed
        as a property (not a stored field) so the two cannot disagree.
        """
        return math.log(2) / self.half_life_seconds


def access_count_bonus(access_count: int, config: DecayConfig) -> float:
    """Return the multiplicative bonus applied for an item's access count.

    Bonus starts at 1.0 for never-accessed items and grows linearly up to
    ``1 + max_bonus`` (= 2.0 by default). Caps exist because an unbounded
    bonus would let old, frequently-retrieved items dominate retrieval
    purely on inertia — which is exactly the "store everything forever"
    problem we are trying to avoid.
    """
    if access_count <= 0:
        return 1.0
    raw = config.access_count_bonus_scale * access_count
    return 1.0 + min(raw, config.access_count_bonus_max)


def decay_score(item: "MemoryItem", *, now: datetime, config: DecayConfig) -> float:
    """Compute the item's *current* decayed importance score.

    Implements DESIGN.md §6:

        score(t) = score_0 * access_count_bonus * e^(-λ * Δt)

    where Δt is the elapsed seconds since ``last_accessed_at`` (clamped
    at zero — clock skew should not *boost* a memory's score).

    Returns a non-negative float. We do not clamp at 1.0 here because the
    access bonus can legitimately push the projected score above 1.0
    before clamping is applied at the reinforcement step; callers that
    need a bounded score should clamp explicitly.
    """
    elapsed = (now - item.last_accessed_at).total_seconds()
    elapsed = max(0.0, elapsed)
    bonus = access_count_bonus(item.access_count, config)
    return item.importance_score * bonus * math.exp(-config.decay_lambda * elapsed)
