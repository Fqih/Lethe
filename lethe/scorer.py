"""Scorer: the math of how important a memory is (DESIGN.md §6).

The Scorer is deliberately narrow. It does three things:

1. Compute the *initial* score for a newly-captured memory from a few
   simple signals (recency, source, explicit feedback).
2. Boost an existing memory because the user asked us to remember it
   (``mark_important``).
3. Boost an existing memory because retrieval surfaced it and we deemed
   the result relevant (``reinforce``).

Every tunable comes from ``DecayConfig``; nothing in this module should
embed a literal threshold or weight.
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterable

from lethe.decay import DecayConfig
from lethe.memory_item import MemoryItem


# ---------------------------------------------------------------------------
# Initial score (DESIGN.md §6, "Score")
# ---------------------------------------------------------------------------


def initial_score(
    recency_bias: float,
    source_signal: float,
    explicit_feedback: float,
    config: DecayConfig,
) -> float:
    """Compute score_0 from blended signals.

        score_0 = w_recency * recency_bias
                + w_source  * source_signal
                + w_explicit * explicit_feedback

    All three inputs are expected in [0, 1]. Negative inputs are clamped
    at zero so a noisy signal cannot *reduce* an otherwise-decent score.
    The result is clamped at 1.0 because importance_score is bounded.
    """
    recency = max(0.0, min(1.0, recency_bias))
    source = max(0.0, min(1.0, source_signal))
    explicit = max(0.0, min(1.0, explicit_feedback))

    raw = (
        config.w_recency * recency
        + config.w_source * source
        + config.w_explicit * explicit
    )
    return min(1.0, raw)


def source_signal_for_tags(tags: Iterable[str]) -> float:
    """Heuristic source_signal from a memory's tags.

    Some kinds of content are intrinsically more worth remembering than
    others: a stated user preference is more durable than a passing
    remark, and a ``tool_result`` is usually a real fact rather than
    small talk. We map known tag patterns to fixed signals and fall
    back to a neutral 0.5 when nothing matches.

    This is intentionally simple — a real deployment would learn these
    weights from observed recall/false-forget rates, but a hand-tuned
    table makes the policy auditable and easy to discuss.
    """
    signals = {
        "explicit_feedback": 0.95,
        "fact": 0.85,
        "preference": 0.80,
        "tool_result": 0.75,
        "definition": 0.70,
        "instruction": 0.70,
        "remark": 0.20,
        "chitchat": 0.15,
        "small_talk": 0.15,
    }
    known = [signals[t] for t in tags if t in signals]
    if not known:
        return 0.5
    # Use the strongest signal present; weak signals shouldn't drag a
    # strong one down.
    return max(known)


# ---------------------------------------------------------------------------
# mark_important (DESIGN.md §7 API)
# ---------------------------------------------------------------------------


def mark_important(
    item: MemoryItem,
    *,
    boost: float,
    config: DecayConfig,
) -> MemoryItem:
    """Return a copy of ``item`` with its importance_score raised.

    ``boost`` is added directly to the score (not multiplied by a weight)
    because this is the explicit-feedback path: the user (or a tool the
    user trusts) has said "remember this", which deserves a strong,
    direct bump. Capped at 1.0.

    Note: this does NOT touch ``last_accessed_at`` — being marked
    important is a content signal, not a usage signal. Decay still
    applies independently.
    """
    new_score = min(1.0, item.importance_score + max(0.0, boost))
    return item.with_updates(importance_score=new_score)


# ---------------------------------------------------------------------------
# reinforce (DESIGN.md §6, "Reinforcement on retrieval")
# ---------------------------------------------------------------------------


def reinforce(
    item: MemoryItem,
    *,
    relevance: float,
    config: DecayConfig,
    now: datetime | None = None,
) -> MemoryItem:
    """Return a copy of ``item`` with its score bumped by retrieval use.

    Implements DESIGN.md §6:

        score_new = min(1.0, score_old + reinforcement_rate * relevance)

    ``relevance`` is the retrieval-time similarity score (cosine, in
    [0, 1]). Zero relevance → no bump, which prevents a noisy retrieval
    from reinforcing itself.

    Side effects on the returned item:
      - ``importance_score`` increased (clamped at 1.0)
      - ``access_count`` incremented (every reinforcement is an access)
      - ``last_accessed_at`` updated to ``now`` if provided

    Why we update ``last_accessed_at``: decay is anchored to it. Without
    a refresh, a heavily-reinforced memory would still drop in projected
    score every time we look at it.
    """
    rel = max(0.0, min(1.0, relevance))
    bump = config.reinforcement_rate * rel
    new_score = min(1.0, item.importance_score + bump)

    updates: dict = {
        "importance_score": new_score,
        "access_count": item.access_count + 1,
    }
    if now is not None:
        updates["last_accessed_at"] = now
    return item.with_updates(**updates)
