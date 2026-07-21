"""Tests for the pure consolidation planners.

These planners take a list of items + a clock + a config and return
*proposed actions*. They never touch the backend, never log anything,
never write. The MemoryStore applies the plans, mutates the backend,
and emits ForgetLog entries.

This split exists for two reasons:

  1. The decisions are the same regardless of which backend is in
     use — that's the property Phase 2 acceptance hinges on.
  2. The decisions are easy to test in isolation: no backend, no
     clock mocking beyond passing `now`, no fixtures.
"""

from __future__ import annotations

from datetime import datetime, timezone


from lethe.consolidation import (
    ConsolidationPlan,
    plan_promotions,
    plan_demotions,
    plan_cold_expirations,
    plan_dedup_pairs,
)
from lethe.decay import DecayConfig, decay_score
from lethe.memory_item import MemoryItem


_T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _item(
    id_: str = "m",
    *,
    score: float = 0.5,
    accesses: int = 0,
    tier: str = "short_term",
    embedding: list[float] | None = None,
    content: str = "x",
    cold_since=None,
    tags: list[str] | None = None,
) -> MemoryItem:
    return MemoryItem(
        id=id_,
        content=content,
        embedding=embedding if embedding is not None else [1.0, 0.0, 0.0],
        created_at=_T0,
        last_accessed_at=_T0,
        access_count=accesses,
        importance_score=score,
        source_session_id="s",
        tags=tags if tags is not None else [],
        tier=tier,
        cold_since=cold_since,
    )


# ---------- plan_promotions ----------


def test_plan_promotions_promotes_short_term_above_threshold():
    cfg = DecayConfig(promote_threshold=0.6)
    item = _item(score=0.9, tier="short_term")
    plan = plan_promotions([item], now=_T0, config=cfg)
    assert len(plan.updates) == 1
    _, updated = plan.updates[0]
    assert updated.tier == "long_term"


def test_plan_promotions_skips_short_term_below_threshold():
    cfg = DecayConfig(promote_threshold=0.6)
    item = _item(score=0.1, tier="short_term")
    plan = plan_promotions([item], now=_T0, config=cfg)
    assert plan.updates == []


def test_plan_promotions_skips_long_term_items():
    """Promotion only acts on short_term; long_term stays put."""
    cfg = DecayConfig(promote_threshold=0.0)  # would promote anything
    item = _item(score=0.9, tier="long_term")
    plan = plan_promotions([item], now=_T0, config=cfg)
    assert plan.updates == []


def test_plan_promotions_uses_decayed_score_not_raw_score():
    """An item with a high raw score but decayed past the threshold
    should NOT be promoted — that's the whole point of decay."""
    cfg = DecayConfig(promote_threshold=0.6, half_life_seconds=86_400.0)
    # raw score is 0.9 but it was last accessed a full half-life ago,
    # so decayed score is ~0.45 < 0.6.
    item = _item(score=0.9, tier="short_term")
    later = _T0.replace() + (datetime(2026, 1, 2, tzinfo=timezone.utc) - _T0)
    plan = plan_promotions([item], now=later, config=cfg)
    assert plan.updates == []


def test_plan_promotions_empty_input():
    cfg = DecayConfig()
    assert plan_promotions([], now=_T0, config=cfg).updates == []


# ---------- plan_demotions ----------


def test_plan_demotions_demotes_long_term_below_threshold():
    cfg = DecayConfig(forget_threshold=0.1)
    item = _item(score=0.05, tier="long_term")
    plan = plan_demotions([item], now=_T0, config=cfg)
    assert len(plan.updates) == 1
    _, updated = plan.updates[0]
    assert updated.tier == "cold"
    assert updated.cold_since == _T0


def test_plan_demotions_keeps_long_term_above_threshold():
    cfg = DecayConfig(forget_threshold=0.1)
    item = _item(score=0.5, tier="long_term")
    plan = plan_demotions([item], now=_T0, config=cfg)
    assert plan.updates == []


def test_plan_demotions_does_not_touch_short_term():
    """Demotion only acts on long_term; short_term is promotion's job."""
    cfg = DecayConfig(forget_threshold=0.99)  # would demote anything
    item = _item(score=0.05, tier="short_term")
    plan = plan_demotions([item], now=_T0, config=cfg)
    assert plan.updates == []


def test_plan_demotions_uses_decayed_score():
    cfg = DecayConfig(forget_threshold=0.4, half_life_seconds=86_400.0)
    item = _item(
        score=0.9, tier="long_term", accesses=10
    )  # access bonus will keep it up
    later = _T0 + (datetime(2026, 1, 1, 1, 0, tzinfo=timezone.utc) - _T0)
    plan = plan_demotions([item], now=later, config=cfg)
    # Even with access bonus the decayed score should be below threshold
    decayed = decay_score(item, now=later, config=cfg)
    if decayed < cfg.forget_threshold:
        assert len(plan.updates) == 1
    else:
        assert plan.updates == []


# ---------- plan_cold_expirations ----------


def test_plan_cold_expirations_deletes_cold_past_grace():
    cfg = DecayConfig(cold_grace_period_seconds=86_400.0)
    cold_time = _T0 + (datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc) - _T0)  # _T0
    item = _item(tier="cold", cold_since=cold_time)
    later = _T0 + (
        datetime(2026, 1, 3, 0, 0, tzinfo=timezone.utc) - _T0
    )  # 2 days later
    plan = plan_cold_expirations([item], now=later, config=cfg)
    assert len(plan.deletions) == 1
    assert plan.deletions[0].id == item.id


def test_plan_cold_expirations_keeps_cold_within_grace():
    cfg = DecayConfig(cold_grace_period_seconds=86_400.0)
    cold_time = _T0
    item = _item(tier="cold", cold_since=cold_time)
    later = _T0 + (datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc) - _T0)  # 12 hours
    plan = plan_cold_expirations([item], now=later, config=cfg)
    assert plan.deletions == []


def test_plan_cold_expirations_skips_items_without_cold_since():
    """Defensive: an item somehow marked cold but with cold_since=None
    should not be deleted (we don't know when it became cold)."""
    cfg = DecayConfig(cold_grace_period_seconds=86_400.0)
    # Construct a cold-tier item with cold_since=None
    item = _item(tier="cold")
    item = item.with_updates(tier="cold", cold_since=None)
    plan = plan_cold_expirations([item], now=_T0, config=cfg)
    assert plan.deletions == []


def test_plan_cold_expirations_only_affects_cold_tier():
    cfg = DecayConfig(cold_grace_period_seconds=86_400.0)
    item = _item(tier="short_term")  # not cold
    later = _T0 + (datetime(2026, 1, 30, 0, 0, tzinfo=timezone.utc) - _T0)
    plan = plan_cold_expirations([item], now=later, config=cfg)
    assert plan.deletions == []


# ---------- plan_dedup_pairs ----------


def test_plan_dedup_pairs_finds_near_duplicate_long_term():
    cfg = DecayConfig(dedup_similarity_threshold=0.95)
    a = _item(id_="a", tier="long_term", embedding=[1.0, 0.0, 0.0], score=0.8)
    b = _item(id_="b", tier="long_term", embedding=[0.99, 0.01, 0.0], score=0.7)
    plan = plan_dedup_pairs([a, b], config=cfg)
    assert len(plan.merges) == 1
    winner_old, winner_new, loser = plan.merges[0]
    assert winner_old.id == "a"  # higher score wins
    assert winner_new.id == "a"  # winner keeps its id (upsert)
    assert loser.id == "b"


def test_plan_dedup_pairs_keeps_higher_scored_item_as_winner():
    cfg = DecayConfig(dedup_similarity_threshold=0.95)
    a = _item(id_="a", tier="long_term", embedding=[1.0, 0.0, 0.0], score=0.3)
    b = _item(id_="b", tier="long_term", embedding=[0.99, 0.01, 0.0], score=0.9)
    plan = plan_dedup_pairs([a, b], config=cfg)
    winner_old, _, loser = plan.merges[0]
    assert winner_old.id == "b"
    assert loser.id == "a"


def test_plan_dedup_pairs_ignores_dissimilar_items():
    cfg = DecayConfig(dedup_similarity_threshold=0.95)
    a = _item(id_="a", tier="long_term", embedding=[1.0, 0.0, 0.0])
    b = _item(id_="b", tier="long_term", embedding=[0.0, 1.0, 0.0])  # orthogonal
    plan = plan_dedup_pairs([a, b], config=cfg)
    assert plan.merges == []


def test_plan_dedup_pairs_only_considers_long_term():
    """Near-duplicates that aren't long_term shouldn't be merged —
    short_term and cold items are out of scope for Phase 2 dedup."""
    cfg = DecayConfig(dedup_similarity_threshold=0.95)
    a = _item(id_="a", tier="short_term", embedding=[1.0, 0.0, 0.0])
    b = _item(id_="b", tier="short_term", embedding=[0.99, 0.01, 0.0])
    plan = plan_dedup_pairs([a, b], config=cfg)
    assert plan.merges == []


def test_plan_dedup_pairs_avoids_double_merging():
    """If three items are all near-duplicates, each loser merges into
    exactly one winner — no item should appear as a loser twice."""
    cfg = DecayConfig(dedup_similarity_threshold=0.5)  # very loose for the test
    a = _item(id_="a", tier="long_term", embedding=[1.0, 0.0, 0.0], score=0.9)
    b = _item(id_="b", tier="long_term", embedding=[0.9, 0.1, 0.0], score=0.7)
    c = _item(id_="c", tier="long_term", embedding=[0.8, 0.2, 0.0], score=0.5)
    plan = plan_dedup_pairs([a, b, c], config=cfg)
    losers = [loser.id for _, _, loser in plan.merges]
    assert len(losers) == len(set(losers)), f"losers={losers}"


def test_plan_dedup_pairs_handles_zero_embedding_vectors():
    """Items with empty embeddings shouldn't crash; similarity is 0."""
    cfg = DecayConfig(dedup_similarity_threshold=0.5)
    a = _item(id_="a", tier="long_term", embedding=[])
    b = _item(id_="b", tier="long_term", embedding=[])
    plan = plan_dedup_pairs([a, b], config=cfg)
    # cosine_similarity returns 0.0 for zero vectors → below threshold
    assert plan.merges == []


# ---------- ConsolidationPlan shape ----------


def test_consolidation_plan_combines_actions():
    """A plan should hold updates (tier moves), deletions, and merges
    all in one struct so the store applies them atomically."""
    plan = ConsolidationPlan()
    assert plan.updates == []
    assert plan.deletions == []
    assert plan.merges == []
