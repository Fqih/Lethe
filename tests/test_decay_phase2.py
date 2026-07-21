"""Phase 2 tests for DecayConfig extensions.

The dedup threshold is a new tunable for the consolidation job: pairs
of long-term items whose cosine similarity exceeds it are candidates
for merging. Keeping it on ``DecayConfig`` keeps the "all tunables in
one place" invariant from Phase 1.
"""

from __future__ import annotations

from lethe.decay import DecayConfig


def test_dedup_similarity_threshold_present():
    cfg = DecayConfig()
    assert hasattr(cfg, "dedup_similarity_threshold")


def test_dedup_similarity_threshold_default_is_high():
    """Default should be high — we only merge things that are *clearly*
    near-duplicates, not things that happen to share a topic."""
    cfg = DecayConfig()
    assert cfg.dedup_similarity_threshold >= 0.9


def test_dedup_similarity_threshold_in_unit_interval():
    cfg = DecayConfig()
    assert 0.0 <= cfg.dedup_similarity_threshold <= 1.0


def test_dedup_threshold_is_settable():
    cfg = DecayConfig(dedup_similarity_threshold=0.85)
    assert cfg.dedup_similarity_threshold == 0.85
