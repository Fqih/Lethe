"""Tests for the MemoryItem dataclass (DESIGN.md §5).

MemoryItem is a passive data container: the Scorer and Decay functions
own the math. Tests here focus on shape, defaults, and value semantics
— no business logic.
"""

from __future__ import annotations

from datetime import datetime, timezone

from lethe.memory_item import MemoryItem


def _sample_item(**overrides) -> MemoryItem:
    """A minimally-valid MemoryItem for tests. Override fields as needed."""
    base = dict(
        id="m1",
        content="client fiscal year ends in March",
        embedding=[0.1, 0.2, 0.3],
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        last_accessed_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        access_count=0,
        importance_score=0.5,
        source_session_id="s1",
        tags=["fact"],
        tier="short_term",
    )
    base.update(overrides)
    return MemoryItem(**base)


def test_constructs_with_all_required_fields():
    item = _sample_item()
    assert item.id == "m1"
    assert item.content == "client fiscal year ends in March"
    assert item.embedding == [0.1, 0.2, 0.3]
    assert item.importance_score == 0.5
    assert item.access_count == 0
    assert item.tier == "short_term"


def test_tier_defaults_to_short_term_when_omitted():
    """Items always start short-term; promotion is the Scorer's job."""
    item = MemoryItem(
        id="m2",
        content="x",
        embedding=[0.0],
        created_at=datetime.now(timezone.utc),
        last_accessed_at=datetime.now(timezone.utc),
        access_count=0,
        importance_score=0.0,
        source_session_id="s1",
    )
    assert item.tier == "short_term"


def test_tags_default_to_empty_list():
    item = MemoryItem(
        id="m3",
        content="x",
        embedding=[0.0],
        created_at=datetime.now(timezone.utc),
        last_accessed_at=datetime.now(timezone.utc),
        access_count=0,
        importance_score=0.0,
        source_session_id="s1",
    )
    assert item.tags == []


def test_equality_is_value_based():
    """Two MemoryItems with the same fields compare equal (dataclass eq)."""
    a = _sample_item(id="same", embedding=[0.1, 0.2])
    b = _sample_item(id="same", embedding=[0.1, 0.2])
    assert a == b


def test_inequality_when_id_differs():
    a = _sample_item(id="a")
    b = _sample_item(id="b")
    assert a != b


def test_tier_must_be_one_of_allowed_values():
    """The tier field is a Literal — invalid values fail at construction.

    This is enforced by the type checker at static-analysis time and by
    runtime dataclass field validation when ``validate=True`` is not set,
    so we just confirm the allowed values round-trip and a typo is rejected
    by ``MemoryItem(..., tier="bogus")`` raising TypeError.
    """
    for tier in ("short_term", "long_term", "cold"):
        item = _sample_item(tier=tier)
        assert item.tier == tier

    import pytest

    with pytest.raises((TypeError, ValueError)):
        MemoryItem(
            id="bad",
            content="x",
            embedding=[0.0],
            created_at=datetime.now(timezone.utc),
            last_accessed_at=datetime.now(timezone.utc),
            access_count=0,
            importance_score=0.0,
            source_session_id="s1",
            tier="permanent",  # not in the allowed set
        )


def test_repr_does_not_leak_huge_embedding():
    """Repr should be readable; embeddings can be long so we truncate."""
    big = [0.0] * 1000
    item = _sample_item(embedding=big)
    text = repr(item)
    assert text.startswith("MemoryItem(")
    assert len(text) < 500  # not the full 1000-element list
