"""Tests for the RetentionPolicy protocol (DESIGN2.md §4).

The protocol is the seam between ``MemoryStore`` and any individual
retention strategy. These tests pin its shape so new policies can be
written against a stable interface.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from lethe.memory_item import MemoryItem
from lethe.retention.base import RetentionPolicy


def _item(id_: str = "m", created_at=None, last_accessed_at=None) -> MemoryItem:
    t = created_at or datetime(2026, 1, 1, tzinfo=timezone.utc)
    la = last_accessed_at or t
    return MemoryItem(
        id=id_,
        content="x",
        embedding=[0.0],
        created_at=t,
        last_accessed_at=la,
        access_count=0,
        importance_score=0.5,
        source_session_id="s",
    )


def test_protocol_defines_four_methods():
    """The protocol contract: every policy implements these four."""
    required = {"on_capture", "on_access", "score", "select_for_eviction"}
    assert required.issubset(set(dir(RetentionPolicy)))


def test_protocol_methods_have_correct_signatures():
    """Spot-check the parameter shapes so refactors can't silently break callers."""
    import inspect

    for name in ("on_capture", "on_access"):
        sig = inspect.signature(getattr(RetentionPolicy, name))
        # self, memory, now
        params = list(sig.parameters.keys())
        assert params == ["self", "memory", "now"], (
            f"{name} should have signature (self, memory, now); got {params}"
        )

    score_sig = inspect.signature(RetentionPolicy.score)
    score_params = list(score_sig.parameters.keys())
    assert score_params == ["self", "memory", "now"]

    sel_sig = inspect.signature(RetentionPolicy.select_for_eviction)
    sel_params = list(sel_sig.parameters.keys())
    assert sel_params == ["self", "candidates", "capacity", "now"]


def test_score_returns_float_or_none():
    """Per spec: policies without a continuous score return None."""
    from lethe.retention.fifo import FIFOPolicy

    p = FIFOPolicy()
    result = p.score(_item(), now=datetime.now(timezone.utc))
    assert result is None or isinstance(result, float)


def test_select_for_eviction_returns_list_of_string_ids():
    """Per spec: the return is a list of MemoryId (which is str in this codebase)."""
    from lethe.retention.fifo import FIFOPolicy

    p = FIFOPolicy()
    candidates = [_item(id_="a"), _item(id_="b"), _item(id_="c")]
    ids = p.select_for_eviction(
        candidates, capacity=1, now=datetime.now(timezone.utc)
    )
    assert isinstance(ids, list)
    assert all(isinstance(i, str) for i in ids)


def test_select_for_eviction_does_not_exceed_capacity_need():
    """The policy must never return more IDs than needed to reach capacity.

    This is the protocol-level invariant the spec calls out as a
    shared requirement for every policy.
    """
    from lethe.retention.fifo import FIFOPolicy

    p = FIFOPolicy()
    candidates = [_item(id_=f"m{i}") for i in range(5)]
    ids = p.select_for_eviction(
        candidates, capacity=2, now=datetime.now(timezone.utc)
    )
    assert len(ids) <= len(candidates) - 2  # at most 3 evicted


def test_select_for_eviction_returns_empty_when_under_capacity():
    from lethe.retention.fifo import FIFOPolicy

    p = FIFOPolicy()
    candidates = [_item(id_="a"), _item(id_="b")]
    ids = p.select_for_eviction(
        candidates, capacity=10, now=datetime.now(timezone.utc)
    )
    assert ids == []
