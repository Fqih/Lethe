"""Tests for StorageBackend ABC and the in-memory implementation.

The whole point of putting a backend ABC in front of the store is that
swapping implementations (in-memory → SQLite → vector DB) must not
change behavior. These tests focus on the contract: every implementation
must satisfy the same operations with the same semantics.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from lethe.backends.base import StorageBackend
from lethe.backends.in_memory import InMemoryBackend
from lethe.memory_item import MemoryItem


def _item(id_: str, *, score: float = 0.5, content: str = "x") -> MemoryItem:
    t = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return MemoryItem(
        id=id_,
        content=content,
        embedding=[0.1, 0.2],
        created_at=t,
        last_accessed_at=t,
        access_count=0,
        importance_score=score,
        source_session_id="s",
    )


# ---------- ABC shape ----------


def test_in_memory_is_a_storage_backend():
    """Concrete implementations must satisfy the ABC."""
    backend: StorageBackend = InMemoryBackend()
    assert isinstance(backend, StorageBackend)


def test_storage_backend_cannot_be_instantiated_directly():
    """The ABC itself has unimplemented methods and must not be usable."""
    with pytest.raises(TypeError):
        StorageBackend()  # type: ignore[abstract]


# ---------- put / get ----------


def test_put_then_get_roundtrips():
    backend = InMemoryBackend()
    item = _item("a", score=0.7)
    backend.put(item)
    fetched = backend.get("a")
    assert fetched == item


def test_get_missing_returns_none():
    backend = InMemoryBackend()
    assert backend.get("does-not-exist") is None


def test_put_is_upsert():
    """Re-putting with the same id overwrites (used by recall/reinforce)."""
    backend = InMemoryBackend()
    backend.put(_item("a", score=0.3))
    updated = _item("a", score=0.9)
    backend.put(updated)
    assert backend.get("a").importance_score == 0.9


# ---------- delete ----------


def test_delete_removes_item():
    backend = InMemoryBackend()
    backend.put(_item("a"))
    backend.delete("a")
    assert backend.get("a") is None


def test_delete_missing_is_idempotent():
    """Deleting a non-existent id must not raise."""
    backend = InMemoryBackend()
    backend.delete("never-existed")  # should not raise


# ---------- list_all / count ----------


def test_list_all_empty_for_fresh_backend():
    backend = InMemoryBackend()
    assert list(backend.list_all()) == []


def test_list_all_returns_all_items():
    backend = InMemoryBackend()
    backend.put(_item("a"))
    backend.put(_item("b"))
    backend.put(_item("c"))
    ids = sorted(item.id for item in backend.list_all())
    assert ids == ["a", "b", "c"]


def test_count_tracks_store_size():
    backend = InMemoryBackend()
    assert backend.count() == 0
    backend.put(_item("a"))
    backend.put(_item("b"))
    assert backend.count() == 2
    backend.delete("a")
    assert backend.count() == 1
