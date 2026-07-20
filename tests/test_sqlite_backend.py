"""Tests for SQLiteBackend (Phase 2).

The SQLite backend has to satisfy the same ``StorageBackend`` contract
as ``InMemoryBackend``. We re-run the contract smoke tests here so a
SQLite-specific regression is caught locally; the full behavioral
parity (Phase 2 acceptance) is covered by the parametrized tests that
use ``backend`` from ``conftest.py``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from lethe.backends.base import StorageBackend
from lethe.backends.sqlite_backend import SQLiteBackend
from lethe.memory_item import MemoryItem


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "lethe_test.db"


@pytest.fixture
def backend(db_path: Path):
    b = SQLiteBackend(db_path)
    yield b
    b.close()


def _item(
    id_: str = "a",
    *,
    score: float = 0.5,
    embedding: list[float] | None = None,
    tags: list[str] | None = None,
    cold_since: datetime | None = None,
    tier: str = "short_term",
    content: str = "x",
) -> MemoryItem:
    t = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return MemoryItem(
        id=id_,
        content=content,
        embedding=embedding if embedding is not None else [0.1, 0.2, 0.3],
        created_at=t,
        last_accessed_at=t,
        access_count=0,
        importance_score=score,
        source_session_id="s",
        tags=tags if tags is not None else [],
        tier=tier,
        cold_since=cold_since,
    )


# ---------- ABC shape ----------

def test_sqlite_backend_satisfies_storage_backend(backend):
    assert isinstance(backend, StorageBackend)


# ---------- put / get ----------

def test_put_then_get_roundtrips_full_item(backend):
    item = _item(
        id_="a",
        score=0.7,
        embedding=[0.1, 0.2, 0.3, 0.4],
        tags=["fact", "explicit_feedback"],
    )
    backend.put(item)
    got = backend.get("a")
    assert got == item


def test_get_missing_returns_none(backend):
    assert backend.get("never-existed") is None


def test_put_is_upsert(backend):
    backend.put(_item(id_="a", score=0.3))
    backend.put(_item(id_="a", score=0.9))
    assert backend.get("a").importance_score == pytest.approx(0.9)


def test_put_then_get_preserves_cold_since(backend):
    """cold_since is Phase 2's new field — it must round-trip."""
    when = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    backend.put(_item(id_="c", tier="cold", cold_since=when))
    assert backend.get("c").cold_since == when


def test_put_then_get_preserves_cold_since_none(backend):
    """cold_since=None must round-trip as None, not as 'None' or epoch."""
    backend.put(_item(id_="c", cold_since=None))
    assert backend.get("c").cold_since is None


# ---------- delete ----------

def test_delete_removes_item(backend):
    backend.put(_item(id_="a"))
    backend.delete("a")
    assert backend.get("a") is None


def test_delete_missing_is_idempotent(backend):
    backend.delete("never-existed")  # no raise


# ---------- list / count ----------

def test_list_all_returns_all_items(backend):
    backend.put(_item(id_="a"))
    backend.put(_item(id_="b"))
    backend.put(_item(id_="c"))
    ids = sorted(item.id for item in backend.list_all())
    assert ids == ["a", "b", "c"]


def test_count_tracks_size(backend):
    assert backend.count() == 0
    backend.put(_item(id_="a"))
    backend.put(_item(id_="b"))
    assert backend.count() == 2
    backend.delete("a")
    assert backend.count() == 1


# ---------- persistence ----------

def test_data_persists_across_instances(db_path):
    """The whole point of SQLite vs in-memory: durable across restarts."""
    b1 = SQLiteBackend(db_path)
    b1.put(_item(id_="a", score=0.42))
    b1.close()

    b2 = SQLiteBackend(db_path)
    try:
        assert b2.count() == 1
        assert b2.get("a").importance_score == pytest.approx(0.42)
    finally:
        b2.close()


def test_creates_schema_on_construction(db_path):
    """An empty DB file should work — schema is created on open."""
    b = SQLiteBackend(db_path)
    try:
        # No exception + count works
        assert b.count() == 0
    finally:
        b.close()


# ---------- embedding / tags serialization ----------

def test_embedding_with_floats_roundtrips(backend):
    emb = [0.123456789, -0.987654321, 1e-10]
    backend.put(_item(id_="a", embedding=emb))
    assert backend.get("a").embedding == emb


def test_tags_roundtrip(backend):
    backend.put(_item(id_="a", tags=["fact", "preference", "explicit_feedback"]))
    assert backend.get("a").tags == ["fact", "preference", "explicit_feedback"]


def test_empty_tags_roundtrip(backend):
    backend.put(_item(id_="a", tags=[]))
    assert backend.get("a").tags == []