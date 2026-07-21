"""SQLite-backed StorageBackend.

Default durable backend for Phase 2. Single-file, zero-config,
stdlib-only — no extra dependencies to install.

Design notes:

  - Embeddings and tags are stored as JSON text. We could use sqlite-vec
    or a BLOB column for embeddings, but the consolidation job (Phase 2)
    only needs cosine similarity, which we compute in Python. JSON keeps
    the schema trivial and the data inspectable from the ``sqlite3`` CLI.

  - Datetimes are stored as ISO 8601 strings with timezone. Round-tripping
    preserves tzinfo; naive datetimes are not supported (MemoryItem
    normalizes to tz-aware via the store's clock).

  - Schema is created on construction if absent. A fresh DB file is
    therefore usable in one line: ``SQLiteBackend("lethe.db")``.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Iterable

from lethe.backends.base import StorageBackend
from lethe.memory_item import MemoryItem


_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id                TEXT PRIMARY KEY,
    content           TEXT NOT NULL,
    embedding         TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    last_accessed_at  TEXT NOT NULL,
    cold_since        TEXT,
    access_count      INTEGER NOT NULL,
    importance_score  REAL NOT NULL,
    source_session_id TEXT NOT NULL,
    tags              TEXT NOT NULL,
    tier              TEXT NOT NULL
);
"""


class SQLiteBackend(StorageBackend):
    """Single-file SQLite StorageBackend.

    Usage::

        backend = SQLiteBackend("lethe.db")
        ...
        backend.close()

    The backend is not thread-safe by default; ``check_same_thread=True``
    is the sqlite3 module default. If you need concurrent access from
    multiple threads, open with ``check_same_thread=False`` and add
    your own locking.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = str(path)
        self._conn = sqlite3.connect(self._path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    # ------------------------------------------------------------------
    # StorageBackend contract
    # ------------------------------------------------------------------

    def put(self, item: MemoryItem) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO memories (
                id, content, embedding, created_at, last_accessed_at,
                cold_since, access_count, importance_score,
                source_session_id, tags, tier
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item.id,
                item.content,
                json.dumps(item.embedding),
                item.created_at.isoformat(),
                item.last_accessed_at.isoformat(),
                item.cold_since.isoformat() if item.cold_since is not None else None,
                item.access_count,
                item.importance_score,
                item.source_session_id,
                json.dumps(item.tags),
                item.tier,
            ),
        )
        self._conn.commit()

    def get(self, item_id: str) -> MemoryItem | None:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE id = ?", (item_id,)
        ).fetchone()
        return self._row_to_item(row) if row is not None else None

    def delete(self, item_id: str) -> None:
        self._conn.execute("DELETE FROM memories WHERE id = ?", (item_id,))
        self._conn.commit()

    def list_all(self) -> Iterable[MemoryItem]:
        rows = self._conn.execute("SELECT * FROM memories").fetchall()
        return [self._row_to_item(row) for row in rows]

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()
        return int(row[0])

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying connection. Idempotent."""
        self._conn.close()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            id=row["id"],
            content=row["content"],
            embedding=json.loads(row["embedding"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            last_accessed_at=datetime.fromisoformat(row["last_accessed_at"]),
            cold_since=(
                datetime.fromisoformat(row["cold_since"])
                if row["cold_since"] is not None
                else None
            ),
            access_count=row["access_count"],
            importance_score=row["importance_score"],
            source_session_id=row["source_session_id"],
            tags=json.loads(row["tags"]),
            tier=row["tier"],
        )
