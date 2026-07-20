"""Forget Log: the audit trail of deletions (DESIGN.md §7, Phase 2).

Forgetting is the most dangerous operation in a memory system — silent
deletion destroys information the user might have wanted. So every
deletion that goes through ``MemoryStore.consolidate()`` is recorded
here with enough context to be debuggable: the item's id, the score
it had at the moment of deletion, how old it was, when it was last
accessed, and *why* it was deleted.

The log is append-only. It does not deduplicate, does not reorder, and
does not expire entries. The ``MemoryStore`` owns the log; backends
do not — backends store memories, not the history of their deletion.

Two storage backends for the log itself:

  - ``InMemoryForgetLog`` — default; fast, zero setup, lost on restart.
  - ``SQLiteForgetLog``  — durable; survives process restarts.

Both satisfy the ``ForgetLog`` ABC. ``MemoryStore`` accepts either
through its ``forget_log`` constructor argument; the default is the
in-memory variant, which matches the behavior before persistence was
added.
"""

from __future__ import annotations

import json
import sqlite3
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


# Reasons used by ``MemoryStore.consolidate``. Kept here (not in
# ``consolidation.py``) because they're part of the public ForgetLog
# contract — anyone reading the log needs to know what the strings
# mean.
REASON_COLD_EXPIRED = "cold_grace_period_expired"
REASON_MERGED = "merged_into_another_memory"


@dataclass(frozen=True)
class ForgetLogEntry:
    """A single deletion record.

    ``content`` is a snapshot of what was deleted (the item itself
    may have been physically removed from the backend by the time
    anyone reads the log).

    ``reason`` is one of ``REASON_*`` constants defined in this module.
    Future consolidation passes may add more.
    """

    memory_id: str
    content: str
    importance_score: float
    age_seconds: float
    last_accessed_at: datetime
    reason: str
    deleted_at: datetime
    # When ``reason`` indicates a merge, this is the id of the item
    # that absorbed this one. ``None`` for cold-expired and other reasons.
    merged_into_id: str | None = None


class ForgetLog(ABC):
    """Append-only deletion ledger.

    Why an ABC: ``MemoryStore`` accepts any ``ForgetLog`` and the
    benchmark harness needs both fast in-memory and durable SQLite
    variants. The contract is small (append, entries, len, iter,
    bool) so users can implement their own backends too (e.g. a
    Postgres-backed log for distributed agents).
    """

    @abstractmethod
    def append(self, entry: ForgetLogEntry) -> None:
        """Append a new entry. Order = insertion order."""

    @abstractmethod
    def entries(self, *, limit: int | None = None) -> list[ForgetLogEntry]:
        """Return entries in insertion order.

        ``limit=None`` returns all entries (a copy). ``limit=N`` returns
        the *last* ``N`` entries (most recent first-of-tail), which is
        the shape dashboards usually want.
        """

    def __iter__(self) -> Iterable[ForgetLogEntry]:  # noqa: D401
        # Default: iterate over all entries. Subclasses may override
        # for streaming, but the list-based default is simple and
        # consistent with ``entries()``.
        return iter(self.entries())

    def __len__(self) -> int:
        # Subclasses should override for O(1) length. The default
        # walks the full entry list, which is fine for small logs.
        return len(self.entries())

    def __bool__(self) -> bool:
        # An empty log is falsy — useful for ``if store.forget_log(): ...``
        # in dashboards.
        return len(self) > 0


# ---------------------------------------------------------------------------
# In-memory implementation (default)
# ---------------------------------------------------------------------------

class InMemoryForgetLog(ForgetLog):
    """A list-backed ForgetLog. Default; zero dependencies, lost on restart."""

    def __init__(self) -> None:
        self._entries: list[ForgetLogEntry] = []

    def append(self, entry: ForgetLogEntry) -> None:
        self._entries.append(entry)

    def entries(self, *, limit: int | None = None) -> list[ForgetLogEntry]:
        if limit is None:
            return list(self._entries)
        if limit <= 0:
            return []
        return self._entries[-limit:]

    def __len__(self) -> int:
        return len(self._entries)


# ---------------------------------------------------------------------------
# SQLite implementation (durable)
# ---------------------------------------------------------------------------

_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS forget_log (
    seq              INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id        TEXT NOT NULL,
    content          TEXT NOT NULL,
    importance_score REAL NOT NULL,
    age_seconds      REAL NOT NULL,
    last_accessed_at TEXT NOT NULL,
    reason           TEXT NOT NULL,
    deleted_at       TEXT NOT NULL,
    merged_into_id   TEXT
);
CREATE INDEX IF NOT EXISTS idx_forget_log_seq ON forget_log(seq);
"""


class SQLiteForgetLog(ForgetLog):
    """Durable ForgetLog backed by a single SQLite table.

    Schema: one row per entry, autoincrement ``seq`` preserves insertion
    order. ISO 8601 datetimes round-trip with timezone. ``merged_into_id``
    is stored as NULL when not applicable (matching the InMemory
    ForgetLogEntry default).

    Thread safety: ``check_same_thread=True`` (the sqlite3 module
    default). Multi-threaded use requires explicit handling.

    Usage::

        log = SQLiteForgetLog("forget_log.db")
        store = MemoryStore(backend=..., forget_log=log)
    """

    def __init__(self, path: str | Path) -> None:
        self._path = str(path)
        self._conn = sqlite3.connect(self._path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SQLITE_SCHEMA)
        self._conn.commit()

    def append(self, entry: ForgetLogEntry) -> None:
        self._conn.execute(
            """
            INSERT INTO forget_log (
                memory_id, content, importance_score, age_seconds,
                last_accessed_at, reason, deleted_at, merged_into_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.memory_id,
                entry.content,
                entry.importance_score,
                entry.age_seconds,
                entry.last_accessed_at.isoformat(),
                entry.reason,
                entry.deleted_at.isoformat(),
                entry.merged_into_id,
            ),
        )
        self._conn.commit()

    def entries(self, *, limit: int | None = None) -> list[ForgetLogEntry]:
        # Order by seq so the result matches insertion order. Limit
        # is applied as a tail (most recent), matching InMemoryForgetLog.
        if limit is None:
            rows = self._conn.execute(
                "SELECT * FROM forget_log ORDER BY seq"
            ).fetchall()
        elif limit <= 0:
            return []
        else:
            rows = self._conn.execute(
                "SELECT * FROM forget_log ORDER BY seq DESC LIMIT ?",
                (limit,),
            ).fetchall()
            rows = list(reversed(rows))  # restore insertion order
        return [self._row_to_entry(r) for r in rows]

    def __len__(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM forget_log").fetchone()
        return int(row[0])

    def close(self) -> None:
        """Close the underlying connection. Idempotent."""
        self._conn.close()

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> ForgetLogEntry:
        return ForgetLogEntry(
            memory_id=row["memory_id"],
            content=row["content"],
            importance_score=row["importance_score"],
            age_seconds=row["age_seconds"],
            last_accessed_at=datetime.fromisoformat(row["last_accessed_at"]),
            reason=row["reason"],
            deleted_at=datetime.fromisoformat(row["deleted_at"]),
            merged_into_id=row["merged_into_id"],
        )


__all__ = [
    "ForgetLog",
    "ForgetLogEntry",
    "InMemoryForgetLog",
    "SQLiteForgetLog",
    "REASON_COLD_EXPIRED",
    "REASON_MERGED",
]