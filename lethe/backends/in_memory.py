"""In-memory StorageBackend.

Default backend for tests, demos, and short-lived agent loops. Not
durable across restarts — for that, use ``SQLiteBackend`` (Phase 2).

Thread-safety: a plain dict is used. The core ``MemoryStore`` is
single-threaded by design (one agent loop at a time), so this is fine.
"""

from __future__ import annotations

from typing import Iterable

from lethe.backends.base import StorageBackend
from lethe.memory_item import MemoryItem


class InMemoryBackend(StorageBackend):
    """A dict-backed StorageBackend. Zero setup, zero dependencies."""

    def __init__(self) -> None:
        self._items: dict[str, MemoryItem] = {}

    def put(self, item: MemoryItem) -> None:
        self._items[item.id] = item

    def get(self, item_id: str) -> MemoryItem | None:
        return self._items.get(item_id)

    def delete(self, item_id: str) -> None:
        self._items.pop(item_id, None)

    def list_all(self) -> Iterable[MemoryItem]:
        # Return a list, not a view, so callers can iterate multiple times
        # and the iteration can't be invalidated by concurrent puts.
        return list(self._items.values())

    def count(self) -> int:
        return len(self._items)
