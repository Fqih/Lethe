"""StorageBackend: the seam between Lethe's core and its persistence layer.

Swapping an in-memory dict for SQLite, FAISS, Chroma, or anything else is
a single-class change: implement the four methods below and pass an
instance to ``MemoryStore(backend=...)``. The Scorer, Decay, and
Retriever never need to know which one is in use.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable

from lethe.memory_item import MemoryItem


class StorageBackend(ABC):
    """Abstract storage interface for ``MemoryItem`` records.

    Contract for every implementation:

      - ``put`` is an upsert keyed by ``item.id``.
      - ``get`` returns the stored item or ``None`` if no such id.
      - ``delete`` is idempotent — removing a missing id is not an error.
      - ``list_all`` returns *all* stored items; tier filtering is the
        caller's responsibility.
      - ``count`` returns the number of stored items.

    Implementations are free to be in-memory, on-disk, distributed, or
    backed by a vector index — the contract above is all the core relies
    on.
    """

    @abstractmethod
    def put(self, item: MemoryItem) -> None: ...

    @abstractmethod
    def get(self, item_id: str) -> MemoryItem | None: ...

    @abstractmethod
    def delete(self, item_id: str) -> None: ...

    @abstractmethod
    def list_all(self) -> Iterable[MemoryItem]: ...

    @abstractmethod
    def count(self) -> int: ...
