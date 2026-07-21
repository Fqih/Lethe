"""Storage backend implementations for Lethe.

The core ``MemoryStore`` only talks to a ``StorageBackend`` ABC, so swapping
backends (in-memory for tests, SQLite for durability, FAISS for vector scale)
is a single constructor argument.
"""
