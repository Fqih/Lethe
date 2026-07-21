"""Lethe: selective memory layer for AI agents.

The public API is re-exported here so downstream code uses::

    from lethe import MemoryStore, DecayConfig, MemoryItem

rather than reaching into submodules. Internal layout can change without
breaking callers.
"""

from lethe.backends.in_memory import InMemoryBackend
from lethe.backends.sqlite_backend import SQLiteBackend
from lethe.decay import DecayConfig, access_count_bonus, decay_score
from lethe.embeddings import Embedder, HashFakeEmbedder, cosine_similarity
from lethe.forget_log import (
    REASON_COLD_EXPIRED,
    REASON_MERGED,
    ForgetLog,
    ForgetLogEntry,
    InMemoryForgetLog,
    SQLiteForgetLog,
)
from lethe.memory_item import MemoryItem
from lethe.scorer import (
    initial_score,
    mark_important as scorer_mark_important,
    reinforce as scorer_reinforce,
    source_signal_for_tags,
)
from lethe.store import MemoryStore
from lethe.integrations.langgraph_adapter import (
    LetheMemoryNode,
    lethe_state_keys,
)

__version__ = "0.1.0"

__all__ = [
    # Core types
    "DecayConfig",
    "MemoryItem",
    "MemoryStore",
    "Embedder",
    "HashFakeEmbedder",
    # Storage backends
    "InMemoryBackend",
    "SQLiteBackend",
    # Forget log (Phase 2)
    "ForgetLog",
    "ForgetLogEntry",
    "InMemoryForgetLog",
    "SQLiteForgetLog",
    "REASON_COLD_EXPIRED",
    "REASON_MERGED",
    # Integrations (Phase 4)
    "LetheMemoryNode",
    "lethe_state_keys",
    # Pure functions
    "access_count_bonus",
    "cosine_similarity",
    "decay_score",
    "initial_score",
    "source_signal_for_tags",
    "scorer_mark_important",
    "scorer_reinforce",
    # Meta
    "__version__",
]
