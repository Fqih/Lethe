"""RetentionPolicy implementations (DESIGN2.md §4-7).

Public surface:

  - ``RetentionPolicy`` — the protocol all policies satisfy.
  - ``ScoreDecayPolicy`` — the default; preserves today's behavior.
  - ``FIFOPolicy``, ``LRUPolicy``, ``LFUPolicy``, ``TTLPolicy``,
    ``LIFOPolicy`` — alternative strategies.
  - ``PinnedOverlay`` — wraps any base policy to exempt pinned
    memories from eviction.

Backward-compatibility rule: if no ``retention_policy`` is passed
to ``MemoryStore``, a ``ScoreDecayPolicy`` is constructed from
``decay_config`` (or a default ``DecayConfig()``). The previous
public API is unchanged.
"""

from lethe.retention.base import RetentionPolicy
from lethe.retention.score_decay import ScoreDecayPolicy

__all__ = [
    "RetentionPolicy",
    "ScoreDecayPolicy",
    "FIFOPolicy",
    "LRUPolicy",
    "LFUPolicy",
    "TTLPolicy",
    "LIFOPolicy",
    "PinnedOverlay",
]


def __getattr__(name: str):
    """Lazy import so sub-modules can be added incrementally without
    changing the public surface order."""
    if name == "FIFOPolicy":
        from lethe.retention.fifo import FIFOPolicy

        return FIFOPolicy
    if name == "LRUPolicy":
        from lethe.retention.lru import LRUPolicy

        return LRUPolicy
    if name == "LFUPolicy":
        from lethe.retention.lfu import LFUPolicy

        return LFUPolicy
    if name == "TTLPolicy":
        from lethe.retention.ttl import TTLPolicy

        return TTLPolicy
    if name == "LIFOPolicy":
        from lethe.retention.lifo import LIFOPolicy

        return LIFOPolicy
    if name == "PinnedOverlay":
        from lethe.retention.pinned import PinnedOverlay

        return PinnedOverlay
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
