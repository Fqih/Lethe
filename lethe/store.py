"""MemoryStore: the orchestration layer (DESIGN.md §4).

The store is glue. It does not score, decay, embed, or store raw bytes
itself — it composes ``Scorer``, ``decay``, ``Embedder``, and a
``StorageBackend``. That separation is what makes the whole system
testable: each component can be swapped without touching the others.

Public surface for Phase 1 (DESIGN.md §7):

    store.remember(content, session_id=, tags=) -> MemoryItem
    store.recall(query, k=5)                  -> list[MemoryItem]
    store.mark_important(memory_id, boost=)   -> None
    store.stats()                             -> dict[str, int]

Phase 2 will add ``consolidate()``, ``run_decay()``, ``forget_log()`` —
intentionally omitted here so we don't leak Phase 2 concerns into the
public API before they're built.
"""

from __future__ import annotations

import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Callable

from lethe.backends.base import StorageBackend
from lethe.backends.in_memory import InMemoryBackend
from lethe.consolidation import (
    plan_cold_expirations,
    plan_dedup_pairs,
    plan_demotions,
    plan_promotions,
)
from lethe.decay import DecayConfig
from lethe.embeddings import Embedder, HashFakeEmbedder, cosine_similarity
from lethe.forget_log import (
    REASON_COLD_EXPIRED,
    REASON_MERGED,
    ForgetLog,
    ForgetLogEntry,
    InMemoryForgetLog,
)
from lethe.memory_item import MemoryItem
from lethe.scorer import initial_score, mark_important as scorer_mark_important
from lethe.scorer import reinforce as scorer_reinforce
from lethe.scorer import source_signal_for_tags


class MemoryStore:
    """Selective, decaying memory for an agent loop.

    All collaborators are injectable. The defaults (in-memory backend,
    hash-based embedder, real wall-clock) are tuned for tests and demos;
    production should pass a real embedder and a durable backend.
    """

    def __init__(
        self,
        *,
        backend: StorageBackend | str | None = None,
        decay_config: DecayConfig | None = None,
        embedder: Embedder | None = None,
        clock: Callable[[], datetime] | None = None,
        forget_log: ForgetLog | None = None,
    ) -> None:
        self.backend = self._resolve_backend(backend)
        self.config = decay_config if decay_config is not None else DecayConfig()
        self.embedder: Embedder = embedder if embedder is not None else HashFakeEmbedder()
        self._clock: Callable[[], datetime] = (
            clock if clock is not None else self._default_clock
        )
        # The ForgetLog is owned by the store, not the backend. Backends
        # store memories; the log stores the *history* of their deletion.
        # Default is the in-memory variant; pass a SQLiteForgetLog for
        # durability across restarts.
        self._forget_log = forget_log if forget_log is not None else InMemoryForgetLog()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def remember(
        self,
        content: str,
        *,
        session_id: str,
        tags: list[str] | None = None,
    ) -> MemoryItem:
        """Capture a new memory item.

        Steps (DESIGN.md §4, capture → score → store):
          1. Embed the content via the configured ``Embedder``.
          2. Compute the initial score using ``Scorer.initial_score``
             (recency_bias = 1.0 for a brand-new item; explicit_feedback
             starts at 0; source_signal comes from tags via the Scorer's
             heuristic).
          3. Persist with tier ``short_term`` — promotion is Phase 2.
        """
        tags = list(tags) if tags else []
        now = self._clock()
        embedding = self.embedder.embed(content)
        score = initial_score(
            recency_bias=1.0,
            source_signal=source_signal_for_tags(tags),
            explicit_feedback=0.0,
            config=self.config,
        )
        item = MemoryItem(
            id=str(uuid.uuid4()),
            content=content,
            embedding=embedding,
            created_at=now,
            last_accessed_at=now,
            access_count=0,
            importance_score=score,
            source_session_id=session_id,
            tags=tags,
            tier="short_term",
        )
        self.backend.put(item)
        return item

    def recall(self, query: str, *, k: int = 5) -> list[MemoryItem]:
        """Top-k semantic retrieval, with implicit reinforcement.

        Side effect: every retrieved item is reinforced (DESIGN.md §6)
        and ``last_accessed_at`` is refreshed. This is what makes
        "useful" memories stay useful over time.
        """
        if k <= 0:
            return []
        query_vec = self.embedder.embed(query)
        items = list(self.backend.list_all())
        if not items:
            return []

        scored = [
            (cosine_similarity(query_vec, item.embedding), item)
            for item in items
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = scored[:k]

        now = self._clock()
        reinforced: list[MemoryItem] = []
        for relevance, item in top:
            bumped = scorer_reinforce(item, relevance=relevance, config=self.config, now=now)
            self.backend.put(bumped)
            reinforced.append(bumped)
        return reinforced

    def mark_important(
        self,
        memory_id: str,
        *,
        boost: float | None = None,
    ) -> None:
        """Apply explicit-feedback reinforcement to an existing item.

        ``boost`` defaults to ``DecayConfig.default_mark_important_boost``
        when not supplied. No-op if the id is unknown — this is
        intended to be safe to call from agent loops that may reference
        stale ids.
        """
        effective_boost = (
            boost if boost is not None else self.config.default_mark_important_boost
        )
        item = self.backend.get(memory_id)
        if item is None:
            return
        self.backend.put(
            scorer_mark_important(item, boost=effective_boost, config=self.config)
        )

    def stats(self) -> dict[str, int]:
        """Per-tier item counts plus a total.

        Useful for dashboards and for asserting "did the store actually
        prune anything?" in benchmarks (Phase 3).
        """
        counts: Counter[str] = Counter()
        for item in self.backend.list_all():
            counts[item.tier] += 1
        return {
            "short_term": counts.get("short_term", 0),
            "long_term": counts.get("long_term", 0),
            "cold": counts.get("cold", 0),
            "total": sum(counts.values()),
        }

    # ------------------------------------------------------------------
    # Phase 2: consolidation + forget log
    # ------------------------------------------------------------------

    def consolidate(self) -> dict[str, int]:
        """Run the four-step consolidation pipeline at ``now``.

        Pipeline (DESIGN.md §3, §6):

          1. Promotion   — short_term → long_term  (no log)
          2. Demotion    — long_term → cold        (no log)
          3. Dedup       — merge near-duplicates   (logs the loser)
          4. Cold expiry — delete cold past grace  (logs each deletion)

        Each planner reads the current backend state and proposes
        changes; the store applies them in order. Returns a small dict
        of action counts so callers can assert what happened.
        """
        now = self._clock()

        # Step 1: promotions
        items = list(self.backend.list_all())
        promo = plan_promotions(items, now=now, config=self.config)
        for _, new in promo.updates:
            self.backend.put(new)

        # Step 2: demotions
        items = list(self.backend.list_all())
        demo = plan_demotions(items, now=now, config=self.config)
        for _, new in demo.updates:
            self.backend.put(new)

        # Step 3: dedup of long-term items. Each merge produces a
        # backend.put(winner_new), a backend.delete(loser.id), and a
        # ForgetLogEntry tagged with the winner id.
        items = list(self.backend.list_all())
        dedup = plan_dedup_pairs(items, config=self.config)
        for _, winner_new, loser in dedup.merges:
            self.backend.put(winner_new)
            self._log_deletion(
                loser,
                now=now,
                reason=REASON_MERGED,
                merged_into_id=winner_new.id,
            )
            self.backend.delete(loser.id)

        # Step 4: cold expiry. Each deletion gets a ForgetLogEntry.
        items = list(self.backend.list_all())
        exp = plan_cold_expirations(items, now=now, config=self.config)
        for item in exp.deletions:
            self._log_deletion(item, now=now, reason=REASON_COLD_EXPIRED)
            self.backend.delete(item.id)

        return {
            "promoted": len(promo.updates),
            "demoted": len(demo.updates),
            "merged": len(dedup.merges),
            "expired": len(exp.deletions),
        }

    def forget_log(self) -> ForgetLog:
        """Return the store's append-only ForgetLog.

        The same instance is returned on every call so callers can
        iterate it incrementally without worrying about staleness.
        """
        return self._forget_log

    def _log_deletion(
        self,
        item: MemoryItem,
        *,
        now: datetime,
        reason: str,
        merged_into_id: str | None = None,
    ) -> None:
        """Append a ForgetLogEntry for ``item`` and write nothing else.

        Centralized so every deletion goes through the same code path —
        that's what keeps the "exactly one entry per deleted item"
        invariant auditable.
        """
        entry = ForgetLogEntry(
            memory_id=item.id,
            content=item.content,
            importance_score=item.importance_score,
            age_seconds=(now - item.created_at).total_seconds(),
            last_accessed_at=item.last_accessed_at,
            reason=reason,
            deleted_at=now,
            merged_into_id=merged_into_id,
        )
        self._forget_log.append(entry)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_backend(backend: StorageBackend | str | None) -> StorageBackend:
        """Accept either a backend instance or a short string name.

        Strings are a convenience for the common case; explicit
        instances are how you pass a custom path, a real DB
        connection, or a custom backend class. Supported names:
        ``"memory"``, ``"sqlite"``, ``"sqlite:<path>"``.
        """
        if backend is None:
            return InMemoryBackend()
        if isinstance(backend, str):
            from lethe.backends.sqlite_backend import SQLiteBackend
            if backend == "memory":
                return InMemoryBackend()
            if backend == "sqlite":
                return SQLiteBackend("lethe.db")
            if backend.startswith("sqlite:"):
                return SQLiteBackend(backend[len("sqlite:"):])
            raise ValueError(
                f"unknown backend name {backend!r}; expected 'memory', "
                f"'sqlite', 'sqlite:<path>', or a StorageBackend instance"
            )
        return backend

    @staticmethod
    def _default_clock() -> datetime:
        # ``datetime.now(timezone.utc)`` is correct for production. We
        # always return a tz-aware datetime so downstream code never has
        # to deal with naive/aware arithmetic.
        return datetime.now(timezone.utc)