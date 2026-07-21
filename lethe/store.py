"""MemoryStore: the orchestration layer (DESIGN.md §4).

The store is glue. It does not score, decay, embed, or store raw bytes
itself — it composes ``Scorer``, ``decay``, ``Embedder``, a
``StorageBackend``, and a ``RetentionPolicy`` (DESIGN2.md). That
separation is what makes the whole system testable: each component
can be swapped without touching the others.

Public surface (DESIGN.md §7 + DESIGN2.md §7):

    store.remember(content, session_id=, tags=) -> MemoryItem
    store.recall(query, k=5)                  -> list[MemoryItem]
    store.mark_important(memory_id, boost=)   -> None
    store.stats()                             -> dict[str, int]
    store.consolidate()                       -> dict[str, int]
    store.forget_log()                        -> ForgetLog
"""

from __future__ import annotations

import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Callable

from lethe.backends.base import StorageBackend
from lethe.backends.in_memory import InMemoryBackend
from lethe.consolidation import (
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
from lethe.retention.base import RetentionPolicy
from lethe.retention.score_decay import ScoreDecayPolicy
from lethe.scorer import initial_score, mark_important as scorer_mark_important
from lethe.scorer import reinforce as scorer_reinforce
from lethe.scorer import source_signal_for_tags


# Reason recorded in the Forget Log when a non-ScoreDecay policy evicts.
# The "eviction policy" suffix makes it easy to grep the log and see which
# strategy produced each deletion — useful for debugging.
def _reason_for_policy(policy_name: str) -> str:
    return f"retention_policy:{policy_name}"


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
        retention_policy: RetentionPolicy | None = None,
        capacity: int | None = None,
    ) -> None:
        if retention_policy is not None and decay_config is not None:
            # The two are mutually exclusive: decay_config implies
            # ScoreDecayPolicy, and passing both would silently pick one.
            raise ValueError(
                "decay_config and retention_policy are mutually exclusive; "
                "pass one or the other, not both"
            )
        self.backend = self._resolve_backend(backend)
        # ``self.config`` is kept around for the existing API (so
        # ``store.config`` still works for backward-compat callers).
        # When a custom retention_policy is given, we still build a
        # default DecayConfig — it's only consulted by the consolidation
        # promote/demote planners for the threshold values; for
        # policies without a continuous score those planners no-op.
        self.config = decay_config if decay_config is not None else DecayConfig()
        if retention_policy is None:
            retention_policy = ScoreDecayPolicy(self.config)
        self.retention_policy = retention_policy
        self.capacity = capacity  # None means "no cap"; some policies ignore this.

        self.embedder: Embedder = (
            embedder if embedder is not None else HashFakeEmbedder()
        )
        self._clock: Callable[[], datetime] = (
            clock if clock is not None else self._default_clock
        )
        # The ForgetLog is owned by the store, not the backend. Backends
        # store memories; the log stores the *history* of their deletion.
        # Default is the in-memory variant; pass a SQLiteForgetLog for
        # durability across restarts.
        self._forget_log = forget_log if forget_log is not None else InMemoryForgetLog()

        # Issue #5: optional eviction hooks. Each callable is invoked
        # once per deletion (cold-expiry or merge-loser) with the
        # ForgetLogEntry. Multiple hooks are supported; order matches
        # the registration order. Use for external audit logs, webhooks,
        # analytics — anything that needs to react to forgetting without
        # subclassing the store. Backward-compatible: no hook by
        # default, behavior unchanged.
        self._eviction_hooks: list[Callable[[ForgetLogEntry], None]] = []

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
            (cosine_similarity(query_vec, item.embedding), item) for item in items
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = scored[:k]

        now = self._clock()
        reinforced: list[MemoryItem] = []
        for relevance, item in top:
            bumped = scorer_reinforce(
                item, relevance=relevance, config=self.config, now=now
            )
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
        """Run the consolidation pipeline at ``now`` (DESIGN2.md §7).

        Pipeline (DESIGN.md §3, §6; DESIGN2.md §7):

          1. Promotion   — short_term → long_term  (no log)
                            Driven by ``policy.score(item, now)``
                            compared against ``self.config.promote_threshold``.
                            Policies whose ``score()`` returns ``None``
                            (FIFO/LRU/LFU/TTL/LIFO) skip this step.
          2. Demotion    — long_term → cold        (no log)
                            Same ``score_fn`` pattern.
          3. Dedup       — merge near-duplicates   (logs the loser)
                            Always runs (cosine-based, no score needed).
          4. Prune       — delete via ``policy.select_for_eviction``
                            (logs each deletion).

        Each step reads the current backend state and proposes
        changes; the store applies them in order. Returns a small dict
        of action counts so callers can assert what happened.

        For the prune step, the candidate set and ``capacity``
        argument to ``select_for_eviction`` depend on the policy:

          - ScoreDecayPolicy: candidates are cold-tier items;
            ``capacity=0`` evicts everything eligible (cold past grace).
          - TTLPolicy: candidates are all items; the policy filters
            internally; ``capacity=0`` evicts everything past max_age.
          - FIFO / LRU / LFU / LIFO: candidates are all items;
            ``capacity=self.capacity`` (or ``len(items)`` if no cap
            was set, which evicts nothing).
        """
        now = self._clock()
        policy = self.retention_policy

        def score_fn(item, t):
            return policy.score(item, t)

        # Step 1: promotions (no-op if policy.score returns None)
        items = list(self.backend.list_all())
        promo = plan_promotions(
            items,
            now=now,
            config=self.config,
            score_fn=score_fn,
        )
        for _, new in promo.updates:
            self.backend.put(new)

        # Step 2: demotions (no-op if policy.score returns None)
        items = list(self.backend.list_all())
        demo = plan_demotions(
            items,
            now=now,
            config=self.config,
            score_fn=score_fn,
        )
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

        # Step 4: prune via the retention policy.
        items = list(self.backend.list_all())
        candidates, capacity = self._eviction_inputs(items, now=now)
        evict_ids = policy.select_for_eviction(
            candidates,
            capacity=capacity,
            now=now,
        )
        items_by_id = {i.id: i for i in candidates}
        expired = 0
        for evict_id in evict_ids:
            item = items_by_id.get(evict_id)
            if item is None:
                continue
            reason, score_override = self._eviction_reason_and_score(policy)
            # Sentinel: "item_score" means use the item's stored score.
            # None means the policy has no score and we log None.
            score_for_log = (
                item.importance_score
                if score_override == "item_score"
                else score_override
            )
            self._log_deletion(
                item,
                now=now,
                reason=reason,
                importance_score=score_for_log,
            )
            self.backend.delete(item.id)
            expired += 1

        return {
            "promoted": len(promo.updates),
            "demoted": len(demo.updates),
            "merged": len(dedup.merges),
            "expired": expired,
        }

    # ------------------------------------------------------------------
    # Phase 2.5 / Step 8 internals: policy-driven eviction
    # ------------------------------------------------------------------

    def _eviction_inputs(
        self,
        items: list[MemoryItem],
        *,
        now: datetime,
    ) -> tuple[list[MemoryItem], int]:
        """Compute (candidates, capacity) for ``select_for_eviction``.

        Different policies have different "what does evictable mean"
        semantics:

          - ScoreDecayPolicy: only cold-tier items are eviction
            candidates. ``capacity=0`` evicts everything eligible.
          - TTLPolicy: all items are candidates; the policy filters
            by max_age internally. ``capacity=0`` evicts everything
            past max_age.
          - FIFO / LRU / LFU / LIFO: all items are candidates; the
            policy uses capacity to decide how many to drop.

        For non-ScoreDecay policies, ``capacity`` is the configured
        ``self.capacity`` (or the current size, which evicts nothing).
        """
        from lethe.retention.score_decay import ScoreDecayPolicy
        from lethe.retention.ttl import TTLPolicy

        policy = self.retention_policy
        if isinstance(policy, ScoreDecayPolicy):
            candidates = [i for i in items if i.tier == "cold"]
            return candidates, 0
        if isinstance(policy, TTLPolicy):
            return list(items), 0
        # Capacity-based policies.
        if self.capacity is None:
            # No cap → no eviction (would otherwise evict everything).
            return [], 0
        return list(items), self.capacity

    @staticmethod
    def _eviction_reason_and_score(
        policy: RetentionPolicy,
    ) -> tuple[str, float | None]:
        """Forget-Log ``(reason, importance_score)`` for a policy eviction.

        ``REASON_COLD_EXPIRED`` is the historical label for ScoreDecay
        cold-tier expiry; we keep it for backward compatibility. Other
        policies get a ``retention_policy:<name>`` reason so the log
        is greppable by strategy.

        ``importance_score`` is ``None`` for policies that don't
        produce a continuous importance number (FIFO/LRU/LFU/TTL/LIFO),
        and the special sentinel ``"item_score"`` (a string) for
        ScoreDecayPolicy — meaning "use the item's stored score". This
        avoids inventing a number for policies that don't define one,
        per DESIGN2.md §8.
        """
        from lethe.retention.score_decay import ScoreDecayPolicy

        if isinstance(policy, ScoreDecayPolicy):
            return REASON_COLD_EXPIRED, "item_score"
        return f"retention_policy:{policy.name}", None

    def forget_log(self) -> ForgetLog:
        """Return the store's append-only ForgetLog.

        The same instance is returned on every call so callers can
        iterate it incrementally without worrying about staleness.
        """
        return self._forget_log

    # ------------------------------------------------------------------
    # Phase 5 / Issue #5: eviction hooks
    # ------------------------------------------------------------------

    def add_eviction_hook(self, hook: Callable[[ForgetLogEntry], None]) -> None:
        """Register a callable to fire on every eviction.

        The hook is invoked once per ``_log_deletion`` call with the
        ``ForgetLogEntry`` that was just logged. Multiple hooks may
        be registered; they fire in registration order.

        Hook exceptions are not caught — a buggy hook is a real bug
        that the caller should fix. (If you need isolation, wrap your
        hook in a try/except yourself.)

        Use cases:
          - Webhook on every forget (notify an external audit system)
          - Live UI dashboard of "what was just forgotten"
          - Custom persistence (in addition to the in-process ForgetLog)

        Example::

            store.add_eviction_hook(lambda e: print(f"forgot {e.memory_id}"))
        """
        self._eviction_hooks.append(hook)

    def _log_deletion(
        self,
        item: MemoryItem,
        *,
        now: datetime,
        reason: str,
        merged_into_id: str | None = None,
        importance_score: float | None = None,
    ) -> None:
        """Append a ForgetLogEntry for ``item`` and fire any hooks.

        Centralized so every deletion goes through the same code path —
        that's what keeps the "exactly one entry per deleted item"
        invariant auditable. Hooks fire AFTER the ForgetLog append, so
        a hook that reads ``self.forget_log()`` will see the entry.

        ``importance_score`` is recorded as-is — pass the item's stored
        score for score-having policies, or ``None`` explicitly for
        policies that have no continuous importance number (DESIGN2.md
        §8, "no fabricated scores" rule).
        """
        entry = ForgetLogEntry(
            memory_id=item.id,
            content=item.content,
            importance_score=importance_score,
            age_seconds=(now - item.created_at).total_seconds(),
            last_accessed_at=item.last_accessed_at,
            reason=reason,
            deleted_at=now,
            merged_into_id=merged_into_id,
        )
        self._forget_log.append(entry)
        for hook in self._eviction_hooks:
            hook(entry)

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
                return SQLiteBackend(backend[len("sqlite:") :])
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
