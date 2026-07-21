# PLANNING: Lethe — Pluggable Retention Policies

## 0. Context and how to use this document

This is an **addition to an existing, working library** (Lethe), not a
greenfield build. Before writing any code, inspect the real repository:
`MemoryStore`, `DecayConfig`, the storage backend protocol, the embedder
protocol, the consolidation pass, and the Forget Log implementation. Where
this document's illustrative code differs from the real code's actual class
or field names, **the real code wins** — update this document's examples
mentally as you go, but do not change the documented *behavioral*
requirements without flagging it explicitly in your final report.

## 1. Problem statement

Today, `DecayConfig` bakes one opinion — exponential half-life decay with
reinforcement on access — into the only retention behavior `MemoryStore`
can have. That policy is a reasonable default, but it is not the right
choice for every use case:

- A compliance-sensitive deployment may need memories gone after a fixed
  time no matter how "important" they scored.
- An interactive assistant may care almost entirely about recency, not a
  blended score.
- A shared knowledge base may care almost entirely about how often
  something is asked for, not how recently.
- Some memories (a user's stated identity, a permanent preference) should
  never be evicted by any scoring rule at all.

Lethe should let the caller choose the retention behavior that matches
their workload, while keeping the score-decay behavior as the sensible
default for anyone who doesn't choose.

## 2. Non-goals for this phase

- No change to `StorageBackend`, `Embedder`, or the MCP/plugin work
  discussed separately — those are out of scope here.
- No real embedding model integration.
- No breaking change to the existing public API. Code written against
  today's README quickstart (`MemoryStore(backend=..., decay_config=...)`)
  must keep working, unmodified, after this change.
- Do not touch near-duplicate merge/dedup logic's *matching* behavior —
  only which items get evicted and why is in scope, not how duplicates are
  detected.

## 3. Guiding principles (continuing Lethe's existing voice)

1. Honest benchmark numbers over impressive-looking ones — same discipline
   as the existing FIFO-vs-Lethe-vs-Naive table and its embedder caveat.
2. No fabricated scores. If a policy has no continuous importance number
   (FIFO, LIFO, TTL), the Forget Log records that explicitly rather than
   inventing one.
3. Backward compatibility is not optional. This is a public library;
   existing callers must not need to change a line.
4. Every new policy earns its place in the README's recommendation table
   with a benchmark number, not just a description.

## 4. `RetentionPolicy` protocol

Introduce a protocol that captures everything a policy needs to decide what
survives:

```python
from typing import Protocol
from datetime import datetime

class RetentionPolicy(Protocol):
    def on_capture(self, memory: MemoryRecord, now: datetime) -> None:
        """Called once when a memory is first stored."""

    def on_access(self, memory: MemoryRecord, now: datetime) -> None:
        """Called whenever a memory is returned by recall()."""

    def score(self, memory: MemoryRecord, now: datetime) -> float | None:
        """A continuous importance number if the policy has one, else None.
        Used for logging/inspection only — eviction decisions come from
        select_for_eviction, not from comparing these scores externally."""

    def select_for_eviction(
        self,
        candidates: list[MemoryRecord],
        capacity: int,
        now: datetime,
    ) -> list[MemoryId]:
        """Return the IDs that should be removed to bring the store back
        under `capacity`, given the current candidate set. May return an
        empty list if nothing needs to go."""
```

Adjust field/type names to match the real `MemoryRecord`/`MemoryId` (or
equivalent) types already in the codebase.

## 5. Required policy implementations

Each is a small, independently testable class implementing
`RetentionPolicy`.

1. **`ScoreDecayPolicy`** — wraps today's existing decay/reinforcement math
   verbatim. This is the refactor step that proves the abstraction doesn't
   change existing behavior. Becomes the default.
2. **`FIFOPolicy`** — evicts oldest-captured-first. `score()` returns
   negative age (or `None` if the codebase doesn't want an FIFO "score" —
   your call, document the choice).
3. **`LIFOPolicy`** — evicts newest-captured-first. Implement and benchmark
   it honestly. State plainly in the README that this is included as a
   documented technique, not a general recommendation — it is expected to
   perform worse than every other policy on durable-fact retention, and the
   benchmark should show that rather than hide it.
4. **`LRUPolicy`** — evicts least-recently-*accessed* first (uses
   `on_access` to track last-access time; capture also counts as an
   initial access).
5. **`LFUPolicy`** — evicts least-frequently-accessed first, with ties
   broken by age (oldest of the tied group goes first). Track access
   counts via `on_access`.
6. **`TTLPolicy`** — hard expiry after a fixed `max_age` regardless of
   access or importance. Memories past `max_age` are always eviction
   candidates ahead of anything within the window; within-window ordering
   can fall back to insertion order.

## 6. Pinning — a wrapper, not a seventh policy

Implement pinning as a decorator around any `RetentionPolicy`, not as its
own strategy:

```python
class PinnedOverlay:
    def __init__(self, inner: RetentionPolicy, is_pinned: Callable[[MemoryRecord], bool]):
        ...
```

`select_for_eviction` on the overlay filters pinned memories out of the
candidate set before delegating to `inner`. This keeps "never forget this"
orthogonal to whichever base policy is active, and avoids duplicating
eviction logic six times.

## 7. `MemoryStore` integration

- Add `retention_policy: RetentionPolicy | None = None` to the
  constructor.
- If `retention_policy` is not given, keep constructing
  `ScoreDecayPolicy(decay_config or DecayConfig())` exactly as today —
  this is the backward-compatibility path and must have a regression test.
- If both `retention_policy` and `decay_config` are given, raise a clear
  `ValueError` rather than silently picking one.
- Route the consolidation pass's promote/demote/merge/prune step through
  `retention_policy.select_for_eviction()` for the "prune" part only.
  Promotion/demotion/dedup-merge logic stays as-is, calling
  `retention_policy.score()` where it currently calls into `DecayConfig`
  math, tolerating `None` where a policy has no score.

## 8. Forget Log compatibility

Every eviction, regardless of policy, must still append one Forget Log
entry recording age and last-access time at removal. The `score` field is
`None` for policies that don't produce one (FIFO/LIFO/TTL) — document this
explicitly in DESIGN.md as an intentional gap, not a bug, consistent with
the project's existing "no silent data loss, but no fabricated numbers
either" stance.

## 9. Benchmark: comparison across all techniques

Extend the existing 30-day simulated benchmark (same synthetic workload,
same 3 seeds) to run against **every** registered policy, not just the
current Lethe/Naive/FIFO trio:

- Reuse the exact scenario generator already in `benchmark/`. Do not
  introduce a second, different synthetic workload — comparability depends
  on using the same one.
- For each policy, report: final store size, recall@1, recall@5,
  false-forget rate, mean retrieval latency — matching the existing table's
  columns exactly so it's a drop-in replacement, not a parallel table.
- In addition to the aggregate 30-day run, add **three labeled
  sub-scenarios** using the same generator with different access patterns,
  so the recommendation table has evidence behind it rather than intuition:
  1. *Durable-fact-heavy*: a workload where a small set of facts get
     queried steadily throughout the 30 days.
  2. *Recency-biased*: a workload where what's queried shifts session to
     session, favoring recently captured items.
  3. *High-frequency-skew*: a workload where a handful of items get
     queried far more often than everything else, spread across the whole
     window.
- Keep the existing honesty caveats (hash-fake embedder, directional not
  absolute numbers, 3-seed sample size stated next to every number).

## 10. README update

- Replace the current single benchmark table with the full multi-policy
  table (all policies × the aggregate scenario), keeping the existing
  caveat paragraph about the hash-fake embedder intact.
- Add the three sub-scenario tables, or a condensed summary of them if the
  full tables get unwieldy — use judgment, but don't lose the "why this
  policy for this workload" evidence.
- Add a **"Which policy should I use?"** section: one short paragraph per
  policy, with an explicit recommended-use-case and, where the benchmark
  shows it, an explicit non-recommendation (e.g. LIFO). Every claim in this
  section must trace back to a number in the tables above it — no
  unsupported recommendations.
- Do not shorten, remove, or contradict any existing README section
  (Quickstart, Architecture, What this isn't, Status).

## 11. Tests

- One shared, parametrized test suite run against every registered policy,
  asserting protocol-level invariants: a Forget Log entry is written for
  every eviction; `select_for_eviction` never returns more IDs than needed
  to reach capacity; pinned memories (via `PinnedOverlay`) are never
  returned by any inner policy's eviction list.
- Policy-specific behavior tests: FIFO evicts strictly oldest-first under a
  constructed candidate set with known timestamps; TTL evicts everything
  past `max_age` regardless of a high manually-set access count; LRU/LFU
  each have a test where the "obviously wrong" policy (e.g. plain FIFO)
  would pick a different eviction than they do, proving the distinction
  actually matters.
- A regression test asserting `MemoryStore(backend=..., decay_config=DecayConfig())`
  produces identical behavior to the pre-refactor code on a fixed scenario
  (e.g. same store size and same recall results after N operations).

## 12. Documentation

- `DESIGN.md`: add a section on the `RetentionPolicy` protocol, why pinning
  is a wrapper rather than a policy, and the Forget Log's `None`-score
  behavior for non-scoring policies.
- Docstrings on every policy class stating, in one sentence, its eviction
  rule and the workload it suits.

## 13. Quality gates

```bash
pytest
ruff check .
ruff format --check .
mypy <package path>       # match whatever the repo already runs
python benchmark/<comparison script> --seeds 3
```

All must pass before any policy is considered done.
