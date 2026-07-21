# Post-Phase-5 Analysis: Where Lethe is now and what would make it production-ready

This is a follow-up to the Phase 5 (pluggable retention policies) and
the issues #2/#4/#5 work. The library is now feature-complete for its
original problem statement ("selective memory for AI agents"). Below is
an honest assessment of what's missing for real production use and the
features I'd recommend next, ordered by impact-to-effort ratio.

---

## Current state (recap)

- **Core**: `MemoryStore` with 7 retention policies + `PinnedOverlay`
- **Storage**: `InMemoryBackend` and `SQLiteBackend`
- **Embedders**: `HashFakeEmbedder` (default) and `SentenceTransformersEmbedder` (optional)
- **Eviction hooks**: callback per deletion for audit/webhooks
- **Integration**: `LangGraph` adapter (reference)
- **Benchmark**: 4 workloads × 6 policies, ~5s per 3-seed run
- **Test count**: 334 passed, 1 skipped (the embedder integration)

This is solid. The library does what it says on the tin. But "what it
says on the tin" is still a library, not a production agent memory
system. The gap below is real but not enormous.

---

## Top recommendations, ranked

### 1. Async API (HIGH IMPACT, MODERATE EFFORT)

The entire `MemoryStore` is synchronous. Modern agent frameworks
(LangGraph, MCP, FastAPI) are async-first. Today a user has to wrap
each `MemoryStore` call in `asyncio.to_thread` to drop Lethe into an
async graph — and `recall()` does an O(N) scan that blocks the event
loop on every query.

What it looks like:
- `async def arecall(query, k)` / `async def aremember(content, ...)`
- `async def aconsolidate()` / `async def amark_important(...)`
- `async def astream(query)` for streaming top-k results as they're computed
- Optional: `lethe.async_store.AsyncMemoryStore` wrapper that mirrors
  the sync API but awaits internally

Impact: **blocker** for any production deployment that uses async
frameworks. Without this, every Lethe call in an async graph runs in
a thread pool and the user pays 10-100× latency.

Effort: moderate. The synchronous implementation is straightforward
to wrap. The only subtle bit is the SQLite backend — `aiosqlite`
would be needed for true async I/O on the SQLite path.

### 2. Recall filters (HIGH IMPACT, LOW EFFORT)

`recall(query, k)` returns top-k by cosine similarity. Period. You can't
ask "give me the top-3 durable facts" or "give me only items tagged
'fact' from the last hour". Today you fetch top-k and filter in Python
client-side.

What it looks like:
- `recall(query, k, *, tags=["fact"], tier="long_term", since=..., until=..., session_id=...)`
- Pre-filter candidates before scoring — cheap and obvious win
- A `recall_with_filters()` form for clarity

Impact: immediately useful for any agent that wants "contextual" memory
(not just closest-by-similarity). Removes the awkward "get top 50, then
filter to 5" pattern.

Effort: low. Add filters to `recall()`, push them into the backend
pre-filter step, document the new signature.

### 3. Bulk operations (HIGH IMPACT, LOW EFFORT)

`remember()` and `recall()` are one-at-a-time. If an agent has a
batch of 200 items to ingest (e.g., a conversation summary, a code
diff, a document chunked into pieces), it has to call `remember()`
200 times. Same for `recall()` over many parallel queries.

What it looks like:
- `remember_many([(content, session_id, tags), ...]) -> list[MemoryItem]`
- `recall_many([(query, k), ...]) -> list[list[MemoryItem]]`
- Batch scoring inside the backend (SQLite can do multi-row INSERTs)
- A single `consolidate()` already does batch work — extend the pattern

Impact: 10-100× faster ingest paths; enables agents that ingest
documents or conversation histories in bulk.

Effort: low. The backend layer already supports batch operations; the
public API just needs the multi-arity surface.

### 4. Recall ranking strategies beyond cosine (MEDIUM IMPACT, MODERATE EFFORT)

`recall()` ranks by cosine similarity alone. Real retrieval has
multiple signals:
- **Recency boost** — recently-accessed items should rank higher
- **MMR (maximal marginal relevance)** — diversify top-k so you don't
  return 10 near-duplicates of the same fact
- **Importance boost** — items with high stored importance_score
  should rank higher
- **Hybrid scoring** — `final = α·cosine + β·recency_score + γ·importance`

What it looks like:
- `MemoryStore(..., ranker=Ranker())` parameter
- Default `CosineRanker` (current behavior)
- `RecencyBoostRanker`, `MMRRanker`, `WeightedHybridRanker` as built-ins
- Ranker is a Protocol like RetentionPolicy — pluggable

Impact: large for retrieval quality. MMR alone often gives +10-20%
on user-perceived relevance by killing the duplicate-fact problem.

Effort: moderate. Each ranker is small (10-30 lines) but there are
several of them and the interaction with the existing recall flow
needs careful design (ranker operates on the candidate set before
top-k).

### 5. Schema migration for the SQLite backend (MEDIUM IMPACT, MODERATE EFFORT)

The SQLite schema has been changing over the project's life. Phase 5
added `cold_since`. Anyone with an existing DB from Phase 3 would get
a `sqlite3.OperationalError: no such column: cold_since` on first
access. The current code has no migration story.

What it looks like:
- A `schema_version` table storing the current version
- Migration functions named `migrate_v1_to_v2(...)` etc., one per change
- A `migrate()` function run on store open that applies pending migrations
- Documented in DESIGN.md how to add a new migration

Impact: real durability story. Without it, every schema change is a
breaking change for existing users.

Effort: moderate. Most of the work is the migration function shape
and the test infrastructure to apply old migrations against a fixture
DB.

### 6. Multi-tenant namespacing (MEDIUM IMPACT, HIGH EFFORT)

Single `MemoryStore` instance = single tenant. Real apps need
isolation: agent A's memory must not leak into agent B's recall.
Currently the only isolation mechanism is `session_id` (which is
just a tag, not enforced anywhere).

What it looks like:
- `MemoryStore(tenant="alice")` parameter
- Every backend key is prefixed with the tenant
- `forget_log()` and `stats()` are per-tenant
- Optional shared namespace for system-level facts

Impact: unblocks SaaS deployments and any agent fleet sharing one DB.

Effort: high. Touches every backend (`InMemoryBackend`, `SQLiteBackend`,
future `VectorBackend`), the consolidation logic, and the benchmark
suite. Realistically a half-week of focused work plus a thoughtful
naming story.

---

## Lower priority / more research needed

### 7. Background decay worker
Currently decay happens lazily in `score_fn` / `consolidate()`. A
real production deployment probably wants a worker thread or task
that runs decay on a timer without being driven by `consolidate()`
calls. Useful but not blocking.

### 8. Memory observability
`stats()` is basic. No "hottest items", no "stale items", no score
distribution, no time-series size. A real dashboard would want this.
Would also enable an "auto-tune" feature that watches the
distribution and suggests config changes.

### 9. LLM-based scoring
Replace `source_signal_for_tags` heuristic with an actual LLM call
("rate the importance of this memory on a 0-1 scale"). High value
for sophisticated agents; expensive (latency + cost); needs a
provider-pluggable design.

### 10. Composite policies
`PinnedOverlay` wraps one policy. There's no way to say "evict if
LFU rank < threshold AND TTL > 1 day". A composite policy
(`AndPolicy`, `OrPolicy`) would round out the policy toolkit.

### 11. Compression / summarization
For long-running agents, the index fills up with near-duplicate
chatter ("user said yes", "user said yeah", "user agreed"). A periodic
summarization pass that merges near-duplicates into a single canonical
record would shrink the index without losing signal.

### 12. Schema migration tooling / data export-import
Round-trip the whole store as a portable file (JSON, parquet).
Useful for backup, sharing, evaluation-set construction.

### 13. Real vector backend
For >10k items the O(N) cosine scan in `recall()` becomes the
bottleneck. A FAISS or Chroma backend would push this to O(log N).
Already covered by closed issue #3.

### 14. MCP / plugin integration
Already covered by closed issue #6.

---

## What I would NOT add

- **A web UI / dashboard.** Lethe is a library, not a service. The
  README already says so. Dashboards belong in user code.
- **A query DSL.** The Python API is already expressive enough; a
  DSL adds surface area without buying much.
- **Multi-tenancy at the SQL level (schemas, row-level security).**
  Already covered by recommended item #6; the namespace-level approach
  is sufficient for the target use case.

---

## Suggested order of work

1. **Async API (#1)** — unblocks every async framework user
2. **Recall filters (#2)** — immediate practical value, small change
3. **Bulk operations (#3)** — scaling win
4. **Schema migration (#5)** — durability; do this before more
   schema changes pile up
5. **Recall ranking strategies (#4)** — quality improvement
6. **Multi-tenant namespacing (#6)** — when there's a real SaaS user
