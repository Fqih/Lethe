# Lethe: Selective Memory for AI Agents

> A memory layer for AI agents that decides what's worth remembering — and, just as
> importantly, what's worth forgetting.

## 1. Problem Statement

Most agent memory systems today follow the same pattern: embed everything, dump it
into a vector store, retrieve top-k by similarity. This works for a demo, but it has
two problems that show up the moment an agent runs for weeks instead of minutes:

1. **Unbounded growth.** Every interaction adds vectors. Nothing is ever removed.
   Retrieval quality degrades as noise accumulates — old, irrelevant, or superseded
   facts compete with current ones during similarity search.
2. **No notion of importance.** A one-off remark ("it's raining today") and a durable
   fact ("the client's fiscal year ends in March") are stored identically. There's no
   mechanism to tell them apart over time.

Humans don't remember by keeping everything — we remember by forgetting selectively.
Lethe applies that idea to agent memory: every memory has a **score** that decays over
time unless reinforced by access, relevance, or explicit feedback. Low-score memories
are pruned or compressed. High-score memories persist and become cheaper to retrieve
because the index stays small and relevant.

## 2. Goals / Non-Goals

**Goals**
- A pluggable memory layer that can sit behind any agent framework (or none).
- A scoring/decay policy that is transparent, tunable, and explainable — not a black box.
- Measurable improvement over "store everything" on a long-running-agent benchmark:
  smaller index, equal or better retrieval precision, lower retrieval latency.
- Storage-backend agnostic core (works with an in-memory dict for demos, SQLite +
  FAISS/Chroma for anything real).

**Non-Goals**
- Not a general-purpose vector database. Lethe wraps a backend; it doesn't replace one.
- Not a RAG framework for documents. This is about *episodic/interaction* memory, not
  static knowledge bases.
- Not trying to perfectly replicate human memory science — the decay model is inspired
  by it, not a faithful simulation.

## 3. Core Concepts

Every memory item moves through a lifecycle:

```
capture → score → [reinforce | decay] → consolidate → retrieve → (eventually) forget
```

- **Capture**: an interaction (fact, tool result, user statement) is turned into a
  candidate memory item.
- **Score**: an initial importance score is assigned based on heuristics (see §6).
- **Reinforce**: every time a memory is retrieved and used, its score goes up.
- **Decay**: on a schedule (or lazily, on read), unused memories lose score over time.
- **Consolidate**: periodically, near-duplicate memories are merged, and very-low-score
  memories are demoted from "long-term" to "cold storage" or deleted outright.
- **Forget**: below a hard threshold, a memory is deleted. This is logged (see §7 audit
  log) so forgetting is auditable, not silent data loss.

## 4. Architecture

```mermaid
flowchart LR
    A[Agent / Tool Loop] -->|writes| B(Memory Capture)
    B --> C[Scorer]
    C --> D[(Short-Term Buffer)]
    D -->|consolidation job| E[(Long-Term Store)]
    E --> F[Retriever]
    F -->|context| A
    F -->|reinforcement signal| C
    G[Decay Policy] -.periodic.-> D
    G -.periodic.-> E
    E -->|below threshold| H[Forget Log]
```

- **Memory Capture**: thin hook that turns raw agent I/O into `MemoryItem` objects.
- **Scorer**: computes/updates importance score using pluggable strategies.
- **Short-Term Buffer**: per-session, ephemeral, cheap. Most captured items live and
  die here without ever reaching long-term storage.
- **Consolidation Job**: promotes short-term items that cross a score threshold into
  long-term storage; merges near-duplicates; runs on a schedule or after N interactions.
- **Long-Term Store**: durable, backed by a pluggable storage adapter.
- **Decay Policy**: pure function(s) applied to scores over time; swappable.
- **Retriever**: semantic search + score-based re-ranking; retrieval itself is a
  reinforcement signal fed back to the Scorer.
- **Forget Log**: append-only log of what was deleted and why (score, age, last access)
  — this is what makes forgetting demonstrable and debuggable rather than silent.

## 5. Data Model

```python
@dataclass
class MemoryItem:
    id: str
    content: str
    embedding: list[float]
    created_at: datetime
    last_accessed_at: datetime
    access_count: int
    importance_score: float          # 0.0 - 1.0, decays over time
    source_session_id: str
    tags: list[str]                  # e.g. ["explicit_feedback", "fact", "preference"]
    tier: Literal["short_term", "long_term", "cold"]
```

## 6. Scoring & Decay Algorithm

Initial score on capture is a weighted combination:

```
score_0 = w1 * recency_bias + w2 * source_signal + w3 * explicit_feedback
```

Where `source_signal` is a heuristic based on content type (e.g. a tool-returned fact
scores higher than a passing conversational remark), and `explicit_feedback` lets the
agent (or user) mark something as important (e.g. "remember this").

Decay over time (exponential, tunable half-life):

```
score(t) = score_0 * access_count_bonus * e^(-λ * (t - last_accessed_at))
```

Reinforcement on retrieval:

```
score_new = min(1.0, score_old + reinforcement_rate * relevance_at_retrieval)
```

Thresholds:
- `score < promote_threshold` → stays in short-term buffer, eventually expires
- `score >= promote_threshold` → promoted to long-term store
- `score < forget_threshold` (in long-term) → demoted to cold storage, then deleted
  after a grace period (with an entry in the Forget Log)

All constants (`λ`, thresholds, weights) live in a single `DecayConfig` object so the
policy is transparent and swappable — this is the part worth demoing and explaining
in an interview: *why* these defaults, and what happens if you tune them differently.

## 7. API Design (sketch)

```python
from lethe import MemoryStore, DecayConfig

store = MemoryStore(backend="sqlite", decay_config=DecayConfig())

# capture
store.remember("Client's fiscal year ends in March", session_id="s1", tags=["fact"])

# retrieve (also reinforces retrieved items)
results = store.recall("when does the client's fiscal year end?", k=5)

# explicit feedback
store.mark_important(memory_id="...", boost=0.5)

# maintenance (can be run on a schedule / background thread)
store.consolidate()
store.run_decay()

# introspection — this is the demo-able part
store.stats()          # -> {short_term: 42, long_term: 118, cold: 9, forgotten_total: 301}
store.forget_log(limit=20)
```

## 8. Storage Backends

- `InMemoryBackend` — default, zero setup, for demos and tests.
- `SQLiteBackend` — durable, single-file, good enough for a solo/small project.
- `VectorBackend` (FAISS or Chroma, pluggable) — for semantic search at scale.

Backend is an interface (`StorageBackend` ABC); swapping backends should not require
touching the Scorer, Decay Policy, or Retriever.

## 9. Framework Integration

Lethe should not require adopting a specific agent framework. Ship:
- A framework-agnostic core (works with raw LLM API calls).
- A thin adapter for LangGraph (as a node) and one for a simple custom agent loop,
  as reference integrations — not because Lethe depends on them.

## 10. Benchmark & Evaluation Design

This is the part that makes the project defensible with numbers, not just a demo:

1. **Synthetic long-running-agent simulation**: generate N days of simulated
   interactions (mix of durable facts, noise, and repeated questions).
2. **Metrics tracked over simulated time**:
   - Memory store size (short-term + long-term) vs. a naive "store everything" baseline
   - Retrieval precision/recall on held-out questions about durable facts
   - Retrieval latency as store size grows
   - False-forget rate (did it forget something it shouldn't have?)
3. **Baseline comparison**: Lethe vs. "store everything, no decay" vs. "fixed-size FIFO
   eviction" (a naive alternative).
4. Output: a simple report (markdown or HTML) with charts — this becomes the
   headline evidence in the README ("40% smaller index, no drop in recall, over a
   simulated 30-day run").

## 11. Repository Structure

```
lethe/
├── lethe/
│   ├── __init__.py
│   ├── memory_item.py
│   ├── scorer.py
│   ├── decay.py
│   ├── store.py              # MemoryStore, orchestrates buffer/long-term/consolidation
│   ├── retriever.py
│   ├── backends/
│   │   ├── base.py
│   │   ├── in_memory.py
│   │   ├── sqlite_backend.py
│   │   └── vector_backend.py
│   └── integrations/
│       ├── langgraph_adapter.py
│       └── simple_agent_adapter.py
├── benchmark/
│   ├── simulate.py
│   ├── metrics.py
│   └── run_benchmark.py
├── examples/
│   └── long_running_agent_demo.py
├── tests/
├── docs/
│   └── DESIGN.md              (this file)
├── pyproject.toml
└── README.md
```

## 12. Roadmap / Milestones

- **M1 — Core loop working (week 1)**: `MemoryItem`, in-memory backend, basic
  scorer + decay, `remember()` / `recall()` working end to end with tests.
- **M2 — Consolidation + forgetting (week 2)**: promotion/demotion logic, Forget Log,
  SQLite backend.
- **M3 — Benchmark (week 3)**: simulation harness, baseline comparisons, first
  real numbers.
- **M4 — Polish for portfolio (week 4)**: README with charts, one framework adapter,
  a short write-up ("why forgetting matters for agent memory") as a blog post/companion doc.

## 13. Tech Stack

- Python 3.11+
- `numpy` for scoring math
- `sqlite3` (stdlib) for the durable backend
- `sentence-transformers` or an OpenAI/Anthropic embedding call for embeddings
  (pluggable, not hardcoded)
- `faiss-cpu` or `chromadb` optional extra for the vector backend
- `pytest` for tests
- `matplotlib` or `plotly` for benchmark charts

## 14. Success Metrics (Portfolio Angle)

What should be true when this is "done enough to show":
- A README with a single chart showing memory size over simulated time: naive
  approach growing linearly forever vs. Lethe plateauing.
- A one-paragraph, precise explanation of the decay formula and why the constants
  were chosen the way they were.
- A short companion write-up you can talk through in an interview in under 5 minutes,
  including one deliberate trade-off you made and why.
