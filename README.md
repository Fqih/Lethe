# Lethe

**Selective memory for AI agents.**

Most agent memory systems keep every interaction forever, and the
index bloats with noise. Lethe scores memories by importance,
decays unused ones over time, reinforces retrieved ones, and prunes
the rest. The result is a memory layer that **stays small, stays
fast, and remembers what actually matters**.

![Benchmark chart: store size and recall over a 30-day simulated
agent session](benchmark/comparison_chart.png)

> Even at a *smaller* index than where Lethe naturally settles,
> a fixed-capacity FIFO baseline forgets **2.5× as many durable
> facts** as Lethe (53% vs 21% false-forget rate), while Lethe
> holds retrieval recall within 1.4% of an unbounded naive baseline.
> See [benchmark/RESULTS.md](benchmark/RESULTS.md) for the full
> numbers and methodology.

---

## Quickstart

```bash
git clone https://github.com/your-fork/lethe.git
cd lethe
pip install -e ".[benchmark]"
python examples/phase1_quickstart.py
```

Then in Python:

```python
from lethe import MemoryStore, DecayConfig

store = MemoryStore(
    backend="sqlite",                   # durable across restarts
    decay_config=DecayConfig(),         # all tunables in one place
)
store.remember("client's fiscal year ends in March", session_id="s1", tags=["fact"])
results = store.recall("when does fiscal year end?", k=5)
for item in results:
    print(item.content, "— score:", round(item.importance_score, 3))
```

That's it. No external API calls. No model downloads. Works with
the bundled hash-based fake embedder out of the box; swap in any
object with an `embed(text) -> list[float]` method to use a real
embedding model.

---

## The problem

Vector-store-backed agent memory today follows the same pattern:
embed everything, dump it into a vector store, retrieve top-k by
similarity. Two failure modes show up the moment an agent runs for
weeks instead of minutes:

1. **Unbounded growth.** Every interaction adds a vector. Old,
   irrelevant, and superseded facts compete with current ones during
   similarity search, degrading retrieval quality.
2. **No notion of importance.** "It's raining today" and "the
   client's fiscal year ends in March" are stored identically. There
   is no mechanism to tell them apart over time.

Humans don't remember by keeping everything — we remember by
**forgetting selectively**. Lethe applies that idea to agent
memory.

---

## What Lethe does

- **Score** every memory on capture (recency × source × feedback).
- **Reinforce** every memory on retrieval (access count +
  similarity-scaled score bump + `last_accessed` refresh).
- **Decay** scores over time using an exponential half-life
  (`score(t) = score_0 · bonus · e^(-λΔt)`).
- **Consolidate** daily: promote short-term → long-term, demote
  long-term → cold, dedupe near-duplicates, prune cold items past
  a grace period.
- **Log every deletion** to an append-only ForgetLog with score,
  age, and last-access at the moment of deletion. Silent data loss
  is the failure mode; the log makes forgetting auditable.

Every tunable lives on a single `DecayConfig` object — half-life,
thresholds, weights, grace period. No magic numbers in `store.py`.

---

## Benchmark (30 simulated days, three policies)

Headline numbers from
[benchmark/RESULTS.md](benchmark/RESULTS.md), averaged over 3 seeds:

| Metric                 | Lethe            | Naive            | FIFO 100          |
| ---------------------- | ---------------- | ---------------- | ----------------- |
| Final store size       | 143 ± 2          | 184 ± 1          | **100** (cap)     |
| Held-out recall @ 1    | 0.789 ± 0.016    | 0.800 ± 0.000    | 0.467 ± 0.072     |
| Held-out recall @ 5    | **0.932 ± 0.024**| 0.907 ± 0.029    | 0.708 ± 0.052     |
| False-forget rate      | 0.211 ± 0.016    | 0.200 ± 0.000    | 0.533 ± 0.072     |
| Mean retrieval latency | **1.88 ± 0.08** ms| 2.17 ± 0.06 ms  | 1.65 ± 0.01 ms    |

The interesting contrast is **Lethe vs FIFO 100**. The FIFO cap
is deliberately set *below* where Lethe naturally settles (100
vs 143), so we can see what a "fixed-size, drop-oldest" policy
loses. Even at a *smaller* index, FIFO forgets **2.5× more
durable facts** than Lethe. The cap is not chosen to flatter
Lethe — it is chosen to make FIFO actually do something.

Run it yourself:

```bash
python benchmark/run_benchmark.py --seeds 3 --fifo-max 100
```

Outputs `benchmark/comparison_chart.png` and prints the comparison
table + stability report to stdout. All metrics are stable across
seeds (coefficient of variation < 16% on every metric, well below
the 20% instability threshold).

---

## Architecture

```
capture → score → [reinforce | decay] → consolidate → retrieve → forget
                  ↑                                       │
                  └────────── reinforcement ──────────────┘
```

- **`MemoryStore`** is the orchestration layer. It owns the
  backend, the decay config, the embedder, the clock, and the
  ForgetLog.
- **`DecayConfig`** is the single source of truth for tunable
  behavior (half-life, thresholds, weights, grace period,
  dedup threshold).
- **`StorageBackend`** is a small ABC (`put`, `get`, `delete`,
  `list_all`, `count`). Two impls ship: `InMemoryBackend` (default,
  fast, lost on restart) and `SQLiteBackend` (durable, single-file).
- **`Embedder`** is a `Protocol` with one default impl
  (`HashFakeEmbedder`, dependency-free, deterministic). Plug in a
  sentence-transformer or hosted embedding API by passing any
  object with an `embed(text) -> list[float]` method.
- **`ForgetLog`** is an ABC with two impls: `InMemoryForgetLog`
  (default) and `SQLiteForgetLog` (durable).

See [DESIGN.md](DESIGN.md) for the full design rationale, the
decay math, the lifecycle rules, and the repository structure.

---

## A longer narrative demo

For a story-form walk-through of the 30-day session — watching
each agent's store grow, decay, and evict day by day — run:

```bash
python examples/long_running_agent_demo.py
```

This pauses between key days so you can read what happened. Pass
`--no-pause` to run it end-to-end without the interactive prompts.

---

## Using Lethe with LangGraph

`lethe.integrations.langgraph_adapter.LetheMemoryNode` is a thin
reference integration:

```python
from lethe import MemoryStore, DecayConfig
from lethe.integrations.langgraph_adapter import LetheMemoryNode

store = MemoryStore(decay_config=DecayConfig())
memory = LetheMemoryNode(store, k=5)

# In your LangGraph graph:
# graph.add_node("recall",  memory.recall)               # before the LLM
# graph.add_node("remember", memory.remember)            # after the LLM
# graph.add_node("both",     memory.remember_and_recall) # or one-shot
```

LangGraph is not a dependency of core — the adapter is just plain
callables that happen to fit the LangGraph `(state) -> state`
shape. Install LangGraph separately if you want it; otherwise
ignore this section.

---

## Testing and development

```bash
pip install -e ".[dev,benchmark]"
pytest                      # 199 tests, ~0.3s
```

The test suite covers: capture, scoring, decay math, retrieval
reinforcement, consolidation (promote / demote / dedup), the
ForgetLog zero-gaps invariant, cross-backend parity (in-memory vs
SQLite), and the LangGraph adapter.

---

## What's not here

- **No real LLM calls.** Embedding is delegated to whatever
  `Embedder` you pass; the demo and benchmark use the bundled
  hash-based fake so they run with zero network dependencies.
- **No real vector DB.** The default backends (in-memory dict,
  SQLite) work for thousands of items. For tens of thousands,
  you'll want a real vector index (FAISS, Chroma) — wrap it as a
  `StorageBackend` and the rest of Lethe doesn't change.
- **No GUI.** This is a library, not a service.

---

## License

MIT. See [LICENSE](LICENSE).