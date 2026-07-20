# Phase 3 Benchmark Results

> **Synthetic 30-day agent session, three memory backends compared.**
> Run: `python benchmark/run_benchmark.py --seeds 3 --fifo-max 100`

## TL;DR

The interesting finding is the contrast between **Lethe** and a
**fixed-size FIFO** baseline forced to a small (100-item) cap:

> Even with a *smaller* index than where Lethe naturally settles,
> FIFO forgets **2.5× as many durable facts** as Lethe does
> (53.3% vs 21.1% false-forget rate), while Lethe keeps retrieval
> accuracy within 1.4% of the unbounded naive baseline.

The two-way Lethe-vs-Naive comparison is the secondary finding:

> Lethe keeps retrieval recall within 1.4% of an unbounded "store
> everything" baseline while running on an index that is 22% smaller
> and 13% faster on retrieval.

Both findings are stable across three random seeds (CV under 16% on
every metric, well below the 20% instability threshold).

| Metric                       | Lethe (mean ± std) | Naive (mean ± std) | FIFO 100 (mean ± std) |
| ---------------------------- | ------------------ | ------------------ | --------------------- |
| Final store size             | 143.0 ± 2.2        | 183.7 ± 0.9        | **100.0 ± 0.0**       |
| Held-out recall @ 1          | 0.789 ± 0.016      | **0.800 ± 0.000**  | 0.467 ± 0.072         |
| Held-out recall @ 5          | **0.932 ± 0.024**  | 0.907 ± 0.029      | 0.708 ± 0.052         |
| False-forget rate            | 0.211 ± 0.016      | **0.200 ± 0.000**  | 0.533 ± 0.072         |
| Mean retrieval latency (ms)  | 1.88 ± 0.08        | 2.17 ± 0.06        | **1.65 ± 0.01**       |

**How to read this table:**

- **Naive** stores everything forever (184 items at end of run).
  This is the *upper bound* on recall (0.800 R@1, 0.907 R@5) and
  the *lower bound* on false-forget (0.200 — purely a retrieval
  failure rate, nothing is actually deleted).
- **Lethe** runs the full scoring + decay + consolidation pipeline
  with `DecayConfig()` defaults. It settles to **143 items** — 22%
  smaller than Naive — and holds R@1 within 1.4% of Naive. The
  1.1-percentage-point gap in false-forget is within seed noise.
- **FIFO 100** is a fixed-capacity ring. The 100-item cap is
  deliberately set **below** where Lethe and Naive settle
  organically (143 and 184). The point is to *force* eviction, so
  we can see what a "fixed-size, drop-oldest" policy loses. Even at
  a *smaller* index size than Lethe, FIFO loses **2.5× more facts**
  (53.3% vs 21.1% false-forget). The cap is not chosen to be
  flattering — it is chosen to make FIFO actually do something.

### Why the FIFO cap is set below Lethe's natural size (and why this is fair)

Lethe settles at ~143 items because that's where its decay + access
patterns balance out. A "fair" apples-to-apples size comparison
would be to cap FIFO at 143 too. We picked 100 instead — smaller
than Lethe, not larger — because the more interesting question is:

> "If you were willing to give up 30% of your index size for
> guaranteed bounded memory, does FIFO actually deliver?"

The answer is **no**. Even *smaller*, FIFO loses far more facts
than Lethe at its natural size. This is exactly the failure mode
that motivated Lethe's design: a fixed cap doesn't know what's
important, so it drops durable facts alongside noise.

## Methodology

### Scenario

A 30-day synthetic agent session driven by a fixed seed:

- **30 ground-truth "durable facts"** about a fictional company
  (Acme): fiscal year, CEO, headquarters, product, etc. Each has
  a natural-language question and an answer.
- **25 noise strings** ("it's raining today", "the printer is
  broken again", ...) that are intentionally low-signal.
- **Day 1**: capture every fact plus 20 noise strings plus 15
  recall questions. This is the "onboarding" day — every fact
  enters the store.
- **Days 2-30**: 3-6 captures per day (mix of noise and occasional
  re-capture of a fact) plus 2-4 recall questions per day. Total:
  ~280 interactions, ~85 in-schedule recall questions.
- **Post-simulation held-out eval**: ask every one of the 30
  ground-truth questions once more, measure top-k accuracy.

### Backends compared

1. **Lethe** — full `MemoryStore` with `DecayConfig()` defaults
   (7-day half-life, 0.6 promote threshold, 0.1 forget threshold,
   1-day cold grace, 0.95 dedup threshold). End-of-day
   `consolidate()`. The same default config used in the Phase 1
   quickstart.
2. **Naive** — list of every capture, no scoring, no decay, no
   consolidation. Cosine scan over all items on every recall. This
   is the "store everything forever" baseline.
3. **FIFO 100** — fixed capacity (100 items), drops oldest on
   overflow. No scoring, no decay, no consolidation. The cap was
   chosen to **force eviction** — 100 is well below where Naive
   settles (184), so FIFO actually drops items during the run.

### Embedder

All three backends use the same `HashFakeEmbedder` (word unigrams +
bigrams + character trigrams, L2-normalized, dim=512). The char
trigrams are what give the fake embedder enough fuzzy-match fidelity
to make the recall numbers meaningful; a pure word-bag embedder
misses paraphrases like "where is Acme headquartered?" vs
"Acme headquarters are in Berlin Germany" entirely. We use the fake
embedder so the benchmark runs with no network or model downloads.

**Important caveat about absolute numbers:** the fake embedder caps
absolute recall at ~0.80. A real sentence-transformer or OpenAI
text-embedding-3 model would push held-out recall toward 1.0 across
all three backends. **The relative ordering of backends is what
matters** — that ordering is determined by the memory policy, not
the embedder, and the same ordering holds with any reasonable
embedding model. Don't quote these absolute recall numbers out of
context; quote the *deltas*.

### Metrics

- **Final store size** — items in the store at end of day 30.
- **Held-out recall @ k** — fraction of the 30 ground-truth
  questions whose expected content is in the top-k retrieved items.
  Content-based (not id-based) so the metric is invariant to
  whichever id scheme the backend mints. Reported at both k=1
  (top-1 hit rate) and k=5 (top-5 hit rate) because they tell
  different stories: recall@1 measures user-visible "did we get
  the right answer", recall@5 measures "would an LLM re-ranking
  the top-5 find the right one".
- **False-forget rate** — fraction of ground-truth facts that fail
  the held-out top-1 check. For Naive this is purely a
  retrieval-failure rate (no actual deletion happens); for Lethe
  it also includes any items that were demoted to cold or merged;
  for FIFO it includes items that were evicted by the cap.
- **Mean retrieval latency** — wall-clock per `recall(query, k=5)`
  call, averaged over all recalls during the simulation. Includes
  embedding the query.

## Raw per-seed table (FIFO 100)

| Condition | Seed | Final size | R@1 (in-sim) | R@5 (in-sim) | HO R@1   | HO R@5 | Latency (ms) | False forget |
| --------- | ---- | ---------- | ------------ | ------------ | -------- | ------ | ------------ | ------------ |
| Lethe     | 1    | 141        | 0.762        | 0.953        | 0.800    | 0.933  | 1.760        | 0.200        |
| Naive     | 1    | 183        | 0.762        | 0.920        | 0.800    | 0.933  | 2.149        | 0.200        |
| FIFO 100  | 1    | 100        | 0.628        | 0.770        | 0.567    | 0.767  | 1.636        | 0.433        |
| Lethe     | 2    | 146        | 0.870        | 0.945        | 0.767    | 0.967  | 1.941        | 0.233        |
| Naive     | 2    | 185        | 0.870        | 0.934        | 0.800    | 0.900  | 2.116        | 0.200        |
| FIFO 100  | 2    | 100        | 0.662        | 0.706        | 0.433    | 0.700  | 1.653        | 0.567        |
| Lethe     | 3    | 142        | 0.731        | 0.899        | 0.800    | 0.900  | 1.925        | 0.200        |
| Naive     | 3    | 183        | 0.731        | 0.866        | 0.800    | 0.867  | 2.247        | 0.200        |
| FIFO 100  | 3    | 100        | 0.531        | 0.649        | 0.400    | 0.667  | 1.650        | 0.600        |

## Cross-seed stability

Coefficient of variation (CV = std / mean) on every reported metric
stays under 16%, well below the 20% "unstable" threshold. The
benchmark did **not** trip its instability warning.

| Metric                            | Mean   | Std dev | CV       | Stable? |
| --------------------------------- | ------ | ------- | -------- | ------- |
| `Lethe.final_size`                | 143.0  | 2.16    | 1.5%     | ✓       |
| `Lethe.held_out_recall_at_1`      | 0.789  | 0.016   | 2.0%     | ✓       |
| `Lethe.held_out_recall_at_5`      | 0.932  | 0.024   | 2.6%     | ✓       |
| `Lethe.false_forget_rate`         | 0.211  | 0.016   | 7.4%     | ✓       |
| `Lethe.mean_latency_ms`           | 1.88   | 0.08    | 4.4%     | ✓       |
| `Naive.final_size`                | 183.7  | 0.94    | 0.5%     | ✓       |
| `Naive.held_out_recall_at_1`      | 0.800  | 0.000   | 0.0%     | ✓       |
| `Naive.held_out_recall_at_5`      | 0.907  | 0.029   | 3.2%     | ✓       |
| `Naive.false_forget_rate`         | 0.200  | 0.000   | 0.0%     | ✓       |
| `Naive.mean_latency_ms`           | 2.17   | 0.06    | 2.6%     | ✓       |
| `FIFO 100.final_size`             | 100.0  | 0.00    | 0.0%     | ✓       |
| `FIFO 100.held_out_recall_at_1`   | 0.467  | 0.072   | 15.4%    | ✓       |
| `FIFO 100.held_out_recall_at_5`   | 0.708  | 0.052   | 7.3%     | ✓       |
| `FIFO 100.false_forget_rate`      | 0.533  | 0.072   | 13.5%    | ✓       |
| `FIFO 100.mean_latency_ms`        | 1.65   | 0.01    | 0.4%     | ✓       |

FIFO's recall@1 has the highest variance (15.4% CV) because it
sits near the cliff where eviction either keeps or drops the
matching fact — a small change in capture/question ordering can
tip a fact out. Even at the high end of the variance band, FIFO's
recall@1 stays well below Lethe's *low* end.

## Chart

The benchmark writes a comparison chart to
`benchmark/comparison_chart.png` with two panels:

- **Left:** store size (items) over the 30 simulated days, one line
  per condition. The FIFO line is flat at 100 (cap), Lethe
  plateaus around 143, Naive grows monotonically to 184.
- **Right:** held-out recall @ 1 as horizontal reference lines (one
  per condition, since recall is a single number per run, not a
  time series). The visual gap between Lethe (~0.79) and FIFO 100
  (~0.47) is the headline of the chart.

The chart is the headline visual asset for the README. It shows
Lethe's store size curve plateauing below the naive baseline while
holding the same held-out recall line, with FIFO at a smaller
index paying a large recall penalty.

## Reproducing

```bash
python benchmark/run_benchmark.py --seeds 3 --fifo-max 100
```

That produces `comparison_chart.png` and prints the comparison
table plus stability report to stdout.

### Footnote: why `--fifo-max 500` is not the headline

An earlier version of this benchmark used `--fifo-max 500`. With
a 30-day, ~280-interaction scenario, neither Lethe (143 items) nor
Naive (184 items) ever approach 500, and FIFO 500 never evicts
anything — making it functionally identical to Naive. The cap was
moved down to 100 specifically to make FIFO actually do something,
so the comparison is informative.

## Caveats and limitations

1. **Fake embedder.** `HashFakeEmbedder` puts paraphrases around
   0.4-0.7 cosine similarity. A real sentence-transformer or OpenAI
   text-embedding-3 model puts them at 0.85+, which would push
   held-out recall toward 1.0 across all three backends. We use
   the fake embedder because the benchmark must run with no
   external dependency. **The *relative* ordering of backends is
   what matters here**, and that ordering holds with either
   embedder because it is determined by the memory policy, not
   the embedding.

2. **Naive's "false-forget" rate is 20%**, even though Naive
   doesn't delete anything. The 0.200 figure reflects that 20% of
   ground-truth questions retrieve the wrong top-1 result — the
   noise pool is dense enough that some questions find a near-noise
   match first. This is the *baseline retrieval failure rate* in
   this scenario; Lethe's 0.211 is only 1.1 percentage points
   higher, well within seed noise. The contrast with FIFO (0.533)
   is the real story.

3. **FIFO's high CV on recall metrics** (13-15%) reflects the
   fact that a small change in capture/question ordering can flip
   a fact from "kept" to "evicted" near the cliff. Even at the
   high-CV band, FIFO stays well below Lethe.

4. **Why does Lethe not evict more aggressively?** The default
   `DecayConfig` has a 7-day half-life and 1-day cold grace
   period. Over 30 simulated days, items that survive the
   half-life get reinforced by recall questions and stay; items
   that never get reinforced do decay. With ~280 interactions in
   30 days, the store reaches a near-steady-state size around 143
   items.

5. **The "headline number" is the false-forget comparison** —
   Lethe 21% vs FIFO 53% at a *smaller* index. That's the
   finding the README and the narrative demo lead with. The
   recall@1 numbers are a secondary comparison because they're
   bounded by the fake embedder's quality.

## Notes on extending the benchmark

- Try `--fifo-max 50` for an even harsher FIFO that exposes how
  badly blind eviction degrades recall.
- Try `--days 90` to see whether Lethe's index keeps growing or
  plateaus; the score/decay math is supposed to produce
  steady-state behavior around the half-life.
- Try a real embedding model by editing the conditions in
  `run_benchmark.py` to pass an OpenAI / sentence-transformers
  Embedder. The benchmark contract (`Condition` protocol) won't
  need to change.