"""Phase 3 benchmark runner.

Compares three memory backends on the same synthetic 30-day session:

  1. **Lethe** — full MemoryStore with decay + consolidation
  2. **Naive** — store everything, no decay, no consolidation
  3. **FIFO**  — fixed max size, oldest item dropped on overflow

Three conditions, multiple seeds (default 3), one combined run.
Output:
  - Comparison table on stdout (per-seed + cross-seed stability)
  - ``benchmark/comparison_chart.png`` — store size + recall over time
  - ``benchmark/RESULTS.md`` is written by ``write_results_md.py`` (kept
    separate so the runner stays focused on producing numbers).

Run:
    python benchmark/run_benchmark.py
    python benchmark/run_benchmark.py --seeds 5
    python benchmark/run_benchmark.py --fifo-max 500
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

# Make the in-repo ``lethe`` package importable when run as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")  # headless rendering — no display required
import matplotlib.pyplot as plt

from lethe import (
    DecayConfig,
    HashFakeEmbedder,
    InMemoryBackend,
    MemoryStore,
    cosine_similarity,
)
from lethe.embeddings import Embedder

from benchmark.simulate import (
    Condition,
    DayMetrics,
    Fact,
    Interaction,
    Scenario,
    build_scenario,
    run_simulation,
)
from benchmark.metrics import (
    FinalMetrics,
    StabilityReport,
    aggregate,
    measure_false_forget_rate,
    print_comparison_table,
    stability_report,
)


# ---------------------------------------------------------------------------
# Simulated clock for Lethe
# ---------------------------------------------------------------------------

class SimClock:
    """A clock that advances by 1 day per ``tick_day()`` call."""

    def __init__(self) -> None:
        self.t = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.t

    def advance_day(self) -> None:
        self.t = self.t + timedelta(days=1)


# ---------------------------------------------------------------------------
# Three conditions
# ---------------------------------------------------------------------------

class LetheCondition:
    """Wraps MemoryStore. Default config matches Phase 1+2 defaults
    tuned for a 30-day window."""

    name = "Lethe"

    def __init__(self) -> None:
        self.clock = SimClock()
        self.embedder: Embedder = HashFakeEmbedder(dim=256)
        self.store = MemoryStore(
            backend=InMemoryBackend(),
            decay_config=DecayConfig(),
            embedder=self.embedder,
            clock=self.clock,
        )

    def remember(self, content: str, tags: Iterable[str]) -> str:
        item = self.store.remember(content, session_id="bench", tags=list(tags))
        return item.id

    def recall(
        self, query: str, k: int
    ) -> tuple[list[tuple[str, str]], float]:
        start = time.perf_counter()
        items = self.store.recall(query, k=k)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return [(i.id, i.content) for i in items], elapsed_ms

    def tick_day(self, day: int) -> None:
        # End-of-day maintenance: consolidate, then advance clock.
        self.store.consolidate()
        self.clock.advance_day()

    def size(self) -> int:
        return self.store.stats()["total"]

    def contains(self, item_id: str) -> bool:
        return self.store.backend.get(item_id) is not None


class NaiveCondition:
    """No decay, no consolidation. Append on remember, scan on recall.

    This is the "store everything forever" baseline that the spec
    says Lethe must outperform on store size.
    """

    name = "Naive"

    def __init__(self) -> None:
        self.embedder: Embedder = HashFakeEmbedder(dim=256)
        # Each item: (id, content, embedding, tags)
        self._items: list[tuple[str, str, list[float], tuple[str, ...]]] = []
        self._next_id = 0

    def remember(self, content: str, tags: Iterable[str]) -> str:
        self._next_id += 1
        item_id = f"naive-{self._next_id}"
        emb = self.embedder.embed(content)
        self._items.append((item_id, content, emb, tuple(tags)))
        return item_id

    def recall(
        self, query: str, k: int
    ) -> tuple[list[tuple[str, str]], float]:
        if not self._items:
            return [], 0.0
        start = time.perf_counter()
        q = self.embedder.embed(query)
        scored = [
            (cosine_similarity(q, emb), iid, content)
            for iid, content, emb, _ in self._items
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return [(iid, content) for _, iid, content in scored[:k]], elapsed_ms

    def tick_day(self, day: int) -> None:
        pass

    def size(self) -> int:
        return len(self._items)

    def contains(self, item_id: str) -> bool:
        return any(i[0] == item_id for i in self._items)


class FIFOCondition:
    """Fixed-capacity ring: when full, drop the oldest item.

    The naive FIFO strategy — drop oldest regardless of importance —
    is the other baseline Lethe must beat on store size while
    matching on recall.
    """

    name = "FIFO"

    def __init__(self, max_size: int = 500) -> None:
        self.max_size = max_size
        self.embedder: Embedder = HashFakeEmbedder(dim=256)
        self._items: deque[tuple[str, str, list[float], tuple[str, ...]]] = deque()
        self._next_id = 0

    def remember(self, content: str, tags: Iterable[str]) -> str:
        self._next_id += 1
        item_id = f"fifo-{self._next_id}"
        emb = self.embedder.embed(content)
        self._items.append((item_id, content, emb, tuple(tags)))
        while len(self._items) > self.max_size:
            self._items.popleft()
        return item_id

    def recall(
        self, query: str, k: int
    ) -> tuple[list[tuple[str, str]], float]:
        if not self._items:
            return [], 0.0
        start = time.perf_counter()
        q = self.embedder.embed(query)
        scored = [
            (cosine_similarity(q, emb), iid, content)
            for iid, content, emb, _ in self._items
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return [(iid, content) for _, iid, content in scored[:k]], elapsed_ms

    def tick_day(self, day: int) -> None:
        pass

    def size(self) -> int:
        return len(self._items)

    def contains(self, item_id: str) -> bool:
        return any(i[0] == item_id for i in self._items)


# ---------------------------------------------------------------------------
# Held-out evaluation
# ---------------------------------------------------------------------------

def held_out_eval(
    condition: Condition, scenario: Scenario, k: int = 5
) -> tuple[float, float, float]:
    """Ask every ground-truth question once more, post-simulation.

    Returns (recall@1, recall@k, mean_latency_ms). Recall is
    content-based: a hit means the expected fact's content is in
    the top-k retrieved items.
    """
    r1 = 0
    rk = 0
    latencies: list[float] = []
    for fact in scenario.facts:
        top_results, latency_ms = condition.recall(fact.question, k=k)
        latencies.append(latency_ms)
        top_contents = [c for _, c in top_results]
        if top_contents and top_contents[0] == fact.content:
            r1 += 1
        if fact.content in top_contents[:k]:
            rk += 1
    n = len(scenario.facts)
    return (
        r1 / n if n else 0.0,
        rk / n if n else 0.0,
        sum(latencies) / len(latencies) if latencies else 0.0,
    )


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------

def make_chart(runs: list[FinalMetrics], output_path: Path) -> None:
    """Two-panel chart: store size (left) and held-out recall (right).

    One line per condition, averaged across seeds. The chart is the
    headline visual asset for the README.
    """
    by_condition: dict[str, list[FinalMetrics]] = {}
    for r in runs:
        by_condition.setdefault(r.condition_name, []).append(r)

    fig, (ax_size, ax_recall) = plt.subplots(1, 2, figsize=(12, 5))

    days = sorted({r.days for r in runs})[0]
    x = list(range(1, days + 1))

    colors = {
        "Lethe": "#2a9d8f",
        "Naive": "#e76f51",
        "FIFO": "#e9c46a",
    }

    for cond_name, cond_runs in by_condition.items():
        # Average store size per day across seeds.
        series = [
            [day_sizes[i] for day_sizes in (r.store_size_over_time for r in cond_runs)]
            for i in range(days)
        ]
        means = [sum(s) / len(s) for s in series]
        ax_size.plot(
            x, means,
            label=cond_name,
            color=colors.get(cond_name, "#264653"),
            linewidth=2,
        )

        # Held-out recall: one number per run, not per day. Plot as
        # a horizontal reference line.
        ho_recall = sum(r.held_out_recall_at_1 for r in cond_runs) / len(cond_runs)
        ax_recall.axhline(
            y=ho_recall,
            label=f"{cond_name} (held-out R@1={ho_recall:.2f})",
            color=colors.get(cond_name, "#264653"),
            linestyle="--",
        )

    ax_size.set_xlabel("Day")
    ax_size.set_ylabel("Store size (items)")
    ax_size.set_title("Memory store size over simulated time")
    ax_size.legend(loc="best")
    ax_size.grid(True, alpha=0.3)

    ax_recall.set_xlabel("Day")
    ax_recall.set_ylabel("Held-out recall@1")
    ax_recall.set_title("Held-out retrieval accuracy")
    ax_recall.set_ylim(0, 1.05)
    ax_recall.legend(loc="best")
    ax_recall.grid(True, alpha=0.3)

    fig.suptitle(
        "Lethe vs Naive vs FIFO — 30-day synthetic agent session",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_one_seed(
    seed: int, days: int, fifo_max: int
) -> list[FinalMetrics]:
    """Run all three conditions on the same seed and return per-condition metrics."""
    scenario = build_scenario(seed, days=days)
    runs: list[FinalMetrics] = []

    for condition in [
        LetheCondition(),
        NaiveCondition(),
        FIFOCondition(max_size=fifo_max),
    ]:
        per_day = run_simulation(condition, scenario)
        # Snapshot id → ground-truth-fact mapping for accurate
        # false-forget measurement. We do this by re-asking each
        # question and checking if the top-1 is the expected id.
        ff_rate = measure_false_forget_rate(condition, scenario)
        ho_r1, ho_r5, ho_lat = held_out_eval(condition, scenario)
        runs.append(
            aggregate(
                per_day,
                condition_name=condition.name,
                seed=seed,
                days=days,
                false_forget_rate=ff_rate,
                held_out_recall_at_1=ho_r1,
                held_out_recall_at_5=ho_r5,
                held_out_latency_ms=ho_lat,
            )
        )
    return runs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 3 benchmark: Lethe vs Naive vs FIFO"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=3,
        help="Number of random seeds to run (default: 3)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="Number of simulated days per run (default: 30)",
    )
    parser.add_argument(
        "--fifo-max",
        type=int,
        default=500,
        help="FIFO capacity in items (default: 500)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "comparison_chart.png",
        help="Path for the output chart PNG",
    )
    args = parser.parse_args()

    print(f"Running benchmark with {args.seeds} seeds, "
          f"{args.days} days, fifo_max={args.fifo_max}")
    print()

    all_runs: list[FinalMetrics] = []
    for seed in range(1, args.seeds + 1):
        print(f"  seed={seed} ...", end=" ", flush=True)
        runs = run_one_seed(seed, args.days, args.fifo_max)
        all_runs.extend(runs)
        print("done")

    # Per-condition stability across seeds.
    by_cond: dict[str, list[FinalMetrics]] = {}
    for r in all_runs:
        by_cond.setdefault(r.condition_name, []).append(r)

    stability: dict[str, StabilityReport] = {}
    for cond_name, cond_runs in by_cond.items():
        stability[f"{cond_name}.final_size"] = stability_report(
            f"{cond_name}.final_size",
            [r.final_size for r in cond_runs],
        )
        stability[f"{cond_name}.held_out_recall_at_1"] = stability_report(
            f"{cond_name}.held_out_recall_at_1",
            [r.held_out_recall_at_1 for r in cond_runs],
        )
        stability[f"{cond_name}.false_forget_rate"] = stability_report(
            f"{cond_name}.false_forget_rate",
            [r.false_forget_rate for r in cond_runs],
        )
        stability[f"{cond_name}.mean_latency_ms"] = stability_report(
            f"{cond_name}.mean_latency_ms",
            [r.mean_latency_ms for r in cond_runs],
        )

    print_comparison_table(all_runs, stability)

    # Save chart.
    make_chart(all_runs, args.output)
    print(f"\nChart saved to: {args.output}")

    # Surface instability loudly — the user explicitly asked not to
    # smooth this over.
    unstable = [name for name, s in stability.items() if not s.stable]
    if unstable:
        print("\n*** HEADLINE-INSTABILITY WARNING ***")
        print("The following metrics were unstable across seeds "
              "(coefficient of variation > 20%):")
        for name in unstable:
            s = stability[name]
            print(
                f"  {name}: mean={s.mean:.4f} std={s.std_dev:.4f} "
                f"cv={s.coefficient_of_variation:.2%}"
            )
        print("Run more seeds or accept that the claim is seed-sensitive.")
        return 1

    print("\nAll headline metrics stable across seeds. ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())