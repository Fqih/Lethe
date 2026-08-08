"""Multi-policy benchmark runner (Phase 3 + DESIGN2.md §9 + post-0.1.1 stress).

Compares every registered retention policy on a synthetic 365-day
session, across 5 workloads and 10 seeds. Output: comparison table
on stdout, stability report, and ``benchmark/comparison_chart.png``.

The 30-day, 3-seed, 4-workload run that produced the 0.1.1 numbers
is still available via the ``--days`` and ``--seeds`` flags. The
default 365-day stress run is more rigorous but takes ~10-15 minutes
locally.

Conditions tested:
  1. **Naive**   — store everything, no retention policy. Baseline.
  2. **FIFO**    — fixed capacity (100 items), oldest item dropped
                   on overflow. The original Phase 3 baseline.
  3. **LRU**     — least-recently-accessed, capacity 100.
  4. **LFU**     — least-frequently-accessed, capacity 100.
  5. **TTL**     — items past ``max_age_seconds`` are evicted.
  6. **LIFO**    — newest-captured-first, capacity 100.
  7. **Lethe**   — score-decay with consolidation (default policy).

Workloads tested (one scenario per workload, all seeds × all policies):
  1. default         — 2-4 random questions per day
  2. durable_heavy   — every fact queried every day
  3. recency_biased  — queries focus on what was just captured
  4. high_freq_skew  — one fact queried 10×/day
  5. bursty          — 10% of days are burst days with 50 captures +
                       10 questions; rest are normal days. Stress
                       workload introduced after 0.1.1 to push
                       capacity-based policies into real overflow
                       pressure over a longer time horizon.

Run:
    python benchmark/run_benchmark.py                 # 365-day, 10-seed, 5-workload
    python benchmark/run_benchmark.py --days 30       # 0.1.1-style fast run
    python benchmark/run_benchmark.py --seeds 20      # max-stability 365-day run
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

# Make the in-repo ``lethe`` package importable when run as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # headless rendering — no display required
import matplotlib.pyplot as plt  # noqa: E402

from lethe import (  # noqa: E402
    DecayConfig,
    HashFakeEmbedder,
    InMemoryBackend,
    MemoryStore,
    cosine_similarity,
)
from lethe.embeddings import Embedder  # noqa: E402
from lethe.retention.fifo import FIFOPolicy  # noqa: E402
from lethe.retention.lfu import LFUPolicy  # noqa: E402
from lethe.retention.lifo import LIFOPolicy  # noqa: E402
from lethe.retention.lru import LRUPolicy  # noqa: E402
from lethe.retention.ttl import TTLPolicy  # noqa: E402

from benchmark.simulate import (  # noqa: E402
    Condition,
    Scenario,
    build_scenario_with_workload,
    run_simulation,
)
from benchmark.metrics import (  # noqa: E402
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
# Common Condition base
# ---------------------------------------------------------------------------


class _MemoryStoreCondition:
    """Wraps MemoryStore with a given retention policy. Used for the
    four policy conditions below.
    """

    name: str = ""

    def __init__(
        self,
        *,
        policy,
        capacity: int | None = None,
        embedder_dim: int = 256,
    ) -> None:
        self.clock = SimClock()
        self.embedder: Embedder = HashFakeEmbedder(dim=embedder_dim)
        kwargs: dict = dict(
            backend=InMemoryBackend(),
            embedder=self.embedder,
            clock=self.clock,
            retention_policy=policy,
        )
        if capacity is not None:
            kwargs["capacity"] = capacity
        self.store = MemoryStore(**kwargs)

    def remember(self, content: str, tags: Iterable[str]) -> str:
        item = self.store.remember(content, session_id="bench", tags=list(tags))
        return item.id

    def recall(self, query: str, k: int) -> tuple[list[tuple[str, str]], float]:
        start = time.perf_counter()
        items = self.store.recall(query, k=k)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return [(i.id, i.content) for i in items], elapsed_ms

    def tick_day(self, day: int) -> None:
        self.store.consolidate()
        self.clock.advance_day()

    def size(self) -> int:
        return self.store.stats()["total"]

    def contains(self, item_id: str) -> bool:
        return self.store.backend.get(item_id) is not None


# ---------------------------------------------------------------------------
# Concrete conditions
# ---------------------------------------------------------------------------


class NaiveCondition:
    """No retention: store everything, no maintenance."""

    name = "Naive"

    def __init__(self) -> None:
        self.embedder: Embedder = HashFakeEmbedder(dim=256)
        self._items: list[tuple[str, str, list[float], tuple[str, ...]]] = []
        self._next_id = 0

    def remember(self, content: str, tags: Iterable[str]) -> str:
        self._next_id += 1
        item_id = f"naive-{self._next_id}"
        emb = self.embedder.embed(content)
        self._items.append((item_id, content, emb, tuple(tags)))
        return item_id

    def recall(self, query: str, k: int) -> tuple[list[tuple[str, str]], float]:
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


class LetheCondition(_MemoryStoreCondition):
    """ScoreDecay policy (default)."""

    name = "Lethe"

    def __init__(self) -> None:
        # Build a MemoryStore with ScoreDecayPolicy explicitly to match
        # the rest of the policy conditions in shape.
        from lethe.retention.score_decay import ScoreDecayPolicy

        super().__init__(policy=ScoreDecayPolicy(DecayConfig()))


class FIFOCondition(_MemoryStoreCondition):
    name = "FIFO"

    def __init__(self, capacity: int = 100) -> None:
        super().__init__(policy=FIFOPolicy(), capacity=capacity)


class LRUCondition(_MemoryStoreCondition):
    name = "LRU"

    def __init__(self, capacity: int = 100) -> None:
        super().__init__(policy=LRUPolicy(), capacity=capacity)


class LFUCondition(_MemoryStoreCondition):
    name = "LFU"

    def __init__(self, capacity: int = 100) -> None:
        super().__init__(policy=LFUPolicy(), capacity=capacity)


class TTLCondition(_MemoryStoreCondition):
    name = "TTL"

    def __init__(self, max_age_seconds: float = 7 * 86_400) -> None:
        super().__init__(policy=TTLPolicy(max_age_seconds=max_age_seconds))


class LIFOCondition(_MemoryStoreCondition):
    name = "LIFO"

    def __init__(self, capacity: int = 100) -> None:
        super().__init__(policy=LIFOPolicy(), capacity=capacity)


# ---------------------------------------------------------------------------
# Held-out evaluation
# ---------------------------------------------------------------------------


def held_out_eval(
    condition: Condition, scenario: Scenario, k: int = 5
) -> tuple[float, float, float]:
    """Ask every ground-truth question once more, post-simulation.

    Returns (recall@1, recall@k, mean_latency_ms).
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

# Color palette for the conditions. Naive is intentionally muted
# (it's the unbounded baseline); FIFO/LIFO get warm tones; Lethe gets
# the accent green.
_POLICY_COLORS = {
    "Naive": "#8d99ae",
    "FIFO": "#e76f51",
    "LIFO": "#c97b63",
    "LRU": "#e9c46a",
    "LFU": "#f4a261",
    "TTL": "#9b5de5",
    "Lethe": "#2a9d8f",
}


def make_chart(runs: list[FinalMetrics], output_path: Path) -> None:
    """Two-panel chart: store size (left) + held-out recall (right)."""
    by_condition: dict[str, list[FinalMetrics]] = {}
    for r in runs:
        by_condition.setdefault(r.condition_name, []).append(r)

    fig, (ax_size, ax_recall) = plt.subplots(1, 2, figsize=(13, 5))

    days = sorted({r.days for r in runs})[0]
    x = list(range(1, days + 1))

    for cond_name, cond_runs in by_condition.items():
        # Average store size per day across seeds.
        series = [
            [day_sizes[i] for day_sizes in (r.store_size_over_time for r in cond_runs)]
            for i in range(days)
        ]
        means = [sum(s) / len(s) for s in series]
        ax_size.plot(
            x,
            means,
            label=cond_name,
            color=_POLICY_COLORS.get(cond_name, "#264653"),
            linewidth=2,
        )

        ho_recall = sum(r.held_out_recall_at_1 for r in cond_runs) / len(cond_runs)
        ax_recall.axhline(
            y=ho_recall,
            label=f"{cond_name} (R@1={ho_recall:.2f})",
            color=_POLICY_COLORS.get(cond_name, "#264653"),
            linestyle="--",
        )

    ax_size.set_xlabel("Day")
    ax_size.set_ylabel("Store size (items)")
    ax_size.set_title("Memory store size over simulated time")
    ax_size.legend(loc="best", fontsize=9)
    ax_size.grid(True, alpha=0.3)

    ax_recall.set_xlabel("Policy")
    ax_recall.set_ylabel("Held-out recall @ 1")
    ax_recall.set_title("Held-out retrieval accuracy")
    ax_recall.set_ylim(0, 1.05)
    ax_recall.legend(loc="lower right", fontsize=8)
    ax_recall.grid(True, alpha=0.3)

    fig.suptitle(
        "Lethe vs retention policies — "
        f"{days}-day synthetic agent session",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _build_conditions(capacity: int, ttl_max_age: float) -> list:
    return [
        NaiveCondition(),
        FIFOCondition(capacity=capacity),
        LRUCondition(capacity=capacity),
        LFUCondition(capacity=capacity),
        TTLCondition(max_age_seconds=ttl_max_age),
        LIFOCondition(capacity=capacity),
        LetheCondition(),
    ]


def run_one_seed(
    seed: int,
    days: int,
    capacity: int,
    ttl_max_age: float,
    workload: str = "default",
) -> list[FinalMetrics]:
    scenario = build_scenario_with_workload(seed, days=days, workload=workload)
    runs: list[FinalMetrics] = []

    for condition in _build_conditions(capacity, ttl_max_age):
        per_day = run_simulation(condition, scenario)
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


WORKLOADS = [
    "default",
    "durable_heavy",
    "recency_biased",
    "high_freq_skew",
    "bursty",
]


def run_all_workloads(
    seeds: int, days: int, capacity: int, ttl_max_age: float
) -> dict[str, list[FinalMetrics]]:
    """Run the benchmark across all four workloads and return per-workload runs."""
    all_runs: dict[str, list[FinalMetrics]] = {}
    for workload in WORKLOADS:
        print(f"  workload={workload} ...", end=" ", flush=True)
        runs: list[FinalMetrics] = []
        for seed in range(1, seeds + 1):
            runs.extend(run_one_seed(seed, days, capacity, ttl_max_age, workload))
        all_runs[workload] = runs
        print("done")
    return all_runs


def _stability_for(
    workload: str, runs: list[FinalMetrics]
) -> dict[str, StabilityReport]:
    by_cond: dict[str, list[FinalMetrics]] = {}
    for r in runs:
        by_cond.setdefault(r.condition_name, []).append(r)

    stab: dict[str, StabilityReport] = {}
    for cond_name, cond_runs in by_cond.items():
        for metric_name, values_fn in (
            ("final_size", lambda runs: [r.final_size for r in runs]),
            (
                "held_out_recall_at_1",
                lambda runs: [r.held_out_recall_at_1 for r in runs],
            ),
            (
                "held_out_recall_at_5",
                lambda runs: [r.held_out_recall_at_5 for r in runs],
            ),
            ("false_forget_rate", lambda runs: [r.false_forget_rate for r in runs]),
            ("mean_latency_ms", lambda runs: [r.mean_latency_ms for r in runs]),
        ):
            key = f"{workload}.{cond_name}.{metric_name}"
            stab[key] = stability_report(key, values_fn(cond_runs))
    return stab


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Multi-policy benchmark: Naive vs FIFO/LRU/LFU/TTL/LIFO vs Lethe"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=10,
        help="Number of random seeds (default: 10). 10 was chosen for "
        "the 365-day stress run to keep CV under 15% on the "
        "headline metrics. The 0.1.1 fast run used 5.",
    )
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument(
        "--capacity",
        type=int,
        default=100,
        help="Capacity for FIFO/LRU/LFU/LIFO (default: 100)",
    )
    parser.add_argument(
        "--ttl-max-age",
        type=float,
        default=7 * 86_400,
        help="TTL max_age_seconds (default: 7 days)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "comparison_chart.png"
    )
    args = parser.parse_args()

    print(
        f"Running multi-policy benchmark: {args.seeds} seeds, "
        f"{args.days} days, capacity={args.capacity}, "
        f"ttl_max_age={args.ttl_max_age}s"
    )
    print(f"Workloads: {WORKLOADS}")
    print()

    all_runs = run_all_workloads(
        seeds=args.seeds,
        days=args.days,
        capacity=args.capacity,
        ttl_max_age=args.ttl_max_age,
    )

    # Per-workload comparison tables and stability reports.
    all_stability: dict[str, StabilityReport] = {}
    for workload, runs in all_runs.items():
        print(f"\n--- Workload: {workload} ---")
        print_comparison_table(runs, {})
        all_stability.update(_stability_for(workload, runs))

    # Surface instability loudly.
    unstable = [name for name, s in all_stability.items() if not s.stable]
    if unstable:
        print("\n*** HEADLINE-INSTABILITY WARNING ***")
        print("Unstable metrics across seeds (CV > 20% AND range > 0.05):")
        for name in sorted(unstable):
            s = all_stability[name]
            print(
                f"  {name}: mean={s.mean:.4f} std={s.std_dev:.4f} "
                f"cv={s.coefficient_of_variation:.2%} "
                f"range=[{s.min_value:.4f}, {s.max_value:.4f}]"
            )

    # Chart uses the default workload.
    make_chart(all_runs["default"], args.output)
    print(f"\nChart saved to: {args.output}")

    if unstable:
        return 1
    print("\nAll headline metrics stable across seeds. ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
