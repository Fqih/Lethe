"""Headline metrics for the Phase 3 benchmark.

The simulation produces a list of ``DayMetrics`` (per-day rollups).
This module aggregates those into the four headline numbers called
out in DESIGN.md §10:

  1. Store size over time (smaller is better, especially vs. naive).
  2. Retrieval precision/recall on held-out questions (recall parity
     with naive is the headline claim).
  3. Retrieval latency vs. store size (smaller index → faster).
  4. False-forget rate (fraction of durable ground-truth facts that
     were deleted even though they should have been kept).

The aggregator also computes per-seed stability: ``mean`` and
``std_dev`` across seeds for each metric. The user explicitly asked
for this — if a headline number doesn't hold across seeds, the
benchmark surfaces it rather than smoothing.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from benchmark.simulate import DayMetrics, Scenario, Condition


@dataclass
class FinalMetrics:
    """Per-condition, per-seed result bundle."""

    condition_name: str
    seed: int
    days: int

    # Per-day series (length = days). Used for charting.
    store_size_over_time: list[int] = field(default_factory=list)
    recall_at_1_over_time: list[float] = field(default_factory=list)
    recall_at_5_over_time: list[float] = field(default_factory=list)
    latency_ms_over_time: list[float] = field(default_factory=list)

    # Final-state aggregates.
    final_size: int = 0
    mean_recall_at_1: float = 0.0
    mean_recall_at_5: float = 0.0
    mean_latency_ms: float = 0.0
    false_forget_rate: float = 0.0  # fraction of durable facts no longer in store

    # Held-out evaluation (post-simulation, fresh questions).
    held_out_recall_at_1: float = 0.0
    held_out_recall_at_5: float = 0.0
    held_out_latency_ms: float = 0.0


def aggregate(
    per_day: list[DayMetrics],
    *,
    condition_name: str,
    seed: int,
    days: int,
    false_forget_rate: float = 0.0,
    held_out_recall_at_1: float = 0.0,
    held_out_recall_at_5: float = 0.0,
    held_out_latency_ms: float = 0.0,
) -> FinalMetrics:
    """Turn a list of ``DayMetrics`` into a ``FinalMetrics`` summary."""
    sizes = [d.store_size for d in per_day]
    r1 = [
        d.recall_hit_at_1 / d.recall_attempts if d.recall_attempts else 0.0
        for d in per_day
    ]
    r5 = [
        d.recall_hit_at_5 / d.recall_attempts if d.recall_attempts else 0.0
        for d in per_day
    ]
    latencies = [
        d.latency_ms_total / d.recall_attempts if d.recall_attempts else 0.0
        for d in per_day
    ]
    return FinalMetrics(
        condition_name=condition_name,
        seed=seed,
        days=days,
        store_size_over_time=sizes,
        recall_at_1_over_time=r1,
        recall_at_5_over_time=r5,
        latency_ms_over_time=latencies,
        final_size=sizes[-1] if sizes else 0,
        mean_recall_at_1=sum(r1) / len(r1) if r1 else 0.0,
        mean_recall_at_5=sum(r5) / len(r5) if r5 else 0.0,
        mean_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
        false_forget_rate=false_forget_rate,
        held_out_recall_at_1=held_out_recall_at_1,
        held_out_recall_at_5=held_out_recall_at_5,
        held_out_latency_ms=held_out_latency_ms,
    )


def measure_false_forget_rate(condition: Condition, scenario: Scenario) -> float:
    """Fraction of durable facts no longer retrievable at end-of-run.

    We measure "still remembered" by asking each ground-truth
    question and checking whether the top-1 retrieved content is the
    expected fact's content. This is the operationally meaningful
    definition: a fact is "remembered" if asking the question about
    it surfaces the answer.

    Content-based rather than id-based so the metric is invariant to
    the backend's id scheme (uuid vs sequential). Deduplication
    cannot cause a false-forget: as long as the merged item has the
    same content as the original fact, it counts as remembered.
    """
    expected_ids = {f.id for f in scenario.facts}
    forgettable_ids = set()
    for fact in scenario.facts:
        top_results, _ = condition.recall(fact.question, k=1)
        if not top_results or top_results[0][1] != fact.content:
            forgettable_ids.add(fact.id)
    return len(forgettable_ids) / len(expected_ids) if expected_ids else 0.0


# ---------------------------------------------------------------------------
# Cross-seed aggregation
# ---------------------------------------------------------------------------


@dataclass
class StabilityReport:
    """Per-metric mean, std-dev, and median across seeds, with stability flag.

    A metric is flagged "unstable" when ``std_dev / mean > 0.20`` —
    i.e. the coefficient of variation exceeds 20%. That's a loose
    heuristic but it catches the case where a "stable-looking"
    average is hiding a single seed with very different results.

    The median is reported alongside the mean so the reader can see
    when a metric is mean-stable but median-shifted (a sign that one
    or two outlier seeds are pulling the average).
    """

    metric: str
    values: list[float]
    mean: float
    median: float
    std_dev: float
    min_value: float
    max_value: float
    coefficient_of_variation: float
    stable: bool


def stability_report(metric_name: str, values: list[float]) -> StabilityReport:
    """Compute mean / median / std_dev / stability flag for one metric.

    Includes median (more robust to outliers than mean) and the
    observed min/max range so the reader can see how spread the
    underlying values are, not just their standard deviation.

    Stability is flagged by a two-part rule (per issue #4):

      - CV (``std / mean``) <= 0.20, OR
      - the absolute range ``(max - min)`` is small in absolute terms
        (the metric is genuinely noisy *and* the noise is a small
        fraction of the metric scale).

    The second clause matters for metrics like TTL recall that sit
    near zero — small absolute changes look like huge CVs even when
    the policy is consistently terrible.
    """
    if not values:
        return StabilityReport(
            metric=metric_name,
            values=[],
            mean=0.0,
            median=0.0,
            std_dev=0.0,
            min_value=0.0,
            max_value=0.0,
            coefficient_of_variation=0.0,
            stable=True,
        )
    mean = statistics.fmean(values)
    median = statistics.median(values)
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    cv = abs(std / mean) if mean != 0 else 0.0
    rng = max(values) - min(values)
    # Threshold: a metric is "stable enough" if either CV is small,
    # OR the absolute range is small. The 0.10 cutoff was picked by
    # hand against the benchmark data: policies that genuinely differ
    # across seeds (FIFO under recency_biased) have ranges of 0.15+
    # even when CV looks OK, while metric floors (TTL near 0.20) have
    # genuine absolute noise that hovers around 0.10. The threshold
    # means: "if the metric varies by more than 10 points on the 0-1
    # scale across seeds, flag it."
    stable = cv <= 0.20 or rng <= 0.10
    return StabilityReport(
        metric=metric_name,
        values=list(values),
        mean=mean,
        median=median,
        std_dev=std,
        min_value=min(values),
        max_value=max(values),
        coefficient_of_variation=cv,
        stable=stable,
    )


def print_comparison_table(
    runs: list[FinalMetrics], stability: dict[str, StabilityReport]
) -> None:
    """Print a compact comparison table to stdout.

    One row per (condition, seed), then a stability summary block
    underneath. The headline numbers are reported with their
    cross-seed std dev so a reader can immediately see whether the
    claim is robust.
    """
    print()
    print("=" * 88)
    print(
        f"{'Condition':<12} {'Seed':<6} {'Final':<8} "
        f"{'Recall@1':<10} {'Recall@5':<10} "
        f"{'HO R@1':<8} {'Latency':<10} {'FalseForget':<12}"
    )
    print("-" * 88)
    for r in runs:
        print(
            f"{r.condition_name:<12} {r.seed:<6} {r.final_size:<8} "
            f"{r.mean_recall_at_1:<10.3f} {r.mean_recall_at_5:<10.3f} "
            f"{r.held_out_recall_at_1:<8.3f} "
            f"{r.mean_latency_ms:<10.3f} {r.false_forget_rate:<12.3f}"
        )
    print("=" * 88)
    print()
    print("Cross-seed stability")
    print("-" * 88)
    for name in sorted(stability):
        s = stability[name]
        marker = "✓" if s.stable else "✗ UNSTABLE"
        range_str = (
            f"[{s.min_value:.4f}, {s.max_value:.4f}]"
            if s.values
            else "—"
        )
        print(
            f"  {name:<32} mean={s.mean:>8.4f}  median={s.median:>8.4f}  "
            f"std={s.std_dev:>8.4f}  cv={s.coefficient_of_variation:>6.2%}  "
            f"range={range_str}  {marker}"
        )
    print("=" * 88)


__all__ = [
    "FinalMetrics",
    "StabilityReport",
    "aggregate",
    "measure_false_forget_rate",
    "stability_report",
    "print_comparison_table",
]
