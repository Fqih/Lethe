"""Generate the size-vs-false-forget scatter chart for the README.

Reads the headline numbers from the 365-day benchmark log and plots
each policy as a marker in (final_size, false_forget_rate) space.
Lower-left is better — the README's "Reading the chart" caption
points the reader to that interpretation.

Run:
    python benchmark/make_scatter_chart.py [--log /tmp/bench_365_5_5.log]
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Same palette as the multi-policy run chart so the visual language
# is consistent across the README.
_POLICY_COLORS = {
    "Naive": "#8d99ae",
    "FIFO": "#e76f51",
    "LIFO": "#c97b63",
    "LRU": "#e9c46a",
    "LFU": "#f4a261",
    "TTL": "#9b5de5",
    "Lethe": "#2a9d8f",
}


_LINE_RE = re.compile(
    r"^(?P<cond>\S+)\s+(?P<seed>\d+)\s+(?P<final>\d+)\s+"
    r"(?P<r1>\d+\.\d+)\s+(?P<r5>\d+\.\d+)\s+(?P<hor1>\d+\.\d+)\s+"
    r"(?P<lat>\d+\.\d+)\s+(?P<ff>\d+\.\d+)\s*$"
)


def _parse_log(path: Path) -> dict[str, list[tuple[int, float]]]:
    """Parse a benchmark log into ``{condition: [(final, false_forget), ...]}``.

    Only the default workload's numbers are taken — that matches the
    README's headline table.
    """
    section = ""
    runs: dict[str, list[tuple[int, float]]] = {}
    for line in path.read_text().splitlines():
        if line.startswith("--- Workload:"):
            section = line.split(":", 1)[1].strip()
            # Strip the trailing "---" that wraps the header.
            if section.endswith("---"):
                section = section[: -3].strip()
        elif section == "default":
            m = _LINE_RE.match(line)
            if m:
                runs.setdefault(m["cond"], []).append(
                    (int(m["final"]), float(m["ff"]))
                )
    return runs


def make_chart(runs: dict[str, list[tuple[int, float]]], output_path: Path) -> None:
    """Plot one marker per policy at (mean_final_size, mean_false_forget)."""
    fig, ax = plt.subplots(figsize=(8, 5.5))

    # Order: TTL first (top-left cluster), then bounded policies, then
    # the unbounded ones (Naive and Lethe) on the right. The plot
    # iterates in this order so matplotlib's z-stacking draws the
    # unbounded policies on top.
    order = ["TTL", "FIFO", "LRU", "LFU", "LIFO", "Naive", "Lethe"]

    for cond in order:
        if cond not in runs:
            continue
        finals = [s for s, _ in runs[cond]]
        ffs = [ff for _, ff in runs[cond]]
        x = statistics.mean(finals)
        y = statistics.mean(ffs)
        ax.scatter(
            x,
            y,
            s=200,
            color=_POLICY_COLORS.get(cond, "#264653"),
            edgecolor="black",
            linewidth=1.0,
            marker="*",
            zorder=3,
            label=cond,
        )
        # Per-policy ± std error bars (mean is the marker).
        xerr = statistics.pstdev(finals) if len(finals) > 1 else 0.0
        yerr = statistics.pstdev(ffs) if len(ffs) > 1 else 0.0
        ax.errorbar(
            x,
            y,
            xerr=xerr,
            yerr=yerr,
            fmt="none",
            ecolor=_POLICY_COLORS.get(cond, "#264653"),
            alpha=0.4,
            capsize=3,
            zorder=2,
        )
        # Per-policy label offsets (xytext in points) so the labels
        # don't collide around the cluster of bounded policies at
        # (100, 0.2-0.5). Hand-tuned rather than perfect, but good
        # enough for a static README chart.
        label_offsets = {
            "Naive": (10, 6),
            "FIFO": (10, 4),
            "LIFO": (-45, -16),
            "LRU": (10, 4),
            "LFU": (10, -10),
            "TTL": (10, 4),
            "Lethe": (-80, 8),
        }
        dx, dy = label_offsets.get(cond, (10, 4))
        ax.annotate(
            f"{cond}\n({x:.0f}, {y:.2f})",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            color="#264653",
        )

    ax.set_xlabel("Final store size (items, lower is better)")
    ax.set_ylabel("False-forget rate (lower is better)")
    ax.set_title(
        "Store size vs false-forget — 365-day aggregate workload\n"
        "(lower-left is better)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xscale("log")
    ax.set_xlim(20, 5000)
    ax.set_ylim(0, 0.9)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("/tmp/bench_365_5_5.log"),
        help="Path to the benchmark log file (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "size_vs_false_forget_365.png",
    )
    args = parser.parse_args()
    if not args.log.exists():
        print(f"Log file not found: {args.log}", file=sys.stderr)
        return 1
    runs = _parse_log(args.log)
    if not runs:
        print("No default-workload runs parsed — check the log format.", file=sys.stderr)
        return 1
    make_chart(runs, args.output)
    print(f"Chart saved to: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
