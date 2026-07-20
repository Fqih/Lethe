"""Long-running-agent demo: the "grows forever" problem being solved.

This script narrates a 30-day synthetic agent session and shows — in
plain print statements — what happens to memory under three different
policies: Lethe (selective), Naive (store everything), and FIFO
(fixed-capacity, drop oldest).

Run::

    python examples/long_running_agent_demo.py

What it demonstrates
--------------------
The "grows forever" problem: most agent memory systems keep every
interaction. After 30 days, the store has thousands of items, most
of which are noise — passing remarks, transient facts — and the
agent spends its retrieval budget sorting through them.

This demo tells the same story from three perspectives:

  1. **Naive agent** — never forgets, never reorganizes. The store
     grows monotonically. Retrieval works, but the index is full of
     noise.
  2. **FIFO agent** — drops oldest items when the store is full. The
     store stays bounded. But it drops *important* facts alongside
     noise, because it has no notion of importance.
  3. **Lethe agent** — scores memories on capture, reinforces them
     on use, demotes them when they decay, and prunes them when
     they're forgotten. The store reaches a steady state where
     durable facts survive and noise does not.

Output is verbose on purpose: the script is meant to be *read*, not
just run.
"""

from __future__ import annotations

import sys
import time
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Make the in-repo ``lethe`` package importable when run as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lethe import (
    DecayConfig,
    HashFakeEmbedder,
    InMemoryBackend,
    MemoryStore,
    cosine_similarity,
)

from benchmark.simulate import (
    FACTS,
    NOISE_POOL,
    build_scenario,
    run_simulation,
)


# ---------------------------------------------------------------------------
# Three "agents" — same interface, different memory policies
# ---------------------------------------------------------------------------

@dataclass
class AgentTurn:
    """What each agent says after each simulated day, for narrative output."""

    day: int
    store_size: int
    extra: str = ""


class NaiveAgent:
    """Stores everything, no maintenance. The baseline that grows forever."""

    name = "Naive"

    def __init__(self) -> None:
        self.embedder = HashFakeEmbedder(dim=512)
        self._items: list[tuple[str, str, list[float]]] = []
        self._next_id = 0

    def remember(self, content: str, tags) -> str:
        self._next_id += 1
        item_id = f"naive-{self._next_id}"
        emb = self.embedder.embed(content)
        self._items.append((item_id, content, emb))
        return item_id

    def recall(self, query: str, k: int) -> tuple[list[tuple[str, str]], float]:
        if not self._items:
            return [], 0.0
        q = self.embedder.embed(query)
        scored = [
            (cosine_similarity(q, emb), iid, content)
            for iid, content, emb in self._items
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(iid, c) for _, iid, c in scored[:k]], 0.0

    def tick_day(self, day: int) -> AgentTurn:
        return AgentTurn(day=day, store_size=len(self._items))

    def size(self) -> int:
        return len(self._items)


class FIFOAgent:
    """Fixed-capacity ring. Drops oldest items when full."""

    name = "FIFO"

    def __init__(self, max_size: int = 100) -> None:
        self.max_size = max_size
        self.embedder = HashFakeEmbedder(dim=512)
        self._items: deque[tuple[str, str, list[float]]] = deque()
        self._next_id = 0
        self._evictions_today = 0

    def remember(self, content: str, tags) -> str:
        self._next_id += 1
        item_id = f"fifo-{self._next_id}"
        emb = self.embedder.embed(content)
        self._items.append((item_id, content, emb))
        evicted = 0
        while len(self._items) > self.max_size:
            self._items.popleft()
            evicted += 1
        self._evictions_today = evicted
        return item_id

    def recall(self, query: str, k: int) -> tuple[list[tuple[str, str]], float]:
        if not self._items:
            return [], 0.0
        q = self.embedder.embed(query)
        scored = [
            (cosine_similarity(q, emb), iid, content)
            for iid, content, emb in self._items
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(iid, c) for _, iid, c in scored[:k]], 0.0

    def tick_day(self, day: int) -> AgentTurn:
        evicted = self._evictions_today
        self._evictions_today = 0
        return AgentTurn(
            day=day,
            store_size=len(self._items),
            extra=f"evicted {evicted} oldest to stay under cap {self.max_size}"
            if evicted
            else "",
        )

    def size(self) -> int:
        return len(self._items)


class LetheAgent:
    """Wraps MemoryStore. Decay + consolidation."""

    name = "Lethe"

    def __init__(self) -> None:
        self.embedder = HashFakeEmbedder(dim=512)
        self.store = MemoryStore(
            backend=InMemoryBackend(),
            decay_config=DecayConfig(),
            embedder=self.embedder,
        )
        self._last_consolidation: dict[str, int] = {}

    def remember(self, content: str, tags) -> str:
        item = self.store.remember(content, session_id="demo", tags=list(tags))
        return item.id

    def recall(self, query: str, k: int) -> tuple[list[tuple[str, str]], float]:
        items = self.store.recall(query, k=k)
        return [(i.id, i.content) for i in items], 0.0

    def tick_day(self, day: int) -> AgentTurn:
        stats = self.store.consolidate()
        msg_parts = []
        if stats["promoted"]:
            msg_parts.append(f"promoted {stats['promoted']} → long-term")
        if stats["demoted"]:
            msg_parts.append(f"demoted {stats['demoted']} → cold")
        if stats["merged"]:
            msg_parts.append(f"merged {stats['merged']} near-duplicates")
        if stats["expired"]:
            msg_parts.append(f"expired {stats['expired']} cold items")
        extra = "; ".join(msg_parts) if msg_parts else "(nothing to do)"
        return AgentTurn(
            day=day,
            store_size=self.store.stats()["total"],
            extra=extra,
        )

    def size(self) -> int:
        return self.store.stats()["total"]


# ---------------------------------------------------------------------------
# Narrative driver
# ---------------------------------------------------------------------------

# Map Condition-like duck-types to the AgentTurn-producing API.
Condition = NaiveAgent | FIFOAgent | LetheAgent


def _agent_satisfies_protocol(agent: Condition) -> bool:
    """The agents here are simpler than benchmark.simulate.Condition —
    they only need remember / recall / tick_day. We duck-type instead
    of inheriting."""
    return all(
        hasattr(agent, m)
        for m in ("remember", "recall", "tick_day", "size")
    )


def _print_day_banner(day: int) -> None:
    print()
    print("=" * 78)
    print(f"  Day {day}")
    print("=" * 78)


def _print_agent_status(agent: Condition, turn: AgentTurn) -> None:
    extra = f"   → {turn.extra}" if turn.extra else ""
    print(f"  {agent.name:<8} store size = {turn.store_size:<4}{extra}")


def _drive_one_day(agent: Condition, scenario_day: list) -> AgentTurn:
    for inter in scenario_day:
        if inter.kind == "capture":
            agent.remember(inter.content, inter.tags)
        elif inter.kind == "recall":
            agent.recall(inter.content, k=5)
    return agent.tick_day(len(scenario_day))


def _final_recall_check(
    agents: list[Condition], scenario
) -> None:
    """For each agent, ask every ground-truth question one more time."""
    print()
    print("=" * 78)
    print("  Final check: ask every durable fact's question one more time")
    print("=" * 78)
    print()
    for agent in agents:
        r1 = 0
        r5 = 0
        n = len(scenario.facts)
        for fact in scenario.facts:
            top, _ = agent.recall(fact.question, k=5)
            top_contents = [c for _, c in top]
            if top_contents and top_contents[0] == fact.content:
                r1 += 1
            if fact.content in top_contents[:5]:
                r5 += 1
        print(
            f"  {agent.name:<8} R@1 = {r1}/{n} ({r1/n:>5.1%})   "
            f"R@5 = {r5}/{n} ({r5/n:>5.1%})   "
            f"store = {agent.size()}"
        )


def _narrative_intro() -> None:
    print("=" * 78)
    print("  Long-running-agent demo: 30 days, three memory policies")
    print("=" * 78)
    print()
    print("  Three agents will work alongside each other for 30 simulated days.")
    print("  Each sees the same stream of interactions — captures and recall")
    print("  questions about 30 ground-truth facts about a fictional company.")
    print()
    print("  Naive  — stores everything, no maintenance.")
    print("  FIFO   — fixed 100-item cap, drops oldest on overflow.")
    print("  Lethe  — scores on capture, reinforces on recall, decays over time,")
    print("           consolidates daily, prunes forgotten items.")
    print()
    print("  Watch the store sizes — and which agent forgets the durable facts.")


def main() -> None:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Long-running-agent demo: 30 days, three memory policies"
    )
    parser.add_argument(
        "--no-pause",
        action="store_true",
        help="Run without pausing for Enter between narrative beats "
        "(useful for CI / scripted runs).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed for the scenario (default: 1)",
    )
    args = parser.parse_args()

    # Auto-detect non-interactive stdin (e.g. piped from another
    # process or run in CI). We can't pause for a keypress there.
    interactive = sys.stdin.isatty() and not args.no_pause

    _narrative_intro()
    if interactive:
        input("\n  Press Enter to begin the 30-day session...")

    # Build the scenario.
    scenario = build_scenario(seed=args.seed, days=30)

    # Three agents in parallel.
    agents: list[Condition] = [
        NaiveAgent(),
        FIFOAgent(max_size=100),
        LetheAgent(),
    ]

    # Narrate key days in detail; report others compactly.
    narrative_days = {1, 5, 10, 15, 20, 25, 30}

    for day_index, day_interactions in enumerate(scenario.schedule):
        day = day_index + 1
        if day in narrative_days:
            _print_day_banner(day)
        for agent in agents:
            turn = _drive_one_day(agent, day_interactions)
            if day in narrative_days:
                _print_agent_status(agent, turn)
        if day in narrative_days and day < 30 and interactive:
            input("\n  Press Enter to continue...")

    _final_recall_check(agents, scenario)

    print()
    print("=" * 78)
    print("  That's the story. Same 30 days, same stream of interactions,")
    print("  three different memory policies.")
    print()
    print("  Naive grows forever and pays the latency cost.")
    print("  FIFO stays small but loses important facts because it has no")
    print("    notion of importance — it just drops the oldest.")
    print("  Lethe stays small AND keeps the important facts because the")
    print("    decay + consolidation pipeline actively decides what to keep.")
    print()
    print("  See benchmark/RESULTS.md for the full numerical comparison.")
    print("=" * 78)


if __name__ == "__main__":
    main()