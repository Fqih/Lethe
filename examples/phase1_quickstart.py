"""Phase 1 quickstart: selective memory in 30 lines.

Run this script to see the Phase 1 acceptance criteria in action:

    python examples/phase1_quickstart.py

What it demonstrates
--------------------
1. Remember five "durable fact" items.
2. Reinforce three of them by recalling them now.
3. Fast-forward simulated time (a half-life).
4. Show that reinforced items still have meaningfully higher scores
   than the two we never touched.

If reinforced scores were not higher, Lethe would be no different from
a "store everything" vector DB. This script is the smallest possible
executable proof that selective memory works.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Make the in-repo ``lethe`` package importable when this script is run
# directly (``python examples/phase1_quickstart.py``) without installing.
# When the package is installed normally, this line is a no-op.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lethe import DecayConfig  # noqa: E402
from lethe.store import MemoryStore  # noqa: E402


class FakeClock:
    """A controllable clock so we can fast-forward without sleeping."""

    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, *, days: float = 0.0) -> None:
        self.now = self.now + timedelta(days=days)


def main() -> None:
    clock = FakeClock()
    store = MemoryStore(
        decay_config=DecayConfig(half_life_seconds=7 * 86_400),  # 7-day half-life
        clock=clock,
    )

    print("Step 1: remember five durable facts\n" + "-" * 60)
    item_ids: list[str] = []
    for i in range(5):
        item = store.remember(
            f"durable fact #{i}: project Acme uses PostgreSQL and Python",
            session_id="agent-loop-1",
            tags=["fact"],
        )
        item_ids.append(item.id)
        print(
            f"  captured {item.id[:8]}  score={item.importance_score:.3f}  "
            f"content={item.content!r}"
        )

    print("\nStep 2: recall — this reinforces the top-k retrieved items\n" + "-" * 60)
    recalled = store.recall("what database does project Acme use?", k=3)
    recalled_ids = {r.id for r in recalled}
    for r in recalled:
        print(
            f"  reinforced {r.id[:8]}  score={r.importance_score:.3f}  "
            f"access_count={r.access_count}"
        )

    print(
        "\nStep 3: fast-forward simulated time by one half-life (7 days)\n" + "-" * 60
    )
    clock.advance(days=7)

    print(
        "\nStep 4: compare projected (decayed) scores after the time jump\n" + "-" * 60
    )
    cfg = DecayConfig(half_life_seconds=7 * 86_400)
    now = clock()
    # Re-fetch from backend — the reinforced versions have new access_count
    # and importance_score, and only the backend has the canonical copy.
    current_items = [store.backend.get(iid) for iid in item_ids]
    print(f"  {'id':<10} {'reinforced':<12} {'accesses':<10} {'decayed_score':<14}")
    for item in current_items:
        from lethe.decay import decay_score

        decayed = decay_score(item, now=now, config=cfg)
        reinforced = item.id in recalled_ids
        print(
            f"  {item.id[:8]:<10} {str(reinforced):<12} {item.access_count:<10} {decayed:.4f}"
        )

    # Compute the acceptance criterion directly.
    reinforced_decayed = [
        decay_score(i, now=now, config=cfg)
        for i in current_items
        if i.id in recalled_ids
    ]
    unreinforced_decayed = [
        decay_score(i, now=now, config=cfg)
        for i in current_items
        if i.id not in recalled_ids
    ]
    min_reinforced = min(reinforced_decayed)
    max_unreinforced = max(unreinforced_decayed)

    print("\nResult")
    print("-" * 60)
    print(f"  min reinforced decayed score:   {min_reinforced:.4f}")
    print(f"  max unreinforced decayed score: {max_unreinforced:.4f}")
    if min_reinforced > max_unreinforced:
        print("  ✓ reinforced > unreinforced — Lethe is doing its job")
    else:
        print("  ✗ FAIL: reinforced should outscore unreinforced")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
