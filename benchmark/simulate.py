"""Synthetic 30-day agent session for the Phase 3 benchmark.

This is the *scenario generator*, not the runner. Given a seed, it
produces a deterministic list of interactions (captures and recall
questions) that three different memory backends can be driven through.

Why a fixed pool of facts:
    The 30 ground-truth ``Fact`` records are what we measure recall
    *against*. They are deliberately hand-written and stable across
    seeds — the only seed-controlled variation is the order in which
    facts are surfaced and the noise that's sprinkled around them.

Why noise:
    A memory system that only ever sees "important" things is easy.
    The interesting question is how it handles the deluge of
    unimportant interactions that real agents produce. Without noise,
    every approach hits 100% recall trivially.

Public surface:
    ``build_scenario(seed) -> Scenario`` — produces the full schedule.
    ``run_simulation(condition, scenario) -> list[DayMetrics]`` —
    drives any object satisfying the ``Condition`` protocol and
    returns per-day metrics (size, recall hits, latency).
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Iterable, Protocol


# ---------------------------------------------------------------------------
# Ground-truth data
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Fact:
    """A durable ground-truth fact with a natural-language question.

    ``answer`` is for debugging only — it is never fed to the model.
    Retrieval evaluation uses the cosine similarity between the
    question embedding and stored item embeddings.
    """

    id: str
    content: str
    question: str
    answer: str


@dataclass(frozen=True)
class Interaction:
    """A single event in the simulation: a capture or a recall."""

    kind: str  # "capture" | "recall"
    content: str
    tags: tuple[str, ...]
    expected_fact_id: str | None = None  # set for "recall" only


@dataclass
class DayMetrics:
    """Per-day rollup used by metrics.py."""

    day: int
    store_size: int
    recall_attempts: int = 0
    recall_hit_at_1: int = 0
    recall_hit_at_5: int = 0
    latency_ms_total: float = 0.0
    new_captures: int = 0


@dataclass
class Scenario:
    """The full 30-day schedule plus the ground-truth fact pool."""

    seed: int
    days: int
    facts: list[Fact]
    schedule: list[list[Interaction]]

    def total_interactions(self) -> int:
        return sum(len(d) for d in self.schedule)


# 30 durable facts about a fictional company. Hand-written so each
# has a meaningful question + content pair (not boilerplate).
FACTS: list[Fact] = [
    Fact("fact-001", "the company name is Acme Corporation",
         "what is the company called?", "Acme Corporation"),
    Fact("fact-002", "Acme's fiscal year ends in March",
         "when does Acme's fiscal year end?", "March"),
    Fact("fact-003", "Acme's headquarters are in Berlin Germany",
         "where is Acme headquartered?", "Berlin"),
    Fact("fact-004", "the CEO of Acme is Jane Doe",
         "who is the CEO of Acme?", "Jane Doe"),
    Fact("fact-005", "Acme's primary product is the Widget",
         "what is Acme's main product?", "the Widget"),
    Fact("fact-006", "Acme was founded in the year 2010",
         "when was Acme founded?", "2010"),
    Fact("fact-007", "the engineering team uses Python as primary language",
         "what programming language does Acme use?", "Python"),
    Fact("fact-008", "Acme's database is PostgreSQL",
         "what database does Acme use?", "PostgreSQL"),
    Fact("fact-009", "Acme's web framework is Django",
         "what web framework does Acme use?", "Django"),
    Fact("fact-010", "the company office hours are nine to five",
         "what are Acme's office hours?", "9 to 5"),
    Fact("fact-011", "Acme has 120 employees as of last count",
         "how many employees does Acme have?", "120"),
    Fact("fact-012", "the company uses AWS for cloud infrastructure",
         "what cloud provider does Acme use?", "AWS"),
    Fact("fact-013", "Acme's main competitor is Beta Industries",
         "who is Acme's main competitor?", "Beta Industries"),
    Fact("fact-014", "the company dress code is business casual",
         "what is the dress code at Acme?", "business casual"),
    Fact("fact-015", "Acme's customer support email is support at acme dot com",
         "what is Acme's support email?", "support@acme.com"),
    Fact("fact-016", "the company has a four day work week pilot program",
         "does Acme have a four day work week?", "yes pilot"),
    Fact("fact-017", "Acme's revenue last year was fifty million dollars",
         "what was Acme's revenue last year?", "50 million"),
    Fact("fact-018", "the company offers equity to all full time employees",
         "does Acme offer equity?", "yes"),
    Fact("fact-019", "Acme's legal counsel is Smith and Partners",
         "who is Acme's legal counsel?", "Smith and Partners"),
    Fact("fact-020", "the company uses Slack for internal communication",
         "what does Acme use for chat?", "Slack"),
    Fact("fact-021", "Acme's vacation policy is twenty days per year",
         "how much vacation do Acme employees get?", "20 days"),
    Fact("fact-022", "the company has a no meeting Wednesday policy",
         "does Acme have a no meeting day?", "Wednesday"),
    Fact("fact-023", "Acme's office address is 123 Main Street Berlin",
         "what is Acme's office address?", "123 Main Street Berlin"),
    Fact("fact-024", "the company founder is John Smith",
         "who founded Acme?", "John Smith"),
    Fact("fact-025", "Acme's annual conference is called AcmeCon",
         "what is Acme's annual conference called?", "AcmeCon"),
    Fact("fact-026", "the company uses GitHub for version control",
         "what does Acme use for version control?", "GitHub"),
    Fact("fact-027", "Acme's marketing team is led by Sarah Johnson",
         "who leads Acme's marketing?", "Sarah Johnson"),
    Fact("fact-028", "the company has remote first policy",
         "is Acme remote first?", "yes"),
    Fact("fact-029", "Acme's product roadmap is reviewed quarterly",
         "how often does Acme review the roadmap?", "quarterly"),
    Fact("fact-030", "the company phone number is plus 49 30 12345678",
         "what is Acme's phone number?", "+49 30 12345678"),
]


# 25 noise strings — the unimportant chatter that real agents see.
# These are intentionally low-signal: short, transient, not memorable.
NOISE_POOL: list[str] = [
    "it's raining today",
    "I had coffee this morning",
    "the meeting ran long",
    "lunch was pizza today",
    "the printer is broken again",
    "traffic was bad",
    "someone left their umbrella",
    "the dog ate my homework",
    "I need more coffee",
    "the wifi is slow today",
    "happy birthday to my coworker",
    "the elevator is out of service",
    "I forgot my lunch at home",
    "the air conditioning is too cold",
    "someone parked in my spot",
    "the coffee machine is empty",
    "I lost my keys again",
    "the parking lot is full",
    "the bathroom is out of soap",
    "I need to leave early tomorrow",
    "the vending machine ate my coins",
    "my computer is slow today",
    "the lights flickered",
    "I spilled water on my desk",
    "the fire alarm went off",
]


# ---------------------------------------------------------------------------
# Scenario generation
# ---------------------------------------------------------------------------

def build_scenario(seed: int, days: int = 30) -> Scenario:
    """Generate a deterministic ``Scenario`` for the given seed.

    Day 1 captures all facts plus a handful of noise. Days 2..N
    sprinkle a mix of new captures (durable re-captures + noise) and
    recall questions about durable facts. The recall pattern is what
    drives the "repeated questions" property the spec calls for.
    """
    rng = random.Random(seed)
    schedule: list[list[Interaction]] = []

    # Day 1: onboarding. Capture every fact, then ask some questions
    # about them. Noise is sprinkled in.
    day1: list[Interaction] = []
    for fact in FACTS:
        day1.append(
            Interaction(
                "capture",
                fact.content,
                ("fact",),
                expected_fact_id=fact.id,
            )
        )
    for _ in range(20):
        day1.append(Interaction("capture", rng.choice(NOISE_POOL), ("remark",)))
    for _ in range(15):
        fact = rng.choice(FACTS)
        day1.append(
            Interaction(
                "recall",
                fact.question,
                (),
                expected_fact_id=fact.id,
            )
        )
    rng.shuffle(day1)
    schedule.append(day1)

    # Days 2..N: ongoing activity.
    for _ in range(2, days + 1):
        interactions: list[Interaction] = []
        # 3-6 captures per day: mix of noise and (occasionally) durable
        # re-capture to simulate the user mentioning the same fact twice.
        for _ in range(rng.randint(3, 6)):
            if rng.random() < 0.25:
                fact = rng.choice(FACTS)
                interactions.append(
                    Interaction(
                        "capture",
                        fact.content,
                        ("fact",),
                        expected_fact_id=fact.id,
                    )
                )
            else:
                interactions.append(
                    Interaction("capture", rng.choice(NOISE_POOL), ("remark",))
                )
        # 2-4 questions per day.
        for _ in range(rng.randint(2, 4)):
            fact = rng.choice(FACTS)
            interactions.append(
                Interaction(
                    "recall",
                    fact.question,
                    (),
                    expected_fact_id=fact.id,
                )
            )
        rng.shuffle(interactions)
        schedule.append(interactions)

    return Scenario(
        seed=seed,
        days=days,
        facts=list(FACTS),
        schedule=schedule,
    )


# ---------------------------------------------------------------------------
# The Condition protocol + simulation driver
# ---------------------------------------------------------------------------

class Condition(Protocol):
    """The interface every benchmarked memory backend must satisfy.

    Three concrete implementations (Lethe, Naive, FIFO) are defined
    inline in ``run_benchmark.py`` so this file stays focused on
    scenario generation. The contract is small on purpose: it mirrors
    what an agent loop would actually call.

    ``recall`` returns a list of ``(item_id, content)`` pairs rather
    than just ids because the benchmark's recall evaluation compares
    *content* (what an agent would actually see) against the expected
    fact content — comparing ids would never match because different
    backends mint different id schemes.
    """

    name: str

    def remember(self, content: str, tags: Iterable[str]) -> str: ...

    def recall(
        self, query: str, k: int
    ) -> tuple[list[tuple[str, str]], float]: ...

    def tick_day(self, day: int) -> None: ...

    def size(self) -> int: ...

    def contains(self, item_id: str) -> bool: ...


def run_simulation(
    condition: Condition,
    scenario: Scenario,
) -> list[DayMetrics]:
    """Drive ``condition`` through ``scenario`` and return per-day metrics.

    The per-day rollup is what the metrics module consumes. We
    deliberately do not aggregate here: aggregating makes per-seed
    variance harder to compute downstream.

    Recall evaluation is content-based: we ask each question, then
    check whether the expected fact's content appears in the top-k
    results. This is what an agent loop cares about (it doesn't see
    ids), and it's invariant to whatever id scheme the backend uses.
    """
    per_day: list[DayMetrics] = []

    # Map fact_id → content for content-based recall checks. We keep
    # this around because the same fact may be asked multiple times.
    fact_content_by_id = {f.id: f.content for f in scenario.facts}

    for day_index, day_interactions in enumerate(scenario.schedule):
        day = day_index + 1
        metrics = DayMetrics(day=day, store_size=0)

        for inter in day_interactions:
            if inter.kind == "capture":
                condition.remember(inter.content, inter.tags)
                metrics.new_captures += 1
            elif inter.kind == "recall":
                top_results, latency_ms = condition.recall(inter.content, k=5)
                metrics.recall_attempts += 1
                metrics.latency_ms_total += latency_ms
                expected_id = inter.expected_fact_id
                if expected_id is not None:
                    expected_content = fact_content_by_id[expected_id]
                    top_contents = [c for _, c in top_results]
                    if top_contents and top_contents[0] == expected_content:
                        metrics.recall_hit_at_1 += 1
                    if expected_content in top_contents[:5]:
                        metrics.recall_hit_at_5 += 1

        # End-of-day maintenance: Lethe consolidates; Naive and FIFO
        # are no-ops.
        condition.tick_day(day)

        metrics.store_size = condition.size()
        per_day.append(metrics)

    return per_day


# Re-export ``time`` so condition implementations in run_benchmark can
# measure latency with the same monotonic clock.
__all__ = [
    "Condition",
    "DayMetrics",
    "FACTS",
    "Fact",
    "Interaction",
    "NOISE_POOL",
    "Scenario",
    "build_scenario",
    "run_simulation",
]