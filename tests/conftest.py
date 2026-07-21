"""Shared pytest fixtures for Lethe tests.

The single most important fixture here is ``backend``: it parametrizes
tests over both ``InMemoryBackend`` and ``SQLiteBackend`` so every
behavioral test exercises both implementations without writing the test
twice. That is how Phase 2's "backend-agnostic core" acceptance
criterion is enforced — by parametrization, not by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterator

import pytest

from lethe.backends.base import StorageBackend
from lethe.backends.in_memory import InMemoryBackend
from lethe.backends.sqlite_backend import SQLiteBackend


@dataclass
class FakeClock:
    """A controllable clock for tests.

    Tests get a callable that returns the current "now" and can advance it
    with ``.advance(seconds=...)``. MemoryStore accepts any
    ``Callable[[], datetime]``; passing this in lets us fast-forward through
    decay without sleeping.
    """

    now: datetime = field(
        default_factory=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc)
    )

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float = 0.0, days: float = 0.0) -> datetime:
        delta = timedelta(seconds=seconds, days=days)
        self.now = self.now + delta
        return self.now


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()


ClockCallable = Callable[[], datetime]


# ---------------------------------------------------------------------------
# Parametrized backend fixture
# ---------------------------------------------------------------------------


def _sqlite_backend_factory(tmp_path: Path) -> Iterator[SQLiteBackend]:
    """Yield a fresh SQLiteBackend in a tmp file, closed on teardown."""
    path = tmp_path / "lethe_test.db"
    backend = SQLiteBackend(path)
    try:
        yield backend
    finally:
        backend.close()


@pytest.fixture(
    params=[
        "in_memory",
        "sqlite",
    ],
    ids=["in_memory", "sqlite"],
)
def backend(request, tmp_path: Path) -> StorageBackend:
    """A StorageBackend that runs against every supported implementation.

    Tests that take ``backend`` as a parameter are automatically
    parametrized over both ``InMemoryBackend`` and ``SQLiteBackend``.
    The ``ids`` argument gives the parametrize readable names in pytest
    output (``backend[in_memory]``, ``backend[sqlite]``).

    Use this for *behavioral* tests: anything that depends on what
    Lethe does (promotion, demotion, dedup, log entries). The
    ``InMemoryBackend``-specific smoke tests stay in
    ``test_in_memory_backend.py``; the SQLiteBackend-specific smoke
    tests stay in ``test_sqlite_backend.py``.
    """
    if request.param == "in_memory":
        return InMemoryBackend()
    elif request.param == "sqlite":
        # ``_sqlite_backend_factory`` is a generator that handles
        # teardown; pull one value out via ``next``-style consumption.
        gen = _sqlite_backend_factory(tmp_path)
        backend = next(gen)
        # Stash the generator on the request so we can close it after
        # the test (pytest's standard finalizer isn't enough because
        # we yielded from inside the factory).
        request._lethe_sqlite_gen = gen
        return backend
    raise RuntimeError(f"unknown backend param: {request.param}")


@pytest.fixture(autouse=True)
def _close_sqlite_after_test(request):
    """Close the SQLite connection opened by the ``backend`` fixture."""
    yield
    gen = getattr(request, "_lethe_sqlite_gen", None)
    if gen is not None:
        try:
            next(gen)
        except StopIteration:
            pass
