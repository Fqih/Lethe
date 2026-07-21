"""Shared pytest fixtures for retention-policy tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest


class FakeClock:
    """A controllable clock for retention-policy tests.

    Same pattern as the conftest.py FakeClock but kept in a separate
    file so it can be reused without depending on the larger test
    fixtures.
    """

    def __init__(self) -> None:
        self.t = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.t

    def advance(self, *, seconds: float = 0.0, days: float = 0.0) -> datetime:
        self.t += timedelta(seconds=seconds, days=days)
        return self.t


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()
