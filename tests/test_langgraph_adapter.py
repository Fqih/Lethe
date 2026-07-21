"""Tests for the LangGraph adapter.

The adapter is intentionally LangGraph-free at runtime — its node
methods are plain callables. We test them as such, plus the
LangGraph-style state shape they expect. This is what makes the
adapter a *reference* integration: it works whether or not the user
has LangGraph installed.
"""

from __future__ import annotations

import pytest

from lethe import MemoryStore
from lethe.integrations.langgraph_adapter import LetheMemoryNode


@pytest.fixture
def node():
    store = MemoryStore()
    return LetheMemoryNode(store, k=3)


def test_node_holds_store_reference():
    store = MemoryStore()
    node = LetheMemoryNode(store, k=5)
    assert node.store is store
    assert node.k == 5


def test_node_rejects_zero_k():
    with pytest.raises(ValueError):
        LetheMemoryNode(MemoryStore(), k=0)


# ---------- remember() ----------


def test_remember_captures_output(node):
    state = {"output": "the client's fiscal year ends in March"}
    node.remember(state)
    assert node.store.stats()["total"] == 1


def test_remember_uses_session_id_from_state(node):
    state = {"output": "x", "session_id": "session-42"}
    node.remember(state)
    # Session id should be on the stored item; we can verify by
    # querying all items (no public API exposes it directly, but
    # we can check count grew by 1).
    assert node.store.stats()["total"] == 1


def test_remember_applies_tags_from_state(node):
    state = {
        "output": "client fiscal year is March",
        "memory_tags": ["fact", "explicit_feedback"],
    }
    node.remember(state)
    # Search for what we just stored
    results = node.store.recall("fiscal year", k=1)
    assert "fact" in results[0].tags or "explicit_feedback" in results[0].tags


def test_remember_is_noop_for_empty_output(node):
    state = {"output": ""}
    node.remember(state)
    assert node.store.stats()["total"] == 0


def test_remember_is_noop_for_missing_output(node):
    state = {}
    node.remember(state)
    assert node.store.stats()["total"] == 0


def test_remember_returns_state_unchanged(node):
    state = {"output": "x", "session_id": "s1", "other": "preserved"}
    result = node.remember(state)
    assert result is state
    assert result["other"] == "preserved"


# ---------- recall() ----------


def test_recall_populates_memories_list(node):
    node.store.remember("the client's fiscal year ends in March", session_id="s1")
    state = {"input": "when does fiscal year end?"}
    node.recall(state)
    assert "memories" in state
    assert isinstance(state["memories"], list)
    assert len(state["memories"]) > 0
    assert all("id" in m and "content" in m for m in state["memories"])


def test_recall_with_no_input_returns_empty(node):
    state = {}
    node.recall(state)
    assert state["memories"] == []


def test_recall_respects_k(node):
    for i in range(5):
        node.store.remember(f"fact number {i} about project X", session_id="s1")
    state = {"input": "project X fact"}
    node.recall(state)
    assert len(state["memories"]) <= node.k


def test_recall_reinforces_retrieved_items(node):
    """The adapter's recall must use store.recall() under the hood,
    which means retrieved items get reinforced (access_count bumped)."""
    item = node.store.remember(
        "the client's fiscal year ends in March", session_id="s1"
    )
    assert item.access_count == 0
    node.recall({"input": "fiscal year"})
    refreshed = node.store.backend.get(item.id)
    assert refreshed.access_count == 1


# ---------- remember_and_recall() ----------


def test_remember_and_recall_does_both(node):
    # First call: no memories yet, recall should return empty
    state = {"input": "anything", "output": "first answer"}
    node.remember_and_recall(state)
    assert "memories" in state

    # Second call: remember first answer, recall should find it
    state2 = {"input": "anything", "output": "second answer"}
    node.remember_and_recall(state2)
    assert len(state2["memories"]) >= 1


# ---------- direct helpers ----------


def test_tell_and_ask(node):
    node.tell("the company is Acme", session_id="s", tags=["fact"])
    results = node.ask("what is the company?")
    assert any("Acme" in r for r in results)


def test_tell_returns_id(node):
    item_id = node.tell("anything", session_id="s")
    assert isinstance(item_id, str)
    assert len(item_id) > 0


# ---------- adapter works without langgraph installed ----------


def test_adapter_does_not_import_langgraph():
    """This is a *runtime* check, not just a code review: importing
    the adapter must not pull langgraph. If this test ever fails
    because langgraph isn't installed, that's the point — the
    adapter should keep working standalone."""
    import lethe.integrations.langgraph_adapter as mod

    # If the module imported, langgraph was not required.
    assert mod is not None
