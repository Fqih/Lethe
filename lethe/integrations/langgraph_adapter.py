"""LangGraph integration for Lethe (reference implementation).

This module is a *thin* wrapper around ``MemoryStore`` for use inside a
LangGraph ``StateGraph``. It is a reference integration, not a core
dependency — the core ``lethe`` package does not import langgraph, and
you can use ``MemoryStore`` directly without this module.

What it provides:

  - ``LetheMemoryNode`` — a small class whose methods are usable as
    LangGraph node functions (callable, ``(state) -> state``).
  - ``lethe_state_keys`` — the recommended keys to put on a
    LangGraph state dict so the nodes can find the agent's input
    and write its memories.

Why a class rather than bare functions:

  - The class holds the ``MemoryStore`` once, so a single node
    instance is reused across all LangGraph invocations. Each
    LangGraph run hits the same store and shares memories.
  - It exposes multiple node methods (``remember``, ``recall``,
    ``remember_and_recall``) so the caller picks the wiring that
    fits their graph.

Usage with LangGraph (assuming ``langgraph`` is installed)::

    from langgraph.graph import StateGraph, END
    from lethe import MemoryStore, DecayConfig
    from lethe.integrations.langgraph_adapter import (
        LetheMemoryNode, lethe_state_keys,
    )

    store = MemoryStore(backend="sqlite", decay_config=DecayConfig())
    memory = LetheMemoryNode(store, k=5)

    graph = StateGraph(dict)
    graph.add_node("recall", memory.recall)
    graph.add_node("agent", my_agent_node)  # user's LLM call
    graph.add_node("remember", memory.remember)
    graph.set_entry_point("recall")
    graph.add_edge("recall", "agent")
    graph.add_edge("agent", "remember")
    graph.add_edge("remember", END)
    app = graph.compile()
"""

from __future__ import annotations

from typing import Any

from lethe.memory_item import MemoryItem
from lethe.store import MemoryStore


# Recommended keys on the LangGraph state dict. We don't enforce a
# schema (LangGraph state is just a dict by default) — these names
# are what the node methods read and write.
lethe_state_keys = {
    "input": "user's current message / query (str)",
    "output": "agent's response to be remembered (str)",
    "session_id": "session identifier for memory tagging (str)",
    "memory_tags": "list of tag strings to apply to the captured output",
    "memories": "list of {id, content} dicts populated by recall()",
}


class LetheMemoryNode:
    """A drop-in memory node for LangGraph graphs.

    The methods are designed to be passed directly to
    ``graph.add_node(name, method)``. They take and return a state
    dict (LangGraph's default state type). They do *not* depend on
    any LangGraph import — they're plain callables, so they're
    trivially testable without installing LangGraph.

    Pick one of ``remember``, ``recall``, or ``remember_and_recall``
    depending on how you want to wire the graph. The split-node
    pattern (``recall`` before the agent, ``remember`` after) gives
    you the most control; ``remember_and_recall`` is the one-shot
    version for simpler graphs.
    """

    def __init__(self, store: MemoryStore, *, k: int = 5) -> None:
        if k <= 0:
            raise ValueError(f"k must be positive; got {k}")
        self.store = store
        self.k = k

    # ------------------------------------------------------------------
    # Node methods — each is a (state) -> state callable.
    # ------------------------------------------------------------------

    def remember(self, state: dict[str, Any]) -> dict[str, Any]:
        """Capture ``state["output"]`` as a memory item.

        No-op if ``output`` is missing or empty. Does not modify
        ``state`` in place — returns the same dict with the same
        content (callers using LangGraph's state diffing see no
        spurious updates).
        """
        content = state.get("output")
        if not content:
            return state
        session_id = state.get("session_id", "default")
        tags = list(state.get("memory_tags") or [])
        self.store.remember(content, session_id=session_id, tags=tags)
        return state

    def recall(self, state: dict[str, Any]) -> dict[str, Any]:
        """Populate ``state["memories"]`` from the current query.

        ``state["memories"]`` becomes a list of ``{"id", "content"}``
        dicts (not MemoryItem objects — LangGraph state is plain
        data, and serializing dataclasses across graph runs is
        error-prone). The reinforcement side-effect still runs: every
        recalled item has its access_count bumped and last_accessed
        updated, just like a direct ``store.recall()`` call.
        """
        query = state.get("input", "")
        if not query:
            state["memories"] = []
            return state
        items: list[MemoryItem] = self.store.recall(query, k=self.k)
        state["memories"] = [
            {"id": item.id, "content": item.content} for item in items
        ]
        return state

    def remember_and_recall(
        self, state: dict[str, Any]
    ) -> dict[str, Any]:
        """One-shot: capture the previous output, then retrieve for the new input.

        Useful when the graph has a single memory node that runs once
        per turn. The order is *remember first, then recall* — that
        way a turn where the user re-asks the same question benefits
        from the just-captured answer being in the store.
        """
        state = self.remember(state)
        state = self.recall(state)
        return state

    # ------------------------------------------------------------------
    # Convenience for direct (non-LangGraph) use
    # ------------------------------------------------------------------

    def ask(self, query: str, *, session_id: str = "default") -> list[str]:
        """Recall-only helper for direct callers. Returns content strings."""
        items = self.store.recall(query, k=self.k)
        return [item.content for item in items]

    def tell(
        self,
        content: str,
        *,
        session_id: str = "default",
        tags: list[str] | None = None,
    ) -> str:
        """Capture-only helper. Returns the new memory item's id."""
        item = self.store.remember(
            content,
            session_id=session_id,
            tags=list(tags or []),
        )
        return item.id


__all__ = ["LetheMemoryNode", "lethe_state_keys"]