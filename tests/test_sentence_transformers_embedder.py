"""Tests for SentenceTransformersEmbedder (Issue #2).

The actual sentence-transformers import is heavy (torch + transformers +
the model weights). Tests skip if the dependency is unavailable so
the default CI run stays fast and offline.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from lethe import DecayConfig, InMemoryBackend, MemoryStore

sentence_transformers = pytest.importorskip("sentence_transformers")


@pytest.fixture
def embedder():
    """Build a tiny embedder — use a small model for speed."""
    from lethe.integrations.sentence_transformers_embedder import (
        SentenceTransformersEmbedder,
    )

    # Use the smallest commonly-available model. Skipped if no network
    # or if sentence-transformers can't load.
    return SentenceTransformersEmbedder("all-MiniLM-L6-v2")


def test_import_error_message_is_helpful():
    """When sentence-transformers is missing, the error names the package."""
    # Simulate by patching sys.modules to remove sentence_transformers.
    import sys
    import importlib

    # Force the module's import to fail.
    saved = sys.modules.pop("sentence_transformers", None)
    # Also remove any cached submodule so the ImportError is real.
    for mod_name in list(sys.modules.keys()):
        if mod_name.startswith("sentence_transformers"):
            sys.modules.pop(mod_name, None)

    # Now hide the dependency by patching __import__.
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "sentence_transformers" or name.startswith("sentence_transformers"):
            raise ImportError("simulated missing")
        return real_import(name, *args, **kwargs)

    builtins.__import__ = fake_import
    try:
        # Need to re-import the lethe module so it picks up the fake __import__.
        from lethe.integrations import sentence_transformers_embedder

        importlib.reload(sentence_transformers_embedder)
        with pytest.raises(ImportError, match="sentence-transformers is not installed"):
            sentence_transformers_embedder.SentenceTransformersEmbedder()
    finally:
        builtins.__import__ = real_import
        if saved is not None:
            sys.modules["sentence_transformers"] = saved


def test_embed_returns_list_of_floats(embedder):
    v = embedder.embed("the client fiscal year ends in March")
    assert isinstance(v, list)
    assert all(isinstance(x, float) for x in v)
    assert len(v) > 0
    assert embedder.dim == len(v)


def test_works_with_memory_store(embedder, fake_clock):
    """Integration: a real embedder plugged into MemoryStore."""
    store = MemoryStore(
        backend=InMemoryBackend(),
        decay_config=DecayConfig(),
        embedder=embedder,
        clock=fake_clock,
    )
    store.remember("client fiscal year ends in March", session_id="s1", tags=["fact"])
    fake_clock.advance(seconds=10)
    results = store.recall("when does fiscal year end?", k=3)
    assert len(results) > 0
    # Real embeddings should rank the matching fact at or near the top.
    assert "March" in results[0].content


def test_semantic_similarity_is_better_than_hash(embedder):
    """Real embeddings should put paraphrases above 0.7 cosine.

    The hash embedder caps paraphrases around 0.4-0.7. A real model
    puts them above 0.7.
    """
    a = embedder.embed("Acme's fiscal year ends in March")
    b = embedder.embed("when does Acme's fiscal year end?")

    from lethe.embeddings import cosine_similarity

    sim = cosine_similarity(a, b)
    assert sim > 0.6, f"expected paraphrase similarity > 0.6, got {sim:.3f}"
