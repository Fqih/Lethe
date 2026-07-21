"""Tests for the Embedder protocol and default hash-based fake.

The Embedder is the one place where Lethe *could* couple to an external
SDK. We deliberately keep it behind a tiny interface so swapping in a
real model (sentence-transformers, OpenAI, Voyage, …) is a one-line
change at the call site, not a refactor of the core.
"""

from __future__ import annotations

import math

import pytest

from lethe.embeddings import Embedder, HashFakeEmbedder, cosine_similarity


# ---------- Embedder protocol shape ----------


def test_hash_embedder_satisfies_embedder_protocol():
    """The default embedder should be usable wherever an Embedder is expected."""
    e: Embedder = HashFakeEmbedder()
    vec = e.embed("hello world")
    assert isinstance(vec, list)
    assert all(isinstance(x, float) for x in vec)


# ---------- shape ----------


def test_embed_returns_fixed_length_vector():
    e = HashFakeEmbedder(dim=64)
    vec = e.embed("anything")
    assert len(vec) == 64


def test_embed_returns_unit_vector():
    """Embeddings should be L2-normalized so cosine similarity is just dot product."""
    e = HashFakeEmbedder()
    vec = e.embed("client's fiscal year ends in March")
    norm = math.sqrt(sum(x * x for x in vec))
    assert norm == pytest.approx(1.0, abs=1e-6)


def test_embed_deterministic_for_same_input():
    e = HashFakeEmbedder()
    a = e.embed("client's fiscal year ends in March")
    b = e.embed("client's fiscal year ends in March")
    assert a == b


def test_embed_handles_empty_string():
    """An empty input must not crash and must return a valid vector."""
    e = HashFakeEmbedder(dim=32)
    vec = e.embed("")
    assert len(vec) == 32
    # An all-zero vector has norm 0; the embedder should still produce
    # something well-defined (a zero vector is the only sane choice).
    assert all(x == 0.0 for x in vec)


def test_embed_handles_non_ascii():
    e = HashFakeEmbedder(dim=32)
    vec = e.embed("café — naïve façade 🦀")
    assert len(vec) == 32


# ---------- semantic-ish clustering ----------


def test_similar_texts_have_high_cosine_similarity():
    e = HashFakeEmbedder(dim=512)
    a = e.embed("the client's fiscal year ends in March")
    b = e.embed("client fiscal year ends in March")
    assert cosine_similarity(a, b) > 0.5


def test_unrelated_texts_have_low_cosine_similarity():
    e = HashFakeEmbedder(dim=512)
    a = e.embed("the client's fiscal year ends in March")
    b = e.embed("it's raining in tokyo today, bring an umbrella")
    sim = cosine_similarity(a, b)
    assert sim < 0.3


# ---------- cosine_similarity ----------


def test_cosine_similarity_identical_vectors_is_one():
    v = [0.6, 0.8]
    assert cosine_similarity(v, v) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors_is_zero():
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_cosine_similarity_opposite_vectors_is_minus_one():
    a = [1.0, 0.0]
    b = [-1.0, 0.0]
    assert cosine_similarity(a, b) == pytest.approx(-1.0)


def test_cosine_similarity_zero_vector_returns_zero():
    """A zero vector has no direction; similarity is undefined. We return
    zero rather than NaN to avoid poisoning downstream ranking."""
    a = [0.0, 0.0]
    b = [1.0, 0.0]
    assert cosine_similarity(a, b) == 0.0


def test_cosine_similarity_dimension_mismatch_raises():
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])
