"""Embeddings interface and a default hash-based fake.

The Embedder is the *one* place where Lethe could plausibly couple to an
external SDK (sentence-transformers, OpenAI, Voyage, Cohere, …). To keep
the core framework-agnostic, we hide everything behind a tiny structural
Protocol: anything with an ``embed(text) -> list[float]`` method works.

The default ``HashFakeEmbedder`` is deliberately dependency-free and
deterministic so tests and benchmarks run with no network access. It is
*not* meant to be a real semantic model — its job is to produce vectors
in which similar inputs cluster, just well enough to exercise the
retrieval/decay code paths.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable, Protocol, runtime_checkable


# Tokenizer used by the fake embedder. Word characters plus apostrophes
# inside words (``it's``); everything else splits. Keeping this simple
# is fine for a deterministic fake.
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[0-9]+")


@runtime_checkable
class Embedder(Protocol):
    """Anything that can turn text into a fixed-length vector.

    Implementations are expected to return an L2-normalized vector so
    that ``cosine_similarity(a, b)`` is just a dot product. The fake
    default satisfies this; real embedding APIs (sentence-transformers,
    OpenAI text-embedding-3, …) already do too.
    """

    def embed(self, text: str) -> list[float]: ...


# ---------------------------------------------------------------------------
# cosine similarity
# ---------------------------------------------------------------------------


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity in [-1, 1].

    Returns 0.0 if either vector is the zero vector (the direction is
    undefined in that case, and we do not want NaN poisoning ranking).
    Raises ``ValueError`` on dimension mismatch — silent broadcast would
    hide bugs that are easy to make and hard to find.
    """
    if len(a) != len(b):
        raise ValueError(
            f"cosine_similarity: dimension mismatch ({len(a)} vs {len(b)})"
        )
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / math.sqrt(norm_a * norm_b)


# ---------------------------------------------------------------------------
# Hash-based fake embedder
# ---------------------------------------------------------------------------


class HashFakeEmbedder:
    """A deterministic, dependency-free embedder for tests and demos.

    How it works:

      1. Tokenize the input into word unigrams, word bigrams, AND
         character trigrams of the lowercased text.
      2. For each token, hash it to one of ``dim`` buckets and
         increment that bucket.
      3. L2-normalize the resulting vector.

    Properties worth knowing:
      - Identical inputs → identical vectors (good for tests).
      - Overlapping vocabulary → non-zero similarity.
      - Character n-grams give fuzzy match: "headquartered" and
        "headquarters" share most trigrams, so a question worded
        either way retrieves the same fact. This is what makes the
        benchmark recall numbers meaningful (a pure word-bag
        embedder would score "what is the company called?" vs
        "the company name is Acme Corporation" near zero — too
        brittle to demonstrate anything).
      - Zero dependencies, zero network calls, zero model downloads.

    A real deployment should swap this for a sentence-transformer
    or hosted embedding API. The Protocol above means that's a
    one-line change at the call site.
    """

    def __init__(
        self,
        dim: int = 256,
        *,
        use_bigrams: bool = True,
        use_char_trigrams: bool = True,
    ) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive; got {dim}")
        self.dim = dim
        self.use_bigrams = use_bigrams
        self.use_char_trigrams = use_char_trigrams

    def _tokens(self, text: str) -> Iterable[str]:
        words = [w.lower() for w in _TOKEN_RE.findall(text)]
        if self.use_bigrams:
            for w in words:
                yield w
            for w1, w2 in zip(words, words[1:]):
                yield f"{w1}_{w2}"
        else:
            yield from words
        if self.use_char_trigrams:
            # Pad with spaces so the first and last trigrams include
            # word boundaries (helps short words).
            padded = f" {text.lower()} "
            for i in range(len(padded) - 2):
                yield padded[i : i + 3]

    @staticmethod
    def _bucket(token: str, dim: int) -> int:
        """Stable hash → bucket index. ``hash()`` is salted per-process,
        so we use a hashlib digest instead."""
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        # Take the first 8 bytes as an unsigned int.
        n = int.from_bytes(digest, "big", signed=False)
        return n % dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in self._tokens(text):
            vec[self._bucket(tok, self.dim)] += 1.0
        # L2 normalize. Zero vectors stay zero — that's the only sensible
        # result for empty inputs.
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            return vec
        return [x / norm for x in vec]
