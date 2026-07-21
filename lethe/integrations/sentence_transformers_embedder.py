"""SentenceTransformersEmbedder (Issue #2).

A real-world embedder wrapper around the ``sentence-transformers``
library. Use this when you want Lethe to use a small, fast,
locally-running embedding model instead of the bundled
``HashFakeEmbedder``.

Install the optional extra first::

    pip install "lethe-agent[sentence-transformers]"

Or directly::

    pip install sentence-transformers

Then::

    from lethe import MemoryStore, DecayConfig
    from lethe.integrations.sentence_transformers_embedder import (
        SentenceTransformersEmbedder,
    )

    embedder = SentenceTransformersEmbedder(model_name="all-MiniLM-L6-v2")
    store = MemoryStore(decay_config=DecayConfig(), embedder=embedder)

The embedder satisfies the existing ``Embedder`` Protocol
(``embed(text) -> list[float]``) so it slots into ``MemoryStore``
without any other changes.

Why a thin wrapper, not a full integration: ``Embedder`` is
already a Protocol with one default implementation (HashFakeEmbedder).
Adding a real model is just another class that satisfies the same
Protocol — no store-side changes needed.

Lazy import: ``sentence_transformers`` is imported inside
``__init__`` (and only there) so the dependency stays optional.
A user without it installed can still import this module — they
just can't construct a SentenceTransformersEmbedder.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from lethe.embeddings import Embedder

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer  # noqa: F401


class SentenceTransformersEmbedder:
    """``Embedder`` Protocol implementation backed by sentence-transformers.

    Args:
        model_name: HuggingFace model id, e.g.
            ``"all-MiniLM-L6-v2"`` (small, ~80MB, fast on CPU) or
            ``"all-mpnet-base-v2"`` (larger, better quality).
            The model is downloaded on first use.
        device: ``"cpu"``, ``"cuda"``, etc. Defaults to ``"cpu"``.
        normalize: if True (default), L2-normalize the output vector so
            cosine similarity is a plain dot product. Recommended.

    Example::

        embedder = SentenceTransformersEmbedder("all-MiniLM-L6-v2")
        v = embedder.embed("client fiscal year ends in March")
        # v is a list of ~384 floats (model-dependent).
    """

    name: str = "sentence_transformers"

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        *,
        device: str = "cpu",
        normalize: bool = True,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Install it with: pip install sentence-transformers "
                "(or `pip install lethe-agent[sentence-transformers]`)."
            ) from e

        self._model_name = model_name
        self._normalize = normalize
        # Lazy load the model. sentence-transformers downloads on first
        # instantiation if the model isn't cached.
        self._model = SentenceTransformer(model_name, device=device)

    def embed(self, text: str) -> list[float]:
        # ``encode`` returns a numpy array; normalize it; convert to list.
        vec = self._model.encode(
            text,
            normalize_embeddings=self._normalize,
            convert_to_numpy=True,
        )
        return [float(x) for x in vec]

    @property
    def dim(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    @property
    def model_name(self) -> str:
        return self._model_name


__all__ = ["SentenceTransformersEmbedder"]
