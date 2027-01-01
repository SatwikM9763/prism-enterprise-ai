"""Build a retriever from its name, so every entry point offers the same methods."""

from collections.abc import Sequence

from prism.models import Chunk
from prism.retrieval.base import Embedder, Retriever
from prism.retrieval.hybrid import HybridRetriever
from prism.retrieval.keyword import BM25Retriever
from prism.retrieval.semantic import TRAINED_MODEL, DenseRetriever, SentenceTransformerEmbedder

METHODS = ("keyword", "semantic", "hybrid", "trained")


def build_retriever(
    method: str, chunks: Sequence[Chunk], embedder: Embedder | None = None
) -> Retriever:
    """Keyword loads no model, so it works without the extra packages.

    "trained" is semantic search with the copy of the model that `prism train` fine-tuned.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}, expected one of {', '.join(METHODS)}")
    if method == "keyword":
        return BM25Retriever(chunks)
    if embedder is None:
        embedder = SentenceTransformerEmbedder(path=TRAINED_MODEL if method == "trained" else None)
    dense = DenseRetriever(chunks, embedder)
    return HybridRetriever([BM25Retriever(chunks), dense]) if method == "hybrid" else dense
