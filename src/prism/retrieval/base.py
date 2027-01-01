"""The contracts that let retrieval methods be swapped without changing other code."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from prism.models import Chunk, SearchResult


class Retriever(Protocol):
    """Anything that can rank chunks: keyword today, semantic and hybrid next."""

    @property
    def name(self) -> str: ...

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]: ...


class Embedder(Protocol):
    """Turns text into vectors, one row per text."""

    @property
    def name(self) -> str: ...

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def validate_chunks(chunks: Sequence[Chunk]) -> tuple[Chunk, ...]:
    if not chunks:
        raise ValueError("cannot build an index from zero chunks")
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ValueError("chunk ids must be unique")
    return tuple(chunks)


def validate_query(query: str, top_k: int) -> None:
    if not query.strip():
        raise ValueError("query must not be empty")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
