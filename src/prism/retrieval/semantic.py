"""Semantic retrieval: compare meaning as vectors instead of comparing words.

The automated tests use a small fake embedder, so they run without the model. Results with the
real model are in `reports/semantic.json`.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from prism.models import Chunk, SearchResult
from prism.retrieval.base import Embedder, validate_chunks, validate_query

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# Pinned so that a change to the model on the Hub cannot silently change results.
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
# Written by `prism train`. The original model is never changed.
TRAINED_MODEL = Path("models/prism-minilm")


class SentenceTransformerEmbedder:
    """Runs all-MiniLM-L6-v2 locally. Needs `pip install -e ".[semantic]"`.

    The model has 22.7M parameters, so memory is not a concern on a 16 GB machine. It runs on
    the CPU by default: for 47 chunks that was faster than the Apple GPU ("mps"), and both
    gave the same rankings. After the first download it loads from disk, without the network.

    Pass `path` to run a fine-tuned copy from a folder instead of the original.
    """

    def __init__(self, device: str = "cpu", batch_size: int = 32, path: Path | None = None) -> None:
        if path is not None and not path.is_dir():
            raise RuntimeError(f"No trained model in {path}. Create it with: prism train")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                'Semantic retrieval needs extra packages: pip install -e ".[semantic]"'
            ) from error
        self.name = MODEL_NAME if path is None else f"fine-tuned:{path.name}"
        self._batch_size = batch_size
        if path is not None:
            self.model = SentenceTransformer(str(path), local_files_only=True, device=device)
            return
        options = {"revision": MODEL_REVISION, "device": device}
        try:
            self.model = SentenceTransformer(MODEL_NAME, local_files_only=True, **options)
        except OSError:  # Not downloaded yet.
            self.model = SentenceTransformer(MODEL_NAME, **options)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(
            list(texts), batch_size=self._batch_size, convert_to_numpy=True, show_progress_bar=False
        )


def _unit_vectors(vectors: np.ndarray, expected_rows: int) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != expected_rows:
        raise ValueError(f"embedder returned shape {vectors.shape} for {expected_rows} texts")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths > 0)


class DenseRetriever:
    """Exact cosine search. A vector database is unnecessary at this corpus size."""

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder) -> None:
        self._chunks = validate_chunks(chunks)
        self._embedder = embedder
        texts = [chunk.search_text for chunk in self._chunks]
        self._vectors = _unit_vectors(embedder.embed(texts), len(texts))

    @property
    def name(self) -> str:
        return f"dense:{self._embedder.name}"

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        validate_query(query, top_k)
        query_vector = _unit_vectors(self._embedder.embed([query]), 1)[0]
        scores = self._vectors @ query_vector
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            SearchResult(chunk=self._chunks[position], score=float(scores[position]), rank=rank)
            for rank, position in enumerate(order, start=1)
        ]
