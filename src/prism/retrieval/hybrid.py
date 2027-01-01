"""Hybrid retrieval: combine several rankings into one.

BM25 scores and cosine similarities are on different scales, so adding them would let one
side drown out the other. Reciprocal rank fusion ignores the scores and uses positions:
each retriever gives a chunk 1 / (k + rank) points, and the points are added up. A chunk
that both retrievers place high beats a chunk that only one of them likes.
"""

from collections import defaultdict
from collections.abc import Sequence

from prism.models import Chunk, SearchResult
from prism.retrieval.base import Retriever, validate_query

# k = 60 is the value from the original paper (Cormack, Clarke and Buettcher, 2009). It and
# the candidate count were fixed before the first evaluation, not tuned on the question set.
RRF_K = 60
CANDIDATES = 20


class HybridRetriever:
    def __init__(
        self, retrievers: Sequence[Retriever], k: int = RRF_K, candidates: int = CANDIDATES
    ) -> None:
        if len(retrievers) < 2:
            raise ValueError("hybrid retrieval needs at least two retrievers")
        if k < 0 or candidates < 1:
            raise ValueError("k must be at least 0, and candidates must be at least 1")
        self._retrievers = tuple(retrievers)
        self._k = k
        self._candidates = candidates

    @property
    def name(self) -> str:
        return f"hybrid-rrf:{'+'.join(retriever.name for retriever in self._retrievers)}"

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        validate_query(query, top_k)
        points: defaultdict[str, float] = defaultdict(float)
        found: dict[str, Chunk] = {}
        for retriever in self._retrievers:
            for result in retriever.search(query, max(top_k, self._candidates)):
                points[result.chunk.chunk_id] += 1 / (self._k + result.rank)
                found[result.chunk.chunk_id] = result.chunk

        # Equal points fall back to the chunk id, so the order is always repeatable.
        ranked = sorted(points.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [
            SearchResult(chunk=found[chunk_id], score=score, rank=rank)
            for rank, (chunk_id, score) in enumerate(ranked, start=1)
        ]
