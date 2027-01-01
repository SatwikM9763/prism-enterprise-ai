import math
from datetime import date

import numpy as np
import pytest

from prism.models import Chunk, DocumentMetadata, SearchResult
from prism.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, build_retriever
from prism.retrieval.keyword import tokenize


def make_chunk(number, text):
    metadata = DocumentMetadata(
        "T-1", "", "1", date(2026, 1, 1), "owner", "dept", "Internal", "t.md", "hash"
    )
    return Chunk(f"T-1#{number}", text, str(number), "", metadata)


def test_tokenize_normalises_numbers_plurals_and_stopwords():
    assert tokenize("The receipts above ₹5,00,000") == ["receipt", "above", "500000"]
    assert tokenize("Policies for Wi-Fi, 2.5 hours") == ["policy", "wi", "fi", "2.5", "hour"]


def test_bm25_matches_a_hand_calculated_score():
    chunks = [make_chunk(1, "red apple"), make_chunk(2, "green pear")]
    result = BM25Retriever(chunks, k1=1.5, b=0.75).search("apple")
    # Equal lengths cancel the length term, and a frequency of 1 makes saturation 1,
    # so only the rarity term is left: ln(1 + (2 - 1 + 0.5) / (1 + 0.5)) = ln(2).
    assert [r.chunk.chunk_id for r in result] == ["T-1#1"]
    assert result[0].score == pytest.approx(math.log(2))


def test_bm25_prefers_rare_words_and_shorter_chunks():
    chunks = [
        make_chunk(1, "policy leave"),
        make_chunk(2, "policy travel"),
        make_chunk(3, "policy travel with many other unrelated words added here"),
    ]
    retriever = BM25Retriever(chunks)
    assert retriever.search("policy leave")[0].chunk.chunk_id == "T-1#1"
    assert [r.chunk.chunk_id for r in retriever.search("travel")] == ["T-1#2", "T-1#3"]


def test_bm25_returns_nothing_without_a_shared_word():
    retriever = BM25Retriever([make_chunk(1, "annual leave")])
    assert retriever.search("vacation") == []
    assert retriever.search("what is the") == []


def test_ranks_are_ordered_and_limited(chunks):
    results = BM25Retriever(chunks).search("paid leave days", top_k=4)
    assert [result.rank for result in results] == [1, 2, 3, 4]
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


@pytest.mark.parametrize(("query", "top_k"), [("  ", 5), ("leave", 0)])
def test_invalid_searches_are_rejected(chunks, query, top_k):
    with pytest.raises(ValueError):
        BM25Retriever(chunks).search(query, top_k)


def test_empty_index_is_rejected():
    with pytest.raises(ValueError, match="zero chunks"):
        BM25Retriever([])


class FakeEmbedder:
    """Two dimensions, time off and money, standing in for a real model."""

    name = "fake"
    concepts = ({"vacation", "leave", "holiday"}, {"money", "payment", "invoice"})

    def embed(self, texts):
        words = [set(text.lower().split()) for text in texts]
        return np.array([[len(w & c) for c in self.concepts] for w in words], dtype=float)


def test_dense_retriever_matches_meaning_where_bm25_cannot():
    chunks = [make_chunk(1, "invoice payment"), make_chunk(2, "annual leave")]
    dense = DenseRetriever(chunks, FakeEmbedder())

    assert BM25Retriever(chunks).search("vacation") == []
    top = dense.search("vacation", top_k=1)[0]
    assert (top.chunk.chunk_id, top.rank) == ("T-1#2", 1)
    assert top.score == pytest.approx(1.0)
    assert dense.name == "dense:fake"


def test_dense_retriever_handles_zero_vectors_and_bad_shapes():
    chunks = [make_chunk(1, "annual leave")]
    assert DenseRetriever(chunks, FakeEmbedder()).search("unknown")[0].score == 0.0

    class BrokenEmbedder(FakeEmbedder):
        def embed(self, texts):
            return np.zeros(3)

    with pytest.raises(ValueError, match="shape"):
        DenseRetriever(chunks, BrokenEmbedder())


class ListRetriever:
    """Returns chunks in a fixed order, so the fused ranking can be worked out by hand."""

    def __init__(self, name, chunks):
        self.name = name
        self.chunks = chunks

    def search(self, query, top_k=5):
        found = enumerate(self.chunks[:top_k], start=1)
        return [SearchResult(chunk, 100.0 / rank, rank) for rank, chunk in found]


def test_hybrid_matches_hand_calculated_points():
    a, b, c = (make_chunk(number, "text") for number in (1, 2, 3))
    hybrid = HybridRetriever([ListRetriever("x", [a, b]), ListRetriever("y", [b, c])], k=60)
    results = hybrid.search("question")

    # b is second in one list and first in the other, so it beats a, which is in only one.
    assert [r.chunk.chunk_id for r in results] == ["T-1#2", "T-1#1", "T-1#3"]
    assert [r.score for r in results] == pytest.approx([1 / 62 + 1 / 61, 1 / 61, 1 / 62])
    assert [r.rank for r in results] == [1, 2, 3]
    assert hybrid.name == "hybrid-rrf:x+y"


def test_hybrid_breaks_ties_the_same_way_every_time():
    a, b = make_chunk(1, "text"), make_chunk(2, "text")
    hybrid = HybridRetriever([ListRetriever("x", [b]), ListRetriever("y", [a])])
    assert [r.chunk.chunk_id for r in hybrid.search("question")] == ["T-1#1", "T-1#2"]


def test_hybrid_still_works_when_keyword_finds_nothing():
    chunks = [make_chunk(1, "invoice payment"), make_chunk(2, "annual leave")]
    results = build_retriever("hybrid", chunks, FakeEmbedder()).search("vacation", top_k=1)
    assert results[0].chunk.chunk_id == "T-1#2"


def test_hybrid_rejects_bad_settings():
    one = ListRetriever("x", [])
    with pytest.raises(ValueError, match="at least two"):
        HybridRetriever([one])
    with pytest.raises(ValueError, match="candidates"):
        HybridRetriever([one, one], candidates=0)


def test_methods_are_built_by_name():
    chunks = [make_chunk(1, "annual leave")]
    assert build_retriever("keyword", chunks).name == "bm25"
    assert build_retriever("semantic", chunks, FakeEmbedder()).name == "dense:fake"
    with pytest.raises(ValueError, match="unknown method"):
        build_retriever("magic", chunks)
