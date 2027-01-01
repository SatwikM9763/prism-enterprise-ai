import math
from datetime import date

import numpy as np
import pytest

from prism.models import Chunk, DocumentMetadata
from prism.retrieval import BM25Retriever, DenseRetriever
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
