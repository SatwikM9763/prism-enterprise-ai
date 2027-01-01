"""BM25 keyword retrieval, the baseline every later method has to beat.

BM25 scores a chunk higher when it contains the words of the question, with three
adjustments: rare words count more than common ones, repeating a word helps less each
time (`k1`), and long chunks are penalised for matching by sheer size (`b`).

It needs no model and explains itself, but it only sees exact words. A question about
"vacation" will not find a section that says "annual leave".
"""

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence

from prism.models import Chunk, SearchResult
from prism.retrieval.base import validate_chunks, validate_query

_STOPWORD_TEXT = """
a an and are as at be been but by can could did do does for from had has have how i if in into is it
its may me must my of on or our shall should so than that the their them then there these they this
those to was we were what when where which who whom why will with would you your
"""
STOPWORDS = frozenset(_STOPWORD_TEXT.split())

_DIGIT_SEPARATOR = re.compile(r"(?<=\d),(?=\d)")
_TOKEN = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+")


def _strip_plural(word: str) -> str:
    """Harman's S-stemmer: joins 'receipts' and 'receipt' without damaging other words."""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and not word.endswith(("eies", "aies")):
        return word[:-3] + "y"
    if word.endswith("es") and not word.endswith(("aes", "ees", "oes")):
        return word[:-1]
    if word.endswith("s") and not word.endswith(("us", "ss")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, so that '₹5,00,000' and '500000' match."""
    text = unicodedata.normalize("NFKC", text).lower()
    words = _TOKEN.findall(_DIGIT_SEPARATOR.sub("", text))
    return [_strip_plural(word) for word in words if word not in STOPWORDS]


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be at least 0, and b must be between 0 and 1")
        self._chunks = validate_chunks(chunks)
        self._k1 = k1

        counts = [Counter(tokenize(chunk.search_text)) for chunk in self._chunks]
        lengths = [count.total() for count in counts]
        average = sum(lengths) / len(lengths) or 1.0
        self._length_penalty = [k1 * (1 - b + b * length / average) for length in lengths]

        # Inverted index: for each word, the chunks that contain it and how often.
        self._postings: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
        for position, count in enumerate(counts):
            for token, frequency in count.items():
                self._postings[token].append((position, frequency))

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Return the best matches. Chunks that share no word with the query are left out."""
        validate_query(query, top_k)
        scores: defaultdict[int, float] = defaultdict(float)
        total = len(self._chunks)
        # Each distinct word counts once. Sorting keeps floating-point sums repeatable.
        for token in sorted(set(tokenize(query))):
            postings = self._postings.get(token, [])
            rarity = math.log(1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for position, frequency in postings:
                saturation = frequency * (self._k1 + 1)
                scores[position] += (
                    rarity * saturation / (frequency + self._length_penalty[position])
                )

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [
            SearchResult(chunk=self._chunks[position], score=score, rank=rank)
            for rank, (position, score) in enumerate(ranked, start=1)
        ]
