import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import pytest
from app import ROOT, PolicySearch, make_handler


class FakeEmbedder:
    """Knows one thing, that beer is alcohol, so the tests run without the real model."""

    name = "fake"

    def embed(self, texts):
        found = [any(word in text.lower() for word in ("beer", "alcohol")) for text in texts]
        return np.array([[float(hit), 0.01] for hit in found])


@pytest.fixture(scope="module")
def address():
    handler = make_handler(PolicySearch(ROOT / "data" / "policies", FakeEmbedder()))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def search(address, question, method="keyword"):
    with urlopen(f"{address}/api/search?q={quote(question)}") as response:
        return json.load(response)["results"][method]


def test_page_says_it_does_not_write_answers(address):
    with urlopen(address) as response:
        assert "It does not write answers yet" in response.read().decode("utf-8")


def test_search_returns_the_hotel_section_with_matches_marked(address):
    results = search(address, "nightly hotel limit in metro cities")
    assert (results[0]["doc_id"], results[0]["section"]) == ("TRV-001", "3")
    text = "".join(piece["text"] for piece in results[0]["text"])
    assert "₹7,500 in metro cities" in text
    assert "metro" in [piece["text"] for piece in results[0]["text"] if piece["match"]]


def test_unknown_words_find_nothing(address):
    assert search(address, "xylophone") == []


@pytest.mark.parametrize("question", ["", "   ", "a" * 501])
def test_bad_questions_are_rejected(address, question):
    with pytest.raises(HTTPError) as error:
        search(address, question)
    assert error.value.code == 400


def test_meaning_finds_the_alcohol_rule_that_keywords_miss(address):
    question = "Can I claim a beer with dinner?"
    sections = {
        m: [(r["doc_id"], r["section"]) for r in search(address, question, m)]
        for m in ("keyword", "semantic", "hybrid")
    }
    assert ("TRV-001", "4") not in sections["keyword"]
    assert sections["semantic"][0] == ("TRV-001", "4")
    assert sections["hybrid"]


def test_only_keyword_search_is_offered_without_the_model():
    assert list(PolicySearch(ROOT / "data" / "policies").search("hotel")) == ["keyword"]


def test_scores_come_from_the_saved_reports(address):
    with urlopen(f"{address}/api/scores") as response:
        scores = json.load(response)["scores"]
    report = json.loads((ROOT / "reports" / "semantic.json").read_text(encoding="utf-8"))
    rows = [q for q in report["questions"] if q["category"] == "answerable"]
    assert scores["semantic"]["first"] == sum(1 in q["evidence_ranks"] for q in rows)
    assert set(scores) == {"keyword", "semantic", "hybrid"}
