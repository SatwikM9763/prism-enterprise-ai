import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import app
import numpy as np
import pytest
from app import ROOT, PolicySearch, make_handler

from prism.answering import ModelUnavailable
from prism.receipts import CannotRead, Row


class FakeEmbedder:
    """Knows one thing, that beer is alcohol, so the tests run without the real model."""

    name = "fake"

    def embed(self, texts):
        found = [any(word in text.lower() for word in ("beer", "alcohol")) for text in texts]
        return np.array([[float(hit), 0.01] for hit in found])


class FakeModel:
    """Always cites the alcohol rule, unless the question says the model is off."""

    name = "fake"

    def complete(self, system, prompt, schema):
        if "total_line" in schema["properties"]:
            return {
                "is_receipt": True,
                "kind": "meal",
                "shop_line": 1,
                "total_line": 3,
                "item_lines": [2],
                "alcohol_lines": [2],
            }
        if "offline" in prompt:
            raise ModelUnavailable("Ollama is not running. Open the Ollama app.")
        lines = [line for line in prompt.splitlines() if line.startswith("[")]
        numbers = [n for n, line in enumerate(lines, 1) if "Alcohol is not" in line]
        return {
            "sentences": numbers,
            "settles": bool(numbers),
            "closest": 1,
            "also_settles": False,
            "answer": "No, alcohol is not paid.",
        }


@pytest.fixture(scope="module")
def address():
    policies = ROOT / "data" / "policies"
    handler = make_handler(PolicySearch(policies, FakeEmbedder(), FakeModel()))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def search(address, question, method="keyword"):
    with urlopen(f"{address}/api/search?q={quote(question)}") as response:
        return json.load(response)["results"][method]


def test_answer_names_its_policy_section(address):
    with urlopen(f"{address}/api/answer?q={quote('Can I claim a beer?')}") as response:
        answer = json.load(response)
    assert (answer["outcome"], answer["text"]) == ("answered", "No, alcohol is not paid.")
    assert answer["sources"] == [
        {
            "policy": "Travel and Expense Policy",
            "section": "4",
            "heading": "Meals and daily allowance",
            "quote": "Alcohol is not reimbursable.",
        }
    ]


def test_page_is_told_how_to_fix_a_missing_model(address):
    with pytest.raises(HTTPError) as error:
        urlopen(f"{address}/api/answer?q=offline")
    assert error.value.code == 503
    assert "Open the Ollama app" in json.load(error.value)["error"]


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
    with urlopen(f"{address}/api/scores") as response:
        answers = json.load(response)["answers"]
    saved = json.loads((ROOT / "reports" / "answers-fresh.json").read_text(encoding="utf-8"))
    for category, score in answers.items():
        rows = [q for q in saved["questions"] if q["category"] == category]
        assert score["outcome_correct"] == sum(q["outcome_correct"] for q in rows)
    assert answers["answerable"]["right_outcome_and_all_facts_stated"] == 13
    assert set(scores) == {"keyword", "semantic", "hybrid"}


def send_receipt(address, content, kind="application/octet-stream"):
    request = Request(f"{address}/api/receipt", content, {"Content-Type": kind})
    with urlopen(request) as response:
        return json.load(response)


def test_a_receipt_comes_back_with_questions_and_is_then_deleted(address, monkeypatch):
    seen = []

    def fake_read(path):
        seen.append((path, path.read_bytes()))
        return [Row(text, text) for text in ("Test Bar", "Beer 300.00", "Total Rs. 300.00")]

    monkeypatch.setattr(app, "read_rows", fake_read)
    receipt = send_receipt(address, b"a photo")
    assert (receipt["shop"], receipt["total"], receipt["adds_up"]) == ("Test Bar", "300.00", True)
    assert "Is alcohol reimbursable?" in receipt["questions"]
    alcohol = receipt["checks"]["findings"][0]
    assert (alcohol["topic"], alcohol["verdict"]) == ("Alcohol", "problem")
    assert alcohol["sources"][0]["quote"] == "Alcohol is not reimbursable."
    path, content = seen[0]
    assert content == b"a photo"
    assert not path.exists()


def test_receipt_problems_reach_the_page(address, monkeypatch):
    def refuse(path):
        raise CannotRead("This PDF has a password.")

    monkeypatch.setattr(app, "read_rows", refuse)
    with pytest.raises(HTTPError) as error:
        send_receipt(address, b"locked")
    assert error.value.code == 422
    assert json.load(error.value)["error"] == "This PDF has a password."


def test_other_websites_cannot_send_receipts(address):
    with pytest.raises(HTTPError) as error:
        send_receipt(address, b"a photo", kind="text/plain")
    assert error.value.code == 400


def test_only_sample_receipts_are_served(address):
    with urlopen(f"{address}/samples/practice-dinner.jpg") as response:
        assert response.headers["Content-Type"] == "image/jpeg"
    for name in ("receipts.jsonl", "..%2F..%2FREADME.md", "missing.jpg"):
        with pytest.raises(HTTPError) as error:
            urlopen(f"{address}/samples/{name}")
        assert error.value.code == 404
