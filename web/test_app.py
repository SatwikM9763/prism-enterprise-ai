import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

import pytest
from app import ROOT, PolicySearch, make_handler


@pytest.fixture(scope="module")
def address():
    handler = make_handler(PolicySearch(ROOT / "data" / "policies"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def search(address, question):
    with urlopen(f"{address}/api/search?q={quote(question)}") as response:
        return json.load(response)["results"]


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
