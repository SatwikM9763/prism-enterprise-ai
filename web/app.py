"""A small local web page for asking PRISM questions and comparing its search methods.

It uses the same code as `prism ask` and `prism search`, and runs only on this computer.
Written answers need Ollama, and searching by meaning needs the [semantic] packages. Without
them the page still offers keyword search.
"""

import json
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
# Lets the page find PRISM even if the project folder has moved since it was installed.
sys.path.insert(0, str(ROOT / "src"))

from prism.answering import Answer, Answerer, LanguageModel, ModelUnavailable, OllamaModel  # noqa: E402
from prism.ingestion import chunk_document, load_corpus  # noqa: E402
from prism.models import SearchResult  # noqa: E402
from prism.retrieval import (  # noqa: E402
    BM25Retriever,
    DenseRetriever,
    Embedder,
    HybridRetriever,
    SentenceTransformerEmbedder,
)
from prism.retrieval.keyword import tokenize  # noqa: E402

HOST, PORT = "127.0.0.1", 8127  # 127.0.0.1 means other computers cannot open the page.
RESULT_COUNT = 3
MAX_QUESTION_LENGTH = 500
REPORTS = {
    "keyword": ROOT / "reports" / "keyword_baseline.json",
    "semantic": ROOT / "reports" / "semantic.json",
    "hybrid": ROOT / "reports" / "hybrid.json",
}

_WORD = re.compile(r"(\w+(?:,\w+)*)")


def mark_matches(text: str, question_words: set[str]) -> list[dict]:
    """Split text into pieces and say which pieces are words from the question."""
    return [
        {"text": piece, "match": not question_words.isdisjoint(tokenize(piece))}
        for piece in _WORD.split(text)
        if piece
    ]


def describe(result: SearchResult, question_words: set[str]) -> dict:
    chunk, metadata = result.chunk, result.chunk.metadata
    return {
        "rank": result.rank,
        "policy": mark_matches(metadata.title, question_words),
        "section": chunk.section_number,
        "heading": mark_matches(chunk.section_heading, question_words),
        "text": mark_matches(chunk.text, question_words),
        "doc_id": metadata.doc_id,
        "version": metadata.version,
        "effective_date": metadata.effective_date.isoformat(),
        "file": metadata.source_path,
    }


def describe_answer(answer: Answer) -> dict:
    return {
        "outcome": answer.outcome,
        "text": answer.text,
        "problem": answer.problem,
        "sources": [
            {
                "policy": c.chunk.metadata.title,
                "section": c.chunk.section_number,
                "heading": c.chunk.section_heading,
                "quote": c.quote,
            }
            for c in (answer.citations if answer.text else ())
        ],
    }


class PolicySearch:
    def __init__(
        self,
        directory: Path,
        embedder: Embedder | None = None,
        model: LanguageModel | None = None,
    ) -> None:
        documents = load_corpus(directory)
        self.policies = [document.metadata.title for document in documents]
        chunks = [chunk for document in documents for chunk in chunk_document(document)]
        keyword = BM25Retriever(chunks)
        self._retrievers = {"keyword": keyword}
        if embedder is not None:
            dense = DenseRetriever(chunks, embedder)
            self._retrievers["semantic"] = dense
            self._retrievers["hybrid"] = HybridRetriever([keyword, dense])
        best = self._retrievers.get("semantic", keyword)
        self._answerer = Answerer(best, model or OllamaModel())

    def answer(self, question: str) -> dict:
        return describe_answer(self._answerer.answer(question))

    def search(self, question: str) -> dict[str, list[dict]]:
        """Return the results of every available method, so the page can compare them."""
        words = set(tokenize(question))
        return {
            method: [describe(r, words) for r in retriever.search(question, RESULT_COUNT)]
            for method, retriever in self._retrievers.items()
        }


def load_embedder() -> Embedder | None:
    print("Getting PRISM ready. The first time, this downloads the language model...")
    try:
        return SentenceTransformerEmbedder()
    except (OSError, RuntimeError) as error:
        print(f"Searching by meaning is off: {error}")
        return None


def read_scores() -> dict[str, dict]:
    """Turn the saved `prism evaluate` reports into counts. Nothing is typed in by hand."""
    scores = {}
    for method, path in REPORTS.items():
        if path.is_file():
            retrieval = json.loads(path.read_text(encoding="utf-8"))["retrieval"]
            answerable, conflicting = retrieval["answerable"], retrieval["conflicting"]
            scores[method] = {
                "questions": answerable["questions"],
                "first": round(answerable["hit@1"] * answerable["questions"]),
                "top3": round(answerable["hit@3"] * answerable["questions"]),
                "conflicts": conflicting["questions"],
                "both_sides": round(conflicting["complete@3"] * conflicting["questions"]),
            }
    return scores


def read_answer_scores() -> dict[str, dict] | None:
    path = ROOT / "reports" / "answers.json"
    return json.loads(path.read_text(encoding="utf-8"))["answers"] if path.is_file() else None


def make_handler(policy_search: PolicySearch) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlsplit(self.path)
            if url.path == "/":
                page = (Path(__file__).parent / "index.html").read_bytes()
                self._send(200, "text/html", page)
            elif url.path == "/api/policies":
                self._send_json(200, {"policies": policy_search.policies})
            elif url.path == "/api/scores":
                self._send_json(200, {"scores": read_scores(), "answers": read_answer_scores()})
            elif url.path in ("/api/search", "/api/answer"):
                question = parse_qs(url.query).get("q", [""])[0].strip()
                if not question or len(question) > MAX_QUESTION_LENGTH:
                    message = f"Type a question of up to {MAX_QUESTION_LENGTH} characters."
                    self._send_json(400, {"error": message})
                elif url.path == "/api/search":
                    self._send_json(200, {"results": policy_search.search(question)})
                else:
                    try:
                        self._send_json(200, policy_search.answer(question))
                    except ModelUnavailable as error:
                        self._send_json(503, {"error": str(error)})
            else:
                self._send_json(404, {"error": "Page not found."})

        def _send_json(self, status: int, content: dict) -> None:
            body = json.dumps(content, ensure_ascii=False).encode("utf-8")
            self._send(status, "application/json", body)

        def _send(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            """Keep the Terminal window quiet."""

    return Handler


def already_running(address: str) -> bool:
    try:
        with urlopen(f"{address}/api/policies", timeout=2) as response:
            return "policies" in json.load(response)
    except (OSError, ValueError):
        return False


def main() -> int:
    address = f"http://{HOST}:{PORT}"
    if already_running(address):  # Checked first, so a second double-click is quick.
        print(f"PRISM is already running at {address}")
        if "--no-browser" not in sys.argv:
            webbrowser.open(address)
        return 0
    handler = make_handler(PolicySearch(ROOT / "data" / "policies", load_embedder()))
    try:
        server = ThreadingHTTPServer((HOST, PORT), handler)
    except OSError as error:
        print(f"Could not start PRISM: {error}")
        return 1
    print(f"PRISM is running at {address}")
    print("Keep this window open while you use the page. To stop, press Control + C.")
    if "--no-browser" not in sys.argv:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nPRISM stopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
