"""A small local web page for asking PRISM questions, reading receipts and comparing searches.

It uses the same code as `prism ask`, `prism receipt` and `prism search`, and runs only on this
computer. A receipt is saved for the few seconds it takes to read it, then deleted. A policy PDF
that somebody adds is kept in the added-policies folder until they remove it.
Written answers need Ollama, and searching by meaning needs the [semantic] packages. Without
them the page still offers keyword search.
"""

import json
import re
import sys
import tempfile
import threading
import webbrowser
from collections.abc import Callable
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
# Lets the page find PRISM even if the project folder has moved since it was installed.
sys.path.insert(0, str(ROOT / "src"))

from prism.answering import Answer, Answerer, LanguageModel, ModelUnavailable, OllamaModel  # noqa: E402
from prism.evaluation import describe_findings, describe_receipt  # noqa: E402
from prism.ingestion import chunk_document, load_added, load_corpus  # noqa: E402
from prism.models import Document, SearchResult  # noqa: E402
from prism.receipts import (  # noqa: E402
    CannotRead,
    PolicyChecker,
    ReceiptReader,
    questions_for,
    read_rows,
)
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
MAX_FILE_BYTES = 20_000_000
SAMPLES = (ROOT / "data" / "receipts", ROOT / "data" / "policy-pdfs")
# The samples have fixed dates. Each is checked as if it were claimed this soon after its date,
# so the same sample gives the same result next year. A person's own receipt always uses today.
SAMPLE_CLAIMED_AFTER = timedelta(days=2)
ADDED_POLICIES = ROOT / "added-policies"
# Other websites cannot send this type to the page without permission, which PRISM never gives.
FILE_TYPE = "application/octet-stream"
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
        "effective_date": str(metadata.effective_date or ""),
        "file": metadata.source_path,
        "pages": chunk.pages,
    }


def describe_answer(answer: Answer) -> dict:
    return {
        "outcome": answer.outcome,
        "text": answer.text,
        "problem": answer.problem,
        "note": answer.note,
        "sources": [
            {
                "policy": c.chunk.metadata.title,
                "section": c.chunk.section_number,
                "heading": c.chunk.section_heading,
                "pages": c.chunk.pages,
                "quote": c.quote,
            }
            for c in (answer.citations if answer.text else ())
        ],
    }


def describe_policy(document: Document) -> dict:
    """What PRISM found in an added file, so a person can compare it with the PDF."""
    metadata = document.metadata
    return {
        "file": metadata.source_path,
        "title": metadata.title,
        "version": metadata.version,
        "effective_date": str(metadata.effective_date or ""),
        "sections": [[s.number, s.heading, s.pages] for s in document.sections],
        "notes": document.notes,
    }


def check_file_name(name: str) -> None:
    """Accept a plain PDF name only, so that a file cannot be written to another folder."""
    plain = name.isprintable() and not re.search(r"[/\\:]", name) and not name.startswith(".")
    if not plain or len(name.encode()) > 200 or not name.lower().endswith(".pdf"):
        raise CannotRead("Choose a PDF file with a short, simple name that ends in .pdf.")


class PolicySearch:
    def __init__(
        self,
        directory: Path,
        embedder: Embedder | None = None,
        model: LanguageModel | None = None,
        added: Path | None = None,
    ) -> None:
        self._documents = load_corpus(directory)
        self.policies = [document.metadata.title for document in self._documents]
        self._embedder = embedder
        self._model = model or OllamaModel()
        self._receipt_reader = ReceiptReader(self._model)
        # Receipts are compared with the main policies only. An added file could hold a second
        # wording of the same limit, and nobody has tested the check on it.
        self._checker = PolicyChecker([c for d in self._documents for c in chunk_document(d)])
        self._folder = added
        self._changing = threading.Lock()
        found, self.problems = load_added(added, self._documents) if added else ([], [])
        self._use(found)

    def _use(self, added: list[Document]) -> None:
        """Make the main and added policies searchable. The old index works until this is done."""
        chunks = [c for d in (*self._documents, *added) for c in chunk_document(d)]
        keyword = BM25Retriever(chunks)
        retrievers = {"keyword": keyword}
        if self._embedder is not None:
            dense = DenseRetriever(chunks, self._embedder)
            retrievers["semantic"] = dense
            retrievers["hybrid"] = HybridRetriever([keyword, dense])
        self._answerer = Answerer(retrievers.get("semantic", keyword), self._model)
        self._retrievers = retrievers
        self._added = added

    def describe_policies(self) -> dict:
        added = [describe_policy(document) for document in self._added]
        return {"policies": self.policies, "added": added, "problems": self.problems}

    def add_policy(self, name: str, content: bytes) -> dict:
        check_file_name(name)
        if self._folder is None:
            raise CannotRead("Adding policies is switched off.")
        with self._changing:
            if (self._folder / name).exists():
                raise CannotRead(f"{name} is already added. Remove it first to replace it.")
            with tempfile.TemporaryDirectory(prefix="prism-") as place:
                (Path(place) / name).write_bytes(content)
                found, problems = load_added(Path(place), [*self._documents, *self._added])
            if problems:
                raise CannotRead(f"{problems[0]}.")
            self._use([*self._added, *found])
            self._folder.mkdir(exist_ok=True)
            (self._folder / name).write_bytes(content)
        return self.describe_policies()

    def remove_policy(self, name: str) -> dict:
        """Remove an added policy. This deletes PRISM's own copy, never the original file."""
        with self._changing:
            kept = [d for d in self._added if d.metadata.source_path != name]
            if self._folder is None or len(kept) == len(self._added):
                raise CannotRead("That policy is not in the list any more.")
            (self._folder / name).unlink(missing_ok=True)
            self._use(kept)
        return self.describe_policies()

    def answer(self, question: str) -> dict:
        return describe_answer(self._answerer.answer(question))

    def receipt(self, content: bytes, is_sample: bool = False) -> dict:
        with tempfile.NamedTemporaryFile(prefix="prism-") as file:  # Deleted on leaving.
            file.write(content)
            file.flush()
            receipt = self._receipt_reader.read(read_rows(Path(file.name)))
        pretend = receipt.date + SAMPLE_CLAIMED_AFTER if is_sample and receipt.date else None
        findings = self._checker.check(receipt, pretend or date.today())
        return describe_receipt(receipt) | {
            "checks": describe_findings(findings),
            "extras": [[part.name, str(part.amount)] for part in receipt.extras],
            "sum_of_parts": str(receipt.sum_of_parts),
            "total_row": receipt.total_row,
            "questions": questions_for(receipt),
            "pretend_today": str(pretend or ""),
        }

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
    path = ROOT / "reports" / "answers-fresh.json"
    return json.loads(path.read_text(encoding="utf-8"))["answers"] if path.is_file() else None


def read_receipt_scores() -> dict | None:
    path = ROOT / "reports" / "receipts.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    return {
        "receipts": report["receipts"],
        "totals": report["fields_correct"]["total"],
        "fully_correct": report["fully_correct"],
    }


def read_check_scores() -> dict | None:
    path = ROOT / "reports" / "checks.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    return {key: report[key] for key in ("receipts", "checks", "checks_correct")}


def make_handler(policy_search: PolicySearch) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlsplit(self.path)
            if url.path == "/":
                page = (Path(__file__).parent / "index.html").read_bytes()
                self._send(200, "text/html", page)
            elif url.path == "/api/policies":
                self._send_json(200, policy_search.describe_policies())
            elif url.path == "/api/scores":
                scores = {"scores": read_scores(), "answers": read_answer_scores()}
                scores |= {"receipts": read_receipt_scores(), "checks": read_check_scores()}
                self._send_json(200, scores)
            elif url.path.startswith("/samples/"):
                # Only names in these folders are served, so no other file can be asked for.
                names = {path.name: path for folder in SAMPLES for path in folder.glob("*.*")}
                sample = names.get(url.path.removeprefix("/samples/"))
                if sample is None or sample.suffix not in (".jpg", ".pdf"):
                    self._send_json(404, {"error": "There is no such sample."})
                else:
                    kind = "application/pdf" if sample.suffix == ".pdf" else "image/jpeg"
                    self._send(200, kind, sample.read_bytes())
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

        def do_POST(self) -> None:
            url = urlsplit(self.path)
            length = self.headers.get("Content-Length", "")
            size = int(length) if length.isdecimal() else 0
            if url.path not in ("/api/receipt", "/api/policies"):
                self._send_json(404, {"error": "Page not found."})
            elif self.headers.get("Content-Type") != FILE_TYPE or not size:
                self._send_json(400, {"error": "Choose a photo or PDF that is not empty."})
            elif size > MAX_FILE_BYTES:
                self._send_json(413, {"error": "This file is over 20 MB. Choose a smaller one."})
            elif url.path == "/api/receipt":
                is_sample = "sample" in parse_qs(url.query)
                self._try(lambda: policy_search.receipt(self.rfile.read(size), is_sample))
            else:
                name = parse_qs(url.query).get("name", [""])[0]
                self._try(lambda: policy_search.add_policy(name, self.rfile.read(size)))

        def do_DELETE(self) -> None:
            # Browsers ask before another website may send this, and PRISM never says yes.
            url = urlsplit(self.path)
            if url.path != "/api/policies":
                self._send_json(404, {"error": "Page not found."})
            else:
                name = parse_qs(url.query).get("name", [""])[0]
                self._try(lambda: policy_search.remove_policy(name))

        def _try(self, work: Callable[[], dict]) -> None:
            try:
                self._send_json(200, work())
            except CannotRead as error:
                self._send_json(422, {"error": str(error)})
            except ValueError:
                message = "The model did not finish reading this receipt. Try again."
                self._send_json(422, {"error": message})
            except RuntimeError as error:  # Ollama or Apple's command line tools are missing.
                self._send_json(503, {"error": str(error)})
            except OSError:
                self._send_json(500, {"error": "PRISM could not save or remove this file."})

        def _send_json(self, status: int, content: dict) -> None:
            body = json.dumps(content, ensure_ascii=False).encode("utf-8")
            self._send(status, "application/json", body)

        def _send(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            is_text = content_type.startswith("text/") or content_type == "application/json"
            charset = "; charset=utf-8" if is_text else ""
            self.send_header("Content-Type", content_type + charset)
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
    handler = make_handler(
        PolicySearch(ROOT / "data" / "policies", load_embedder(), added=ADDED_POLICIES)
    )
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
