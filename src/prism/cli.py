"""Command line entry point: `prism ingest`, `prism search` and `prism evaluate`."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from prism.evaluation import evaluate, load_questions
from prism.ingestion import chunk_document, load_corpus
from prism.models import Chunk
from prism.retrieval import METHODS, build_retriever

REPORTS = {
    "keyword": Path("reports/keyword_baseline.json"),
    "semantic": Path("reports/semantic.json"),
    "hybrid": Path("reports/hybrid.json"),
}


def _load_chunks(directory: Path) -> list[Chunk]:
    return [chunk for document in load_corpus(directory) for chunk in chunk_document(document)]


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _ingest(args: argparse.Namespace) -> None:
    chunks = _load_chunks(args.data)
    lines = [json.dumps(chunk.to_dict(), ensure_ascii=False) for chunk in chunks]
    _write(args.output, "\n".join(lines) + "\n")
    documents = len({chunk.metadata.doc_id for chunk in chunks})
    print(f"Wrote {len(chunks)} chunks from {documents} documents to {args.output}")


def _search(args: argparse.Namespace) -> None:
    retriever = build_retriever(args.method, _load_chunks(args.data))
    results = retriever.search(args.query, args.top_k)
    if not results:
        print("No matching policy text was found.")
    for result in results:
        print(f"{result.rank}. {result.chunk.citation}  [score {result.score:.4g}]")
        print(f"   {' '.join(result.chunk.text.split())}\n")


def _evaluate(args: argparse.Namespace) -> None:
    chunks = _load_chunks(args.data)
    retriever = build_retriever(args.method, chunks)
    report = evaluate(load_questions(args.questions), retriever, chunks)
    output = args.output or REPORTS[args.method]
    _write(output, json.dumps(report, indent=2) + "\n")
    summary = {key: value for key, value in report.items() if key != "questions"}
    print(json.dumps(summary, indent=2))
    print(f"Full report: {output}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prism", description="Search enterprise policies.")
    commands = parser.add_subparsers(required=True)

    def add(name: str, handler, help_text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--data", type=Path, default=Path("data/policies"))
        command.set_defaults(handler=handler)
        return command

    def add_method(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--method",
            choices=METHODS,
            default="keyword",
            help="semantic and hybrid need the [semantic] packages (default: keyword)",
        )

    ingest = add("ingest", _ingest, "write all chunks and metadata to a JSONL file")
    ingest.add_argument("--output", type=Path, default=Path("artifacts/chunks.jsonl"))

    search = add("search", _search, "find policy sections for a question")
    add_method(search)
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=3)

    evaluation = add("evaluate", _evaluate, "measure retrieval on the question set")
    add_method(evaluation)
    evaluation.add_argument(
        "--questions", type=Path, default=Path("data/evaluation/questions.jsonl")
    )
    evaluation.add_argument("--output", type=Path, help="default: one file per method in reports/")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        args.handler(args)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
