"""Command line entry point for searching, answering and measuring both."""

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from prism.answering import CONFLICT, NOT_FOUND, UNVERIFIED, Answerer, OllamaModel
from prism.evaluation import (
    evaluate,
    evaluate_answers,
    evaluate_checks,
    evaluate_receipts,
    load_questions,
)
from prism.ingestion import chunk_document, load_added, load_corpus
from prism.models import Chunk
from prism.receipts import PolicyChecker, ReceiptReader, headline, questions_for, read_rows
from prism.retrieval import METHODS, SentenceTransformerEmbedder, build_retriever
from prism.retrieval.semantic import TRAINED_MODEL

REPORTS = {
    "keyword": Path("reports/keyword_baseline.json"),
    "semantic": Path("reports/semantic.json"),
    "hybrid": Path("reports/hybrid.json"),
    "trained": Path("reports/trained.json"),
}
QUESTIONS = Path("data/evaluation/questions.jsonl")
FRESH_QUESTIONS = Path("data/evaluation/fresh_questions.jsonl")
ADDED_POLICIES = Path("added-policies")
OUTCOME_LABELS = {
    CONFLICT: "Two policies disagree.",
    NOT_FOUND: "The policies do not answer this question.",
    UNVERIFIED: "PRISM wrote an answer but could not verify it, so it is not shown.",
}


def _load_chunks(directory: Path, added: Path | None = None) -> list[Chunk]:
    """Load the main policies, and the added ones only where a command asks for them."""
    documents = load_corpus(directory)
    if added is not None:
        extra, problems = load_added(added, documents)
        documents += extra
        for problem in problems:
            print(f"Skipped {problem}", file=sys.stderr)
    return [chunk for document in documents for chunk in chunk_document(document)]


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
    retriever = build_retriever(args.method, _load_chunks(args.data, args.added))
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


def _ask(args: argparse.Namespace) -> None:
    retriever = build_retriever(args.method, _load_chunks(args.data, args.added))
    answer = Answerer(retriever, OllamaModel()).answer(args.question)
    if answer.outcome in OUTCOME_LABELS:
        print(OUTCOME_LABELS[answer.outcome])
    if answer.problem:
        print(f"Reason: {answer.problem}")
    if answer.text:
        print(answer.text)
        if answer.note:
            print(answer.note)
        for citation in answer.citations:
            print(f'\n- {citation.chunk.citation}\n  "{citation.quote}"')


def _evaluate_answers(args: argparse.Namespace) -> None:
    model = OllamaModel()
    answerer = Answerer(build_retriever(args.method, _load_chunks(args.data, args.added)), model)
    report = {"model_digest": model.digest()}
    report |= evaluate_answers(load_questions(args.questions), answerer, between=model.unload)
    _write(args.output, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    summary = {key: value for key, value in report.items() if key != "questions"}
    print(json.dumps(summary, indent=2))
    print(f"Full report: {args.output}")


def _receipt(args: argparse.Namespace) -> None:
    receipt = ReceiptReader(OllamaModel()).read(read_rows(args.file))
    currency = receipt.currency or "currency not printed"
    print(f"{receipt.shop or 'Shop not found'}, {receipt.date or 'date not found'}")
    for part in (*receipt.items, *receipt.extras):
        print(f"  {part.name}: {part.amount:,}")
    print(f"Total: {receipt.total:,} ({currency})")
    if receipt.adds_up:
        print("The amounts add up to the total.")
    else:
        print(f"Check this receipt: the amounts add up to {receipt.sum_of_parts:,}, not the total.")
    findings = PolicyChecker(_load_chunks(args.data)).check(receipt, args.on or date.today())
    print(f"\n{headline(findings)}:")
    for finding in findings:
        print(f"- {finding.topic} [{finding.verdict}]: {finding.text}")
        for citation in finding.citations:
            print(f'    {citation.chunk.citation}: "{citation.quote}"')
    print("\nQuestions to ask with prism ask:")
    for question in questions_for(receipt):
        print(f"- {question}")


def _evaluate_receipts(args: argparse.Namespace) -> None:
    model = OllamaModel()
    report = {"model": model.name, "model_digest": model.digest()}
    report |= evaluate_receipts(args.samples, args.group, ReceiptReader(model), read_rows)
    _write(args.output, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    print(f"Full report: {args.output}")


def _evaluate_checks(args: argparse.Namespace) -> None:
    model = OllamaModel()
    checker = PolicyChecker(_load_chunks(args.data))
    report = {"model": model.name, "model_digest": model.digest()}
    report |= evaluate_checks(args.samples, args.group, ReceiptReader(model), read_rows, checker)
    _write(args.output, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    print(f"Full report: {args.output}")


def _train(args: argparse.Namespace) -> None:
    from prism.training import (
        cross_validate,
        fine_tune,
        load_practice,
        summarise_folds,
        to_questions,
    )

    chunks = _load_chunks(args.data)
    facts = load_practice(args.practice)
    embedder = SentenceTransformerEmbedder()
    rows = cross_validate(embedder, facts, chunks)
    summary = summarise_folds(rows)
    # The earliest best score wins, so the model is changed no more than it needs to be.
    best = max(summary, key=lambda line: line["mrr@5"])
    report = {"chosen_epochs": best["epochs"], "by_epochs": summary, "questions": rows}
    _write(args.report, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for line in summary:
        print(line)
    print(f"Full report: {args.report}")
    if not best["epochs"]:
        print("Training did not help on the practice questions, so no model was saved.")
        return
    fine_tune(embedder, to_questions(facts), chunks, best["epochs"])
    embedder.model.save_pretrained(str(TRAINED_MODEL))
    print(f"Trained for {best['epochs']} epochs and saved to {TRAINED_MODEL}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prism", description="Search enterprise policies.")
    commands = parser.add_subparsers(required=True)

    def add(name: str, handler, help_text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--data", type=Path, default=Path("data/policies"))
        command.set_defaults(handler=handler)
        return command

    def add_added(command: argparse.ArgumentParser, default: Path | None) -> None:
        help_text = f"folder with your own policy PDFs (default: {default or 'not used'})"
        command.add_argument("--added", type=Path, default=default, help=help_text)

    def add_method(command: argparse.ArgumentParser, default: str = "keyword") -> None:
        command.add_argument(
            "--method",
            choices=METHODS,
            default=default,
            help=f"all except keyword need the [semantic] packages (default: {default})",
        )

    ingest = add("ingest", _ingest, "write all chunks and metadata to a JSONL file")
    ingest.add_argument("--output", type=Path, default=Path("artifacts/chunks.jsonl"))

    search = add("search", _search, "find policy sections for a question")
    add_method(search)
    add_added(search, ADDED_POLICIES)
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=3)

    evaluation = add("evaluate", _evaluate, "measure retrieval on the question set")
    add_method(evaluation)
    evaluation.add_argument("--questions", type=Path, default=QUESTIONS)
    evaluation.add_argument("--output", type=Path, help="default: one file per method in reports/")

    ask = add("ask", _ask, "write an answer and show the policy sentences behind it")
    add_method(ask, default="semantic")
    add_added(ask, ADDED_POLICIES)
    ask.add_argument("question")

    answers = add("evaluate-answers", _evaluate_answers, "measure written answers")
    add_method(answers, default="semantic")
    add_added(answers, None)
    answers.add_argument("--questions", type=Path, default=FRESH_QUESTIONS)
    answers.add_argument("--output", type=Path, default=Path("reports/answers-fresh.json"))

    receipt = add(
        "receipt", _receipt, "read a receipt and check it against the policies (Mac only)"
    )
    receipt.add_argument("file", type=Path)
    receipt.add_argument(
        "--on",
        type=date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="check the claim deadline as if it were this day (default: today)",
    )

    receipts = add("evaluate-receipts", _evaluate_receipts, "measure receipt reading")
    receipts.add_argument("--samples", type=Path, default=Path("data/receipts/receipts.jsonl"))
    receipts.add_argument("--group", choices=("practice", "test"), default="test")
    receipts.add_argument("--output", type=Path, default=Path("reports/receipts.json"))

    checks = add("evaluate-checks", _evaluate_checks, "measure the policy check of receipts")
    checks.add_argument("--samples", type=Path, default=Path("data/receipts/receipts.jsonl"))
    checks.add_argument("--group", default="policy-test")
    checks.add_argument("--output", type=Path, default=Path("reports/checks.json"))

    train = add("train", _train, "fine-tune the search model on the practice questions")
    train.add_argument("--practice", type=Path, default=Path("data/training/practice.jsonl"))
    train.add_argument("--report", type=Path, default=Path("reports/training.json"))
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
