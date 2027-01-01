"""Score written answers: did PRISM do the right thing, and cite the right passages?

This does not judge the wording. Each answer is saved next to its reference answer, so a
person can read the two side by side.
"""

import time
from collections.abc import Callable, Sequence
from statistics import median
from typing import Any

from prism.answering import ANSWERED, CONFLICT, NOT_FOUND, UNVERIFIED, Answerer
from prism.evaluation.dataset import EvaluationQuestion

EXPECTED_OUTCOME = {
    "answerable": ANSWERED,
    "conflicting": CONFLICT,
    "unsupported": NOT_FOUND,
}


def _score_question(question: EvaluationQuestion, answerer: Answerer) -> dict[str, Any]:
    started = time.perf_counter()
    answer = answerer.answer(question.question)
    seconds = time.perf_counter() - started
    return {
        "id": question.id,
        "category": question.category,
        "question": question.question,
        "reference_answer": question.reference_answer,
        "outcome": answer.outcome,
        "outcome_correct": answer.outcome == EXPECTED_OUTCOME[question.category],
        "evidence_cited": [
            any(item.is_in(citation.chunk) for citation in answer.citations)
            for item in question.evidence
        ],
        "facts_stated": question.facts_in(answer.text),
        "answer": answer.text,
        "citations": [{"section": c.chunk.citation, "quote": c.quote} for c in answer.citations],
        "problem": answer.problem,
        "draft": answer.draft,
        "seconds": round(seconds, 1),
    }


def evaluate_answers(
    questions: Sequence[EvaluationQuestion],
    answerer: Answerer,
    between: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """Answer every question. `between` runs after every ten, to free the model's memory."""
    rows = []
    for count, question in enumerate(questions, start=1):
        rows.append(_score_question(question, answerer))
        if count % 10 == 0:
            between()
    summary = {}
    for category in EXPECTED_OUTCOME:
        group = [row for row in rows if row["category"] == category]
        if not group:
            continue
        summary[category] = {
            "questions": len(group),
            "outcome_correct": sum(row["outcome_correct"] for row in group),
            "withheld": sum(row["outcome"] == UNVERIFIED for row in group),
        }
        if category != "unsupported":
            summary[category]["right_outcome_and_all_evidence_cited"] = sum(
                row["outcome_correct"] and all(row["evidence_cited"]) for row in group
            )
        if any(row["facts_stated"] for row in group):
            summary[category]["right_outcome_and_all_facts_stated"] = sum(
                row["outcome_correct"] and all(row["facts_stated"]) for row in group
            )
    return {
        "answerer": answerer.name,
        "answers": summary,
        "median_seconds": median(row["seconds"] for row in rows),
        "questions": rows,
    }
