"""Score a retriever. This measures retrieval only, not the quality of written answers."""

from collections.abc import Sequence
from statistics import mean
from typing import Any

from prism.evaluation.dataset import EvaluationQuestion
from prism.models import Chunk
from prism.retrieval.base import Retriever

CUTOFFS = (1, 3, 5)


def _score_question(question: EvaluationQuestion, retriever: Retriever) -> dict[str, Any]:
    results = retriever.search(question.question, top_k=max(CUTOFFS))
    evidence_ranks = [
        next((result.rank for result in results if item.is_in(result.chunk)), None)
        for item in question.evidence
    ]
    return {
        "id": question.id,
        "category": question.category,
        "evidence_ranks": evidence_ranks,
        "top_score": round(results[0].score, 4) if results else 0.0,
        "retrieved": [result.chunk.chunk_id for result in results],
    }


def _summarise(rows: Sequence[dict[str, Any]]) -> dict[str, float | int]:
    ranks = [row["evidence_ranks"] for row in rows]
    summary: dict[str, float | int] = {"questions": len(rows)}
    for k in CUTOFFS:
        found = [[rank is not None and rank <= k for rank in question] for question in ranks]
        # hit: at least one passage found. complete: every passage found.
        summary[f"hit@{k}"] = round(mean(float(any(question)) for question in found), 4)
        summary[f"complete@{k}"] = round(mean(float(all(question)) for question in found), 4)
    best = [min((rank for rank in question if rank), default=None) for question in ranks]
    summary[f"mrr@{max(CUTOFFS)}"] = round(mean(1 / rank if rank else 0.0 for rank in best), 4)
    return summary


def evaluate(
    questions: Sequence[EvaluationQuestion], retriever: Retriever, chunks: Sequence[Chunk]
) -> dict[str, Any]:
    """Return summary metrics for each category, plus one row for each question.

    Unsupported questions have no correct passage, so they get no accuracy figure. Their top
    scores are reported instead, to show whether a score threshold could spot them.
    """
    for question in questions:
        for item in question.evidence:
            if not any(item.is_in(chunk) for chunk in chunks):
                raise ValueError(f"{question.id}: quote not found in {item.doc_id}: {item.quote}")

    rows = [_score_question(question, retriever) for question in questions]
    by_category: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_category.setdefault(row["category"], []).append(row)

    return {
        "retriever": retriever.name,
        "chunks": len(chunks),
        "retrieval": {
            category: _summarise(group)
            for category, group in by_category.items()
            if category != "unsupported"
        },
        "top_score_range": {
            category: {
                "min": min(row["top_score"] for row in group),
                "max": max(row["top_score"] for row in group),
            }
            for category, group in by_category.items()
        },
        "questions": rows,
    }
