"""Load the practice questions used for training."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from prism.evaluation import EvaluationQuestion, Evidence


@dataclass(frozen=True, slots=True)
class PracticeFact:
    """One policy sentence and several questions that it answers.

    Questions about the same sentence stay together, so a sentence used for training is never
    also used to check the result.
    """

    id: str
    evidence: Evidence
    questions: tuple[str, ...]


def load_practice(path: Path) -> list[PracticeFact]:
    facts = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            evidence = Evidence(record["doc_id"], record["quote"])
            fact = PracticeFact(record["id"], evidence, tuple(record["questions"]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path.name} line {number}: {error}") from error
        if not fact.questions:
            raise ValueError(f"{fact.id}: at least one question is required")
        facts.append(fact)
    if not facts:
        raise ValueError(f"{path.name} contains no practice questions")
    return facts


def to_questions(facts: Sequence[PracticeFact]) -> list[EvaluationQuestion]:
    """Use the same question type as the evaluation, so both are scored by the same code."""
    return [
        EvaluationQuestion(
            id=f"{fact.id}-{number}",
            category="answerable",
            question=text,
            reference_answer=fact.evidence.quote,
            evidence=(fact.evidence,),
        )
        for fact in facts
        for number, text in enumerate(fact.questions, start=1)
    ]
