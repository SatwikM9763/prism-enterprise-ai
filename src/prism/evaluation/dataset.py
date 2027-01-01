"""Load and validate evaluation questions."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from prism.models import Chunk

# What a finished system should do with each kind of question.
EXPECTED_BEHAVIOR = {
    "answerable": "answer",
    "unsupported": "abstain",
    "conflicting": "flag_conflict",
}


@dataclass(frozen=True, slots=True)
class Evidence:
    """A passage that must be found, quoted word for word from one document."""

    doc_id: str
    quote: str

    def is_in(self, chunk: Chunk) -> bool:
        # Ignoring line breaks means re-wrapping a policy does not break the dataset.
        return self.doc_id == chunk.metadata.doc_id and " ".join(self.quote.split()) in " ".join(
            chunk.text.split()
        )


@dataclass(frozen=True, slots=True)
class EvaluationQuestion:
    id: str
    category: str
    question: str
    reference_answer: str
    evidence: tuple[Evidence, ...]
    # Patterns that a complete answer must contain, such as "travel desk" or "12 months|a year".
    facts: tuple[str, ...] = ()

    def facts_in(self, text: str) -> list[bool]:
        """Say which facts the answer contains. Commas in numbers and capitals do not matter."""
        plain = re.sub(r"(?<=\d),(?=\d)", "", text)
        return [
            re.search(rf"(?<!\w)(?:{fact})", plain, re.IGNORECASE) is not None
            for fact in self.facts
        ]

    @property
    def expected_behavior(self) -> str:
        return EXPECTED_BEHAVIOR[self.category]

    def __post_init__(self) -> None:
        if self.category not in EXPECTED_BEHAVIOR:
            raise ValueError(f"{self.id}: unknown category {self.category!r}")
        if not self.question.strip() or not self.reference_answer.strip():
            raise ValueError(f"{self.id}: question and reference_answer are required")
        documents = {item.doc_id for item in self.evidence}
        if self.category == "unsupported" and self.evidence:
            raise ValueError(f"{self.id}: an unsupported question cannot have evidence")
        if self.category == "answerable" and not self.evidence:
            raise ValueError(f"{self.id}: an answerable question needs evidence")
        if self.category == "conflicting" and len(documents) < 2:
            raise ValueError(f"{self.id}: a conflict needs evidence from two documents")


def load_questions(path: Path) -> list[EvaluationQuestion]:
    questions = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            evidence = tuple(Evidence(**item) for item in record.pop("evidence"))
            facts = tuple(record.pop("facts", ()))
            questions.append(EvaluationQuestion(evidence=evidence, facts=facts, **record))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path.name} line {number}: {error}") from error
    if not questions:
        raise ValueError(f"{path.name} contains no questions")
    if len({question.id for question in questions}) != len(questions):
        raise ValueError(f"{path.name}: question ids must be unique")
    return questions
