from collections import Counter

import pytest

from prism.evaluation import EvaluationQuestion, Evidence, evaluate, load_questions
from prism.models import SearchResult
from prism.retrieval import BM25Retriever


class FixedRetriever:
    """Always returns the same chunks, so the correct metrics are known in advance."""

    name = "fixed"

    def __init__(self, chunks):
        self.results = [SearchResult(c, 1.0 / i, i) for i, c in enumerate(chunks, start=1)]

    def search(self, query, top_k=5):
        return self.results[:top_k]


def question(category, *evidence, id="Q1"):
    return EvaluationQuestion(id, category, "Question?", "Answer.", tuple(evidence))


def test_dataset_has_the_planned_mix(questions_path):
    questions = load_questions(questions_path)
    assert Counter(q.category for q in questions) == {
        "answerable": 24,
        "conflicting": 8,
        "unsupported": 8,
    }
    assert len({q.question for q in questions}) == 40


def test_every_quote_exists_in_the_policies(questions_path, chunks):
    for q in load_questions(questions_path):
        for evidence in q.evidence:
            assert any(evidence.is_in(chunk) for chunk in chunks), f"{q.id}: {evidence.quote}"


def test_metrics_match_known_ranks(chunks):
    # The fixed ranking puts chunk 0 first and chunk 1 second. Chunk 9 is never returned.
    first, second, absent = (
        Evidence(c.metadata.doc_id, c.text) for c in (chunks[0], chunks[1], chunks[9])
    )
    questions = [
        question("answerable", first, id="Q1"),
        question("answerable", second, id="Q2"),
        question("answerable", first, absent, id="Q3"),
        question("answerable", absent, id="Q4"),
        question("unsupported", id="Q5"),
    ]
    report = evaluate(questions, FixedRetriever(chunks[:5]), chunks)

    assert report["retrieval"] == {
        "answerable": {
            "questions": 4,
            "hit@1": 0.5,
            "complete@1": 0.25,
            "hit@3": 0.75,
            "complete@3": 0.5,
            "hit@5": 0.75,
            "complete@5": 0.5,
            "mrr@5": 0.625,
        }
    }
    assert report["questions"][2]["evidence_ranks"] == [1, None]
    assert report["top_score_range"]["unsupported"] == {"min": 1.0, "max": 1.0}


def test_a_quote_that_is_not_in_the_corpus_stops_the_evaluation(chunks):
    bad = question("answerable", Evidence("TRV-001", "This sentence was never written."))
    with pytest.raises(ValueError, match="quote not found"):
        evaluate([bad], FixedRetriever(chunks), chunks)


def test_evidence_rules_for_each_category():
    evidence = Evidence("TRV-001", "text")
    with pytest.raises(ValueError, match="cannot have evidence"):
        question("unsupported", evidence)
    with pytest.raises(ValueError, match="needs evidence"):
        question("answerable")
    with pytest.raises(ValueError, match="two documents"):
        question("conflicting", evidence, evidence)
    with pytest.raises(ValueError, match="unknown category"):
        question("maybe")


def test_broken_question_files_name_the_line(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text('\n{"id": "Q1"}\n')
    with pytest.raises(ValueError, match="line 2"):
        load_questions(path)


def test_baseline_evaluation_runs_and_is_repeatable(questions_path, chunks):
    questions = load_questions(questions_path)
    first = evaluate(questions, BM25Retriever(chunks), chunks)
    assert first == evaluate(questions, BM25Retriever(chunks), chunks)
    assert len(first["questions"]) == 40


@pytest.mark.parametrize(
    ("name", "counts"),
    [
        ("fresh_questions.jsonl", {"answerable": 20, "conflicting": 8, "unsupported": 16}),
        ("day8_questions.jsonl", {"answerable": 24, "conflicting": 8, "unsupported": 12}),
    ],
)
def test_newer_questions_are_new_and_quote_the_policies(name, counts, questions_path, chunks):
    newer = load_questions(questions_path.with_name(name))
    assert Counter(q.category for q in newer) == counts
    older = {
        q.question
        for path in questions_path.parent.glob("*questions.jsonl")
        if path.name != name
        for q in load_questions(path)
    }
    assert not {q.question for q in newer} & older
    for q in newer:
        assert all(any(e.is_in(chunk) for chunk in chunks) for e in q.evidence), q.id
        assert all(q.facts_in(q.reference_answer)), q.id


def test_facts_ignore_commas_and_capitals_but_not_other_numbers():
    evidence = (Evidence("TRV-001", "text"),)
    q = EvaluationQuestion("Q1", "answerable", "Who?", "A.", evidence, ("5000", "team lead|boss"))
    assert q.facts_in("Your Boss may approve ₹5,000.") == [True, True]
    assert q.facts_in("Nobody may approve ₹15,000.") == [False, False]
