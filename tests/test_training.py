from collections import Counter

import pytest

from prism.evaluation import load_questions
from prism.training import load_practice, summarise_folds, to_questions


@pytest.fixture(scope="module")
def facts(questions_path):
    return load_practice(questions_path.parents[1] / "training" / "practice.jsonl")


def plain(text):
    return " ".join(text.split())


def test_each_practice_quote_is_in_exactly_one_section(facts, chunks):
    for fact in facts:
        assert sum(fact.evidence.is_in(chunk) for chunk in chunks) == 1, fact.id


def test_practice_and_evaluation_never_share_a_question_or_a_policy_sentence(facts, questions_path):
    evaluation = load_questions(questions_path)
    asked = {q.question.lower() for q in evaluation}
    quotes = {plain(e.quote) for q in evaluation for e in q.evidence}
    for fact in facts:
        assert not asked & {q.lower() for q in fact.questions}, fact.id
        quote = plain(fact.evidence.quote)
        assert not any(quote in other or other in quote for other in quotes), fact.id


def test_practice_questions_are_unique_and_keep_their_evidence(facts):
    questions = to_questions(facts)
    assert max(Counter(q.question.lower() for q in questions).values()) == 1
    assert questions[0].evidence == (facts[0].evidence,)
    assert len({q.id for q in questions}) == len(questions) == sum(len(f.questions) for f in facts)


def test_summary_counts_ranks_for_each_epoch():
    rows = [{"rank_by_epoch": [2, 1]}, {"rank_by_epoch": [None, 4]}]
    assert summarise_folds(rows) == [
        {"epochs": 0, "questions": 2, "first": 0, "top3": 1, "mrr@5": 0.25},
        {"epochs": 1, "questions": 2, "first": 1, "top3": 1, "mrr@5": 0.625},
    ]


def test_bad_practice_files_are_rejected(tmp_path):
    path = tmp_path / "practice.jsonl"
    path.write_text('{"id": "P1", "doc_id": "T-1", "quote": "Text."}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_practice(path)
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no practice questions"):
        load_practice(path)
