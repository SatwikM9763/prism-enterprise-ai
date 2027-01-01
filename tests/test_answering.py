import pytest
from conftest import ROOT

from prism.answering import Answerer, ModelUnavailable, OllamaModel
from prism.evaluation import evaluate_answers, load_questions
from prism.evaluation.dataset import EvaluationQuestion, Evidence
from prism.ingestion import chunk_document, load_corpus
from prism.models import SearchResult


class FixedRetriever:
    name = "fixed"

    def __init__(self, chunks, *chunk_ids):
        found = [next(c for c in chunks if c.chunk_id == i) for i in chunk_ids]
        self.results = [SearchResult(c, 1.0, rank) for rank, c in enumerate(found, start=1)]

    def search(self, query, top_k=5):
        return self.results[:top_k]


class ScriptedModel:
    """Reads each policy with a prepared answer, and cites the sentence holding its key words."""

    name = "scripted"

    def __init__(self, *readings, differ=False):
        self.readings, self.differ = readings, differ

    def complete(self, system, prompt, schema):
        if "rules_differ" in schema["properties"]:
            return {"rules_differ": self.differ}
        lines = [line for line in prompt.splitlines() if line.startswith("[")]
        for words, answer in self.readings:
            numbers = [n for n, line in enumerate(lines, 1) if words in line]
            if numbers:
                return {"sentences": numbers, "answers_question": True, "answer": answer}
        return {"sentences": [1], "answers_question": False, "answer": "Perhaps."}


ALLOWED = ("Public Wi-Fi may be used", "Yes, with the VPN on.")
FORBIDDEN = ("must not connect", "No, even with the VPN.")


@pytest.fixture
def wifi(chunks):
    def section(doc_id, number):
        return next(
            c.chunk_id for c in chunks if (c.metadata.doc_id, c.section_number) == (doc_id, number)
        )

    return FixedRetriever(chunks, section("RMT-002", "6"), section("SEC-003", "4"))


def ask(retriever, *readings, **kwargs):
    return Answerer(retriever, ScriptedModel(*readings, **kwargs)).answer("Is Wi-Fi allowed?")


def test_answer_quotes_the_policy_sentence_itself(wifi):
    answer = ask(wifi, ALLOWED)
    assert (answer.outcome, answer.text) == ("answered", "Yes, with the VPN on.")
    assert [(c.chunk.metadata.doc_id, c.quote) for c in answer.citations] == [
        ("RMT-002", "Public Wi-Fi may be used as long as the company VPN is switched on.")
    ]


def test_different_rules_in_two_policies_are_shown_as_a_conflict(wifi):
    answer = ask(wifi, ALLOWED, FORBIDDEN, differ=True)
    assert answer.outcome == "conflict"
    assert answer.text.splitlines() == [
        "Remote and Hybrid Work Policy: Yes, with the VPN on.",
        "Information Security and Acceptable Use Policy: No, even with the VPN.",
    ]
    assert {c.chunk.metadata.doc_id for c in answer.citations} == {"RMT-002", "SEC-003"}


def test_matching_rules_give_one_answer_from_the_first_policy(wifi):
    answer = ask(wifi, ALLOWED, FORBIDDEN, differ=False)
    assert (answer.outcome, answer.text) == ("answered", "Yes, with the VPN on.")


@pytest.mark.parametrize("text", ["", "Yes, for 45 minutes."])
def test_answers_without_backing_are_withheld(wifi, text):
    answer = ask(wifi, (ALLOWED[0], text))
    assert (answer.outcome, answer.text, answer.draft) == ("unverified", "", text)
    assert answer.problem


def test_an_answer_must_name_a_real_sentence(wifi):
    class WrongNumber(ScriptedModel):
        def complete(self, system, prompt, schema):
            return {"sentences": [99], "answers_question": True, "answer": "Yes."}

    assert Answerer(wifi, WrongNumber()).answer("Wi-Fi?").outcome == "unverified"


def test_not_found_shows_no_answer_or_sources(wifi):
    answer = ask(wifi)
    assert (answer.outcome, answer.text, answer.citations) == ("not_found", "", ())


def test_incomplete_replies_are_withheld(wifi):
    class Broken:
        name = "broken"

        def complete(self, system, prompt, schema):
            raise ValueError("the model did not return a complete answer")

    assert Answerer(wifi, Broken()).answer("Wi-Fi?").outcome == "unverified"


def test_a_stopped_ollama_gives_a_helpful_message():
    with pytest.raises(ModelUnavailable, match="Open the Ollama app"):
        OllamaModel(address="http://127.0.0.1:9").complete("", "", {})


def test_evaluation_counts_outcomes_and_evidence(wifi):
    evidence = (
        Evidence("RMT-002", "Public Wi-Fi may be used as long as the company VPN is switched on."),
        Evidence("SEC-003", "Employees must not connect company devices to public Wi-Fi"),
    )
    questions = [
        EvaluationQuestion("Q1", "answerable", "Wi-Fi?", "Yes.", evidence[:1]),
        EvaluationQuestion("Q2", "conflicting", "Wi-Fi?", "They disagree.", evidence),
    ]
    model = ScriptedModel(ALLOWED)
    report = evaluate_answers(questions, Answerer(wifi, model))
    assert report["answers"]["answerable"]["right_outcome_and_all_evidence_cited"] == 1
    assert report["answers"]["conflicting"]["outcome_correct"] == 0
    assert report["questions"][1]["evidence_cited"] == [True, False]


def test_practice_questions_are_separate_from_the_test_questions(questions_path):
    practice = ROOT / "data" / "development"
    chunks = [c for d in load_corpus(practice / "policies") for c in chunk_document(d)]
    questions = load_questions(practice / "questions.jsonl")
    for question in questions:
        for item in question.evidence:
            assert any(item.is_in(chunk) for chunk in chunks), question.id
    assert not {q.question for q in questions} & {
        q.question for q in load_questions(questions_path)
    }


class KeepsThePrompt(ScriptedModel):
    def complete(self, system, prompt, schema):
        self.prompt = prompt
        return super().complete(system, prompt, schema)


@pytest.mark.parametrize(
    ("question", "fact", "note"),
    [
        ("Hotel limit in Hyderabad?", "Hyderabad is a metro city.", "PRISM counts these"),
        ("Hotel limit in Bangalore?", "Bengaluru is a metro city.", "PRISM counts these"),
        ("Hotel limit in Jaipur?", "but not a metro city", "PRISM counts these"),
        ("Hotel limit in Pune?", "not known if Pune", "ask a person"),
    ],
)
def test_the_model_is_told_which_cities_are_metros(chunks, question, fact, note):
    hotels = next(c.chunk_id for c in chunks if c.section_heading == "Hotels")
    model = KeepsThePrompt(("nightly hotel limit", "There is a limit."))
    answer = Answerer(FixedRetriever(chunks, hotels), model).answer(question)
    assert fact in model.prompt
    assert note in answer.note


def test_cities_are_not_mentioned_when_they_do_not_matter(wifi):
    model = KeepsThePrompt(ALLOWED)
    answer = Answerer(wifi, model).answer("Is public Wi-Fi allowed in Pune?")
    assert "metro" not in model.prompt
    assert answer.note == ""
