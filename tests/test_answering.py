import pytest
from conftest import ROOT

from prism.answering import Answerer, ModelUnavailable, OllamaModel
from prism.answering.answerer import build_prompt, split_sentences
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
    """Plays the model. It picks the sentence holding the key words, then gives a set answer."""

    name = "scripted"

    def __init__(self, *readings, result="agree", settles=True, picks=True):
        self.readings, self.result, self.settles = readings, result, settles
        self.picks = picks  # False: nothing is picked at first, only found as the closest.
        self.prompts = []

    def complete(self, system, prompt, schema):
        fields = schema["properties"]
        if "result" in fields:
            return {"result": self.result}
        self.prompts.append(prompt)
        if "settles" in fields:
            return {"settles": self.settles}
        lines = [line for line in prompt.splitlines() if line.startswith("[")]
        found = [
            (number, answer)
            for words, answer in self.readings
            for number, line in enumerate(lines, 1)
            if words in line
        ]
        numbers = [number for number, _ in found]
        if "closest" in fields:
            return {"closest": (numbers or [1])[0], "also_settles": bool(numbers)}
        if "answer" in fields:
            return {"answer": found[0][1], "sentences": numbers}
        return {"sentences": numbers[:1] if self.picks else []}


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
    answer = ask(wifi, ALLOWED, FORBIDDEN, result="disagree")
    assert answer.outcome == "conflict"
    assert answer.text.splitlines() == [
        "Remote and Hybrid Work Policy: Yes, with the VPN on.",
        "Information Security and Acceptable Use Policy: No, even with the VPN.",
    ]
    assert {c.chunk.metadata.doc_id for c in answer.citations} == {"RMT-002", "SEC-003"}


@pytest.mark.parametrize("result", ["agree", "unrelated"])
def test_rules_that_do_not_disagree_give_the_first_answer(wifi, result):
    answer = ask(wifi, ALLOWED, (FORBIDDEN[0], "Use a hotspot."), result=result)
    assert (answer.outcome, answer.text) == ("answered", "Yes, with the VPN on.")


def test_yes_and_no_disagree_even_if_the_model_misses_it(wifi):
    assert ask(wifi, ALLOWED, FORBIDDEN, result="agree").outcome == "conflict"


def test_two_reasons_for_the_same_no_are_not_a_conflict(wifi):
    answer = ask(wifi, (ALLOWED[0], "No, not here."), FORBIDDEN, result="disagree")
    assert (answer.outcome, answer.text) == ("answered", "No, not here.")


def test_a_second_rule_about_something_else_is_dropped(wifi):
    other = (FORBIDDEN[0], "The policy does not cover this.")
    assert ask(wifi, ALLOWED, other, result="disagree").outcome == "answered"


def test_the_closest_sentence_is_used_if_nothing_was_picked(wifi):
    answer = ask(wifi, ALLOWED, picks=False)
    assert (answer.outcome, answer.text) == ("answered", "Yes, with the VPN on.")


def test_the_writer_sees_the_whole_section(wifi):
    model = ScriptedModel(ALLOWED)
    Answerer(wifi, model).answer("Is Wi-Fi allowed?")
    picking, checking, writing, _ = model.prompts
    assert "must not connect" in picking and "must not connect" not in writing
    assert "privacy filter" in writing and "privacy filter" not in checking


def test_a_number_brings_its_policy_sentence_with_it(chunks):
    claims = next(c.chunk_id for c in chunks if c.section_heading == "Submitting claims")
    text = "Within 30 days, and above ₹50,000 the department head approves it."
    answer = Answerer(FixedRetriever(chunks, claims), ScriptedModel(("within 30 days", text)))
    quotes = [c.quote for c in answer.answer("How do I claim?").citations]
    assert [quote.split()[0] for quote in quotes] == ["Expense", "Claims"]


@pytest.mark.parametrize(
    "text",
    [
        "Yes, for 45 minutes.",
        "",
        "Yes, for at least .",
        "Yes, airport Wi as long as the VPN is on.",
        "Yes, with the company: VPN.",
        "the reply to the employee, in one or two short, complete sentences",
    ],
)
def test_the_policy_wording_replaces_an_unusable_answer(wifi, text):
    answer = ask(wifi, (ALLOWED[0], text))
    assert answer.outcome == "answered"
    assert answer.text == "Public Wi-Fi may be used as long as the company VPN is switched on."
    assert answer.draft == text
    assert "own wording" in answer.note


def test_an_unusable_answer_gets_a_second_try_with_a_short_form(wifi):
    model = ScriptedModel((ALLOWED[0], "Yes, for 45 minutes."))
    complete = model.complete

    def better_when_short(system, prompt, schema):
        if list(schema["properties"]) == ["answer"]:
            return {"answer": "Yes, with the VPN on."}
        return complete(system, prompt, schema)

    model.complete = better_when_short
    answer = Answerer(wifi, model).answer("Is Wi-Fi allowed?")
    assert (answer.text, answer.note) == ("Yes, with the VPN on.", "")


def test_a_place_name_that_was_cut_short_is_noticed(chunks):
    hotels = next(c.chunk_id for c in chunks if c.section_heading == "Hotels")
    model = ScriptedModel(("nightly hotel limit", "You can spend ₹5,000 in Nag."))
    answer = Answerer(FixedRetriever(chunks, hotels), model).answer("Hotel limit in Nagpur?")
    assert "own wording" in answer.note


def test_a_rule_about_something_else_is_not_an_answer(wifi):
    answer = ask(wifi, (ALLOWED[0], "No, there is no pet insurance."), settles=False)
    assert (answer.outcome, answer.text, answer.citations) == ("not_found", "", ())


def cite(chunks, heading):
    chunk = next(c for c in chunks if c.section_heading == heading)
    return split_sentences([SearchResult(chunk, 1.0, 1)])


def test_code_compares_amounts_for_the_model(chunks):
    sentences = cite(chunks, "Submitting claims")
    prompt = build_prompt("I spent ₹48,000 20 days ago.", sentences, compare=True)
    assert "₹48,000 is not above ₹50,000." in prompt
    assert "20 days is within 30 days." in prompt
    assert "Facts" not in build_prompt("I spent ₹48,000 20 days ago.", sentences)
    assert "Facts" not in build_prompt("Who approves claims above ₹50,000?", sentences, True)


def test_the_model_is_told_when_a_place_is_abroad(chunks):
    prompt = build_prompt("Hotel limit in London?", cite(chunks, "Hotels"))
    assert "London is in another country, outside India." in prompt


@pytest.mark.parametrize(
    ("written", "mended"),
    [
        ("Within 3:0 days.", "Within 30 days."),
        ("Within .30 days [2].", "Within 30 days."),
    ],
)
def test_a_broken_number_is_mended_only_if_the_policy_has_the_same_digits(chunks, written, mended):
    claims = next(c.chunk_id for c in chunks if c.section_heading == "Submitting claims")
    retriever = FixedRetriever(chunks, claims)
    model = ScriptedModel(("within 30 days", written))
    assert Answerer(retriever, model).answer("How long do I have?").text == mended
    money = ScriptedModel(("above ₹50,000", "Above ₹50:000."))
    answer = Answerer(retriever, money).answer("Who approves it?")
    assert answer.text.startswith("Claims above ₹50,000")


def test_an_answer_must_name_a_real_sentence(wifi):
    class WrongNumber(ScriptedModel):
        def complete(self, system, prompt, schema):
            return {"sentences": [99], "closest": 99, "also_settles": True, "settles": True}

    assert Answerer(wifi, WrongNumber()).answer("Wi-Fi?").outcome == "not_found"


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
    model = ScriptedModel(("nightly hotel limit", "There is a limit."))
    answer = Answerer(FixedRetriever(chunks, hotels), model).answer(question)
    assert all(fact in prompt for prompt in model.prompts)
    assert note in answer.note


def test_cities_are_not_mentioned_when_they_do_not_matter(wifi):
    model = ScriptedModel(ALLOWED)
    answer = Answerer(wifi, model).answer("Is public Wi-Fi allowed in Pune?")
    assert not any("metro" in prompt for prompt in model.prompts)
    assert answer.note == ""
