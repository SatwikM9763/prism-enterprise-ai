import shutil
import sys
from datetime import date

import pytest
from conftest import ROOT

from prism.ingestion import DocumentError, chunk_document, load_added, load_document
from prism.ingestion.pdf import Line, build_document

SAMPLES = ROOT / "data" / "policy-pdfs"


def page(*rows, number=1):
    """Lay out rows from top to bottom. A row is its text, then (size, bold) if it stands out."""
    lines = []
    for place, row in enumerate(rows):
        text, size, bold = (row, 11, False) if isinstance(row, str) else row
        y = 0.12 + place * 0.03
        lines.append(Line(text, 0.1, 0.1 + len(text) * 0.008, y, 0.015, size, bold, number))
    return lines


def build(*pages):
    return build_document(pages, "my-policy.pdf", "0" * 64)


def outline(document):
    return [(s.number, s.heading, s.text, s.pages) for s in document.sections]


def test_numbered_headings_become_sections_with_page_numbers():
    document = build(
        page(
            ("Pet Policy", 20, True),
            "Policy ID: PET-009 | Version 2.10",
            "Effective from 05/12/2026",
            ("1. Dogs", 13, True),
            "Dogs may come on Fridays. The steps are:",
            "1. Ask your manager",
            "2. Bring a lead",
        ),
        page(("2. Cats", 13, True), "Cats stay at home.", number=2),
    )
    metadata = document.metadata
    assert (metadata.title, metadata.doc_id, metadata.version) == ("Pet Policy", "PET-009", "2.10")
    assert metadata.effective_date == date(2026, 12, 5)
    steps = "Dogs may come on Fridays. The steps are:\n\n1. Ask your manager\n\n2. Bring a lead"
    assert outline(document) == [
        ("1", "Dogs", steps, "1"),
        ("2", "Cats", "Cats stay at home.", "2"),
    ]
    assert chunk_document(document)[1].citation == "PET-009 v2.10, section 2 (Cats), page 2"


def test_missing_details_are_said_and_not_guessed():
    document = build(page(("Dogs", 11, True), "Dogs may come.", ("Cats", 11, True), "No cats."))
    assert document.metadata.effective_date is None
    chunks = chunk_document(document)
    assert [c.citation for c in chunks] == [
        "my-policy (version not stated), section (Dogs), page 1",
        "my-policy (version not stated), section (Cats), page 1",
    ]
    assert len({c.chunk_id for c in chunks}) == 2
    assert chunks[0].to_dict()["metadata"]["effective_date"] is None


def test_headers_page_numbers_and_contents_are_left_out():
    def framed(number, *rows):
        header = Line("Acme | Draft", 0.1, 0.3, 0.04, 0.01, 8, False, number)
        footer = Line(f"Page {number} of 2", 0.4, 0.5, 0.96, 0.01, 8, False, number)
        return [header, *page(*rows, number=number), footer]

    first = framed(1, "1. Dogs ........ 1", ("1. Dogs", 13, True), "Dogs may come on any")
    second = framed(2, "Friday.", ("2. Cats", 13, True), "No cats.")
    assert outline(build(first, second)) == [
        ("1", "Dogs", "Dogs may come on any Friday.", "1-2"),
        ("2", "Cats", "No cats.", "2"),
    ]


def test_a_pdf_without_headings_gets_one_section_per_page():
    document = build(page("dogs may come."), page("cats may not.", number=2))
    assert [(s.heading, s.text) for s in document.sections] == [
        ("Page 1", "dogs may come."),
        ("Page 2", "cats may not."),
    ]


def test_table_cells_stay_in_their_row():
    def cell(text, x, y):
        return Line(text, x, x + 0.1, y, 0.015, 11, False)

    table = [cell("Metro", 0.1, 0.3), cell("₹7,500", 0.5, 0.3)]
    table += [cell("Other", 0.1, 0.33), cell("₹5,000", 0.5, 0.33)]
    assert build(table).sections[0].text == "Metro ₹7,500\n\nOther ₹5,000"


def test_a_bad_or_repeated_added_file_does_not_stop_the_others(tmp_path, documents):
    policies = ROOT / "data" / "policies"
    shutil.copy(policies / "travel-and-expense.md", tmp_path / "a.md")
    (tmp_path / "b.docx").write_text("hello")
    practice = ROOT / "data" / "development" / "policies" / "learning.md"
    shutil.copy(practice, tmp_path / "c.md")
    added, problems = load_added(tmp_path, documents)
    assert [document.metadata.source_path for document in added] == ["c.md"]
    assert "already used by Travel and Expense Policy" in problems[0]
    assert "unsupported file type" in problems[1]
    assert load_added(tmp_path / "missing", documents) == ([], [])


mac_only = pytest.mark.skipif(
    sys.platform != "darwin" or not shutil.which("swiftc"), reason="needs macOS and swiftc"
)


@mac_only
def test_a_real_pdf_with_a_table_and_a_page_break():
    document = load_document(SAMPLES / "health-and-wellness.pdf")
    assert (document.metadata.doc_id, document.metadata.version) == ("HLT-007", "1.2")
    assert [s.number for s in document.sections] == ["1", "2", "3", "4", "5", "6"]
    insurance = document.sections[1]
    assert insurance.pages == "1-2"
    assert "\n\nManager ₹5,00,000 4\n\n" in insurance.text
    assert "can add them within 45 days of joining." in insurance.text


@mac_only
def test_a_real_pdf_without_numbers_keeps_its_rupee_amounts_in_one_sentence():
    document = load_document(SAMPLES / "internships-and-referrals.pdf")
    headings = [s.heading for s in document.sections]
    assert headings == ["Introduction", "Intern pay", "Intern equipment", "Referral bonus"]
    assert "Interns receive a stipend of ₹25,000 per month." in document.sections[1].text
    # These letters touch the edge of the page.
    assert "Managers cannot receive a bonus" in document.sections[3].text


@mac_only
def test_scans_and_other_files_are_refused(tmp_path):
    with pytest.raises(DocumentError, match="probably a scan"):
        load_document(SAMPLES / "scanned-page.pdf")
    (tmp_path / "notes.pdf").write_text("hello")
    with pytest.raises(DocumentError, match="not a PDF"):
        load_document(tmp_path / "notes.pdf")
