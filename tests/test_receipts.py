import json
import shutil
import sys
from datetime import date
from decimal import Decimal

import pytest
from conftest import ROOT

from prism.evaluation import evaluate_receipts
from prism.receipts import (
    CannotRead,
    NotAReceipt,
    Piece,
    ReceiptReader,
    Row,
    questions_for,
    read_rows,
    to_rows,
)
from prism.receipts.reader import parse_date

SAMPLES = ROOT / "data" / "receipts" / "receipts.jsonl"


class FakeModel:
    name = "fake"

    def __init__(self, **reply):
        self.reply = {
            "is_receipt": True,
            "kind": "meal",
            "shop_line": 1,
            "date_line": 2,
            "total_line": 6,
            "item_lines": [3, 4],
            "extra_lines": [5],
            "alcohol_lines": [4],
        } | reply

    def complete(self, system, prompt, schema):
        self.prompt = prompt
        return self.reply


def rows(*texts):
    return [Row(text, text) for text in texts]


MEAL = rows(
    "Test Cafe", "Date 05/12/2026", "2 x Dosa 240.00", "Cold Beer 300.00", "GST 27.00", "Total 567"
)


def test_words_and_amounts_are_copied_from_the_rows_the_model_names():
    receipt = ReceiptReader(FakeModel()).read(MEAL)
    assert (receipt.shop, receipt.date) == ("Test Cafe", date(2026, 12, 5))
    assert [(i.name, i.amount) for i in receipt.items] == [
        ("Dosa", Decimal("240.00")),
        ("Cold Beer", Decimal("300.00")),
    ]
    assert receipt.total == 567
    assert receipt.adds_up
    assert receipt.currency is None


def test_a_wrong_sum_is_noticed():
    receipt = ReceiptReader(FakeModel()).read([*MEAL[:5], *rows("Total 667")])
    assert not receipt.adds_up
    assert receipt.sum_of_parts == 567


def test_a_rupee_sign_read_as_a_digit_is_corrected():
    photo = [
        *rows("Test Cabs", "21 Nov 2026"),
        Row("Ride 81,742.00", "Ride き1,742,00"),
        Row("Toll 780.00", "Toll ¥80.00"),
        Row("Discount -₴50.00", "Discount -¥50.00"),
        Row("Paid £1,772.00", "Paid き1,772.00"),
    ]
    receipt = ReceiptReader(FakeModel()).read(photo)
    assert (receipt.total, receipt.currency, receipt.adds_up) == (Decimal("1772"), "INR", True)
    assert receipt.extras[0].amount == -50


def test_a_digit_is_kept_unless_the_second_reading_saw_a_currency_sign():
    photo = [*MEAL[:5], Row("Total 567", "Total 67")]
    assert ReceiptReader(FakeModel()).read(photo).total == 567


def test_taxes_and_payments_are_not_items():
    bill = [*MEAL, *rows("Cash 600", "Change 33")]
    receipt = ReceiptReader(FakeModel(item_lines=[3, 4, 5], extra_lines=[6, 7, 8])).read(bill)
    assert [item.name for item in receipt.items] == ["Dosa", "Cold Beer"]
    assert [extra.name for extra in receipt.extras] == ["GST"]
    assert receipt.adds_up


def test_priced_items_and_a_total_outweigh_an_unsure_model():
    assert ReceiptReader(FakeModel(is_receipt=False)).read(MEAL).total == 567


def test_subtotals_units_and_bad_line_numbers_are_left_out():
    receipt_rows = rows(
        "Test Cabs", "1.1.2026", "Distance 31.4 km", "Fare 100", "Sub total 100", "Total 100"
    )
    model = FakeModel(item_lines=[3, 4, 4, 6, 99], extra_lines=[5, -1])
    receipt = ReceiptReader(model).read(receipt_rows)
    assert [item.name for item in receipt.items] == ["Fare"]
    assert receipt.extras == ()


def test_problems_are_explained():
    with pytest.raises(CannotRead, match="no text"):
        ReceiptReader(FakeModel()).read([])
    with pytest.raises(NotAReceipt):
        ReceiptReader(FakeModel()).read(rows("Meeting notes", "Bring a cap"))
    with pytest.raises(NotAReceipt):
        ReceiptReader(FakeModel(is_receipt=False, total_line=0)).read(MEAL)
    with pytest.raises(CannotRead, match="total"):
        ReceiptReader(FakeModel(total_line=0)).read(MEAL)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Date: 05-12-2026 Time: 13:20", date(2026, 12, 5)),
        ("3 December 2026", date(2026, 12, 3)),
        ("Dec 11, 2026", date(2026, 12, 11)),
        ("2026-12-01", date(2026, 12, 1)),
        ("09/12/26", date(2026, 12, 9)),
        ("31/02/2026", None),
        ("Table 6", None),
    ],
)
def test_dates_are_read_day_first(text, expected):
    assert parse_date(text) == expected


def test_a_name_and_price_at_the_same_height_become_one_row():
    pieces = [
        Piece("300.00", 0.8, 0.501, 0.03),
        Piece("Dosa", 0.2, 0.5, 0.03),
        Piece("Tea", 0.2, 0.55, 0.03),
    ]
    assert [row.text for row in to_rows(pieces)] == ["Dosa 300.00", "Tea"]


def test_suggested_questions_fit_the_receipt():
    questions = questions_for(ReceiptReader(FakeModel()).read(MEAL))
    assert "Is alcohol reimbursable?" in questions
    assert questions[-1] == "How many days do I have to submit an expense claim?"


def test_sample_records_match_their_files():
    samples = [json.loads(line) for line in SAMPLES.read_text(encoding="utf-8").splitlines()]
    assert len(samples) == 22
    for sample in samples:
        assert (SAMPLES.parent / sample["file"]).is_file()
        assert any(line[0].startswith("SAMPLE - ") for line in sample["lines"])


def test_scores_count_each_field(tmp_path):
    expected = {
        "shop": "Test Cafe",
        "date": "2026-12-05",
        "total": "567",
        "currency": "INR",  # Not printed, so this one counts as wrong.
        "kind": "meal",
        "items": [["Dosa", "240.00"], ["Cold Beer", "300.00"]],
        "alcohol": ["Cold Beer"],
        "adds_up": True,
    }
    samples = tmp_path / "receipts.jsonl"
    record = {"id": "a", "set": "test", "look": "pdf", "file": "a.pdf", "expected": expected}
    samples.write_text(json.dumps(record))
    report = evaluate_receipts(samples, "test", ReceiptReader(FakeModel()), lambda path: MEAL)
    assert report["fields_correct"]["total"] == 1
    assert report["fields_correct"]["currency"] == 0
    assert report["fully_correct"] == 0


mac_only = pytest.mark.skipif(
    sys.platform != "darwin" or not shutil.which("swiftc"), reason="needs macOS and swiftc"
)


@mac_only
@pytest.mark.parametrize("name", ["practice-dinner.jpg", "practice-hotel.pdf"])
def test_macos_reads_every_printed_row(name):
    samples = map(json.loads, SAMPLES.read_text(encoding="utf-8").splitlines())
    lines = next(s["lines"] for s in samples if s["file"] == name)
    printed = [" ".join(line) for line in lines if line != [""]]
    assert [row.text for row in read_rows(SAMPLES.parent / name)] == printed


@mac_only
def test_a_file_that_is_not_a_picture_is_refused(tmp_path):
    other = tmp_path / "notes.jpg"
    other.write_text("hello")
    with pytest.raises(CannotRead, match="not a photo or PDF"):
        read_rows(other)
