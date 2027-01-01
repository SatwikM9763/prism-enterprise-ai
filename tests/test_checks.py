import json
from datetime import date
from decimal import Decimal

import pytest

from prism.evaluation import evaluate_checks
from prism.receipts import PolicyChecker, Receipt, ReceiptItem, ReceiptReader, Row, headline
from prism.receipts.checks import _RULES, money

TODAY = date(2027, 1, 1)


@pytest.fixture(scope="module")
def checker(chunks):
    return PolicyChecker(chunks)


def bill(kind, *items, rows=(), extras=(("GST", "100"),), currency="INR", day=TODAY, total=None):
    """Items are (printed row, amount). The total adds up unless another one is given."""
    bought = tuple(
        ReceiptItem(row.split(" x ")[-1], Decimal(amount), "beer" in row.lower(), row)
        for row, amount in items
    )
    changes = tuple(ReceiptItem(name, Decimal(amount), row=name) for name, amount in extras)
    parts = sum((part.amount for part in (*bought, *changes)), Decimal(0))
    total = parts if total is None else Decimal(total)
    return Receipt("Shop", day, total, currency, kind, bought, changes, "", tuple(rows))


def verdicts(checker, receipt):
    return {finding.topic: finding.verdict for finding in checker.check(receipt, TODAY)}


def test_every_rule_is_found_in_the_policies(checker):
    assert set(checker._rules) == set(_RULES)


@pytest.mark.parametrize(
    ("city", "price", "expected"),
    [
        ("Mumbai", "7500", "fits"),
        ("Mumbai", "7501", "problem"),
        ("Jaipur", "5000", "fits"),
        ("Jaipur", "5001", "problem"),
        ("Bangalore", "7500", "fits"),
        ("Bengaluru", "7501", "problem"),
        ("Hyderabad", "7500", "fits"),
        ("Hyderabad", "7501", "problem"),
        ("Pune", "5000", "fits"),
        ("Pune", "7000", "check"),  # The policy does not say if it is a metro city.
        ("Pune", "7501", "problem"),
        ("Somewhere", "7000", "check"),
        ("London", "3000", "check"),  # The Indian limits must never be used here.
        ("Delhi Road, Pune", "6000", "check"),  # Two cities, so PRISM cannot tell.
    ],
)
def test_hotel_limit_depends_on_the_city(checker, city, price, expected):
    receipt = bill("hotel", ("Room, 1 night", price), rows=[city, "Room, 1 night"])
    assert verdicts(checker, receipt)["Hotel limit"] == expected


def test_hotel_abroad_is_sent_to_the_travel_desk(checker):
    receipt = bill("hotel", ("Room, 1 night", "90"), rows=["London"], currency="GBP")
    finding = next(f for f in checker.check(receipt, TODAY) if f.topic == "Hotel limit")
    assert "travel desk" in finding.text
    assert "₹" not in finding.text


@pytest.mark.parametrize(
    ("item", "rows", "expected"),
    [
        ("3 x Room", ["Arrival 10 Dec 2026", "Departure 13 Dec 2026"], "fits"),
        ("Room", ["Check-in 10 Dec 2026", "Check-out 12 Dec 2026"], "problem"),
        ("Room", [], "check"),  # No nights.
        ("Room", ["Stay of 3 nights", "Arrival 1 Dec 2026", "Departure 3 Dec 2026"], "check"),
        ("2 x Room", ["2 rooms", "1 night"], "check"),
        ("Room", ["2 rooms", "1 night"], "check"),
    ],
)
def test_nights_and_rooms_are_never_guessed(checker, item, rows, expected):
    receipt = bill("hotel", (item, "18000"), rows=["Chennai", *rows])
    assert verdicts(checker, receipt)["Hotel limit"] == expected


def test_an_unclear_number_of_rooms_matters_only_if_it_changes_the_result(checker):
    rows = ["Chennai", "3 nights"]  # "2 x Room" for 3 nights is probably two rooms.
    assert (
        verdicts(checker, bill("hotel", ("2 x Room", "27000"), rows=rows))["Hotel limit"] == "check"
    )
    assert (
        verdicts(checker, bill("hotel", ("2 x Room", "18000"), rows=rows))["Hotel limit"] == "fits"
    )


def test_a_hotel_price_that_may_include_tax_or_a_discount_is_not_called_a_problem(checker):
    room, rows = ("Room, 1 night", "8000"), ["Chennai", "1 night"]
    assert verdicts(checker, bill("hotel", room, rows=rows, extras=()))["Hotel limit"] == "check"
    extras = (("GST", "100"), ("Discount", "-900"))
    assert (
        verdicts(checker, bill("hotel", room, rows=rows, extras=extras))["Hotel limit"] == "check"
    )


def test_other_things_on_a_hotel_bill_are_named_as_not_checked(checker):
    receipt = bill("hotel", ("Room", "3000"), ("Room service", "400"), rows=["Chennai", "1 night"])
    finding = next(f for f in checker.check(receipt, TODAY) if f.topic == "Items")
    assert "Room service (₹400)" in finding.text


@pytest.mark.parametrize(
    ("food", "beer", "expected"),
    [("1400", "900", "fits"), ("1450", "900", "check"), ("1501", "900", "problem")],
)
def test_alcohol_is_taken_out_before_checking_the_meal(checker, food, beer, expected):
    found = verdicts(checker, bill("meal", ("Food", food), ("Beer", beer)))
    assert (found["Alcohol"], found["Meal allowance"]) == ("problem", expected)


@pytest.mark.parametrize(
    ("currency", "rows", "price", "expected"),
    [
        ("USD", ["Seattle"], "50", "fits"),
        ("USD", ["Seattle"], "61", "problem"),
        ("USD", ["Mumbai"], "20", "check"),
        ("EUR", ["Paris"], "20", "check"),
        (None, ["Chennai"], "300", "fits"),
        (None, ["Delhi Darbar, Dubai"], "300", "check"),
        (None, [], "300", "check"),
    ],
)
def test_meal_allowance_needs_a_known_currency_and_country(
    checker, currency, rows, price, expected
):
    receipt = bill("meal", ("Food", price), rows=rows, currency=currency, extras=())
    assert verdicts(checker, receipt)["Meal allowance"] == expected


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 12, 17), "fits"),  # 15 days
        (date(2026, 12, 16), "conflict"),
        (date(2026, 12, 2), "conflict"),  # 30 days
        (date(2026, 12, 1), "problem"),
        (date(2027, 1, 2), "check"),  # Not yet happened, so probably misread.
        (None, "check"),
    ],
)
def test_the_two_claim_deadlines(checker, day, expected):
    receipt = bill("meal", ("Food", "300"), day=day)
    finding = next(f for f in checker.check(receipt, TODAY) if f.topic == "Claim deadline")
    assert finding.verdict == expected
    assert {c.chunk.metadata.doc_id for c in finding.citations} == {"TRV-001", "PRC-005"}


def test_amounts_that_do_not_add_up_are_not_compared(checker):
    found = verdicts(checker, bill("meal", ("Food", "300"), total="9000"))
    assert found["Amounts"] == "check"
    assert "Meal allowance" not in found


def test_missing_items_need_an_itemised_receipt(checker):
    empty = bill("meal", extras=(), total="800")
    assert verdicts(checker, empty)["Itemised receipt"] == "conflict"
    assert verdicts(checker, bill("meal", extras=(), total="1200"))["Itemised receipt"] == "check"
    assert "Itemised receipt" not in verdicts(checker, bill("meal", extras=(), total="500"))


@pytest.mark.parametrize(
    ("price", "who"),
    [
        ("24900", "reporting manager"),
        ("24901", "department head"),
        ("99901", "three written quotes"),
        ("499901", "Chief Financial Officer"),
    ],
)
def test_purchases_name_who_must_approve(checker, price, who):
    receipt = bill("other", ("Chairs", price))
    finding = next(f for f in checker.check(receipt, TODAY) if f.topic == "Approval")
    assert who in finding.text
    assert verdicts(checker, receipt)["Items"] == "check"


@pytest.mark.parametrize(
    ("item", "rows", "expected"),
    [
        ("Ride fare", ["To Railway Station"], "no money limit for taxis"),
        ("Petrol 20 L", [], "₹12 per kilometre"),
        ("Base fare", ["Train 09999"], "travel desk"),
        ("Base fare", ["Coach 7"], "could not tell"),
        ("Parking fine", [], "Fines are never paid back"),
    ],
)
def test_each_kind_of_travel_has_its_own_rule(checker, item, rows, expected):
    findings = checker.check(bill("transport", (item, "300"), rows=rows), TODAY)
    assert expected in next(f for f in findings if f.topic == "Travel").text


def test_a_large_claim_also_needs_the_department_head(checker):
    receipt = bill("hotel", ("Room, 10 nights", "50000"), rows=["Chennai", "10 nights"])
    assert verdicts(checker, receipt)["Approval"] == "check"


def test_limits_come_from_the_policy_text(chunks):
    from dataclasses import replace

    raised = [replace(chunk, text=chunk.text.replace("₹7,500", "₹9,000")) for chunk in chunks]
    receipt = bill("hotel", ("Room", "8500"), rows=["Mumbai", "1 night"])
    assert verdicts(PolicyChecker(chunks), receipt)["Hotel limit"] == "problem"
    assert verdicts(PolicyChecker(raised), receipt)["Hotel limit"] == "fits"


def test_a_rule_that_is_gone_is_reported_and_not_guessed(chunks):
    without = [chunk for chunk in chunks if chunk.section_heading != "Hotels"]
    receipt = bill("hotel", ("Room", "900"), rows=["Mumbai", "1 night"])
    findings = PolicyChecker(without).check(receipt, TODAY)
    assert "could not find this rule" in next(f for f in findings if f.topic == "Hotel limit").text


def test_serious_findings_come_first_and_set_the_headline(checker):
    findings = checker.check(bill("meal", ("Food", "300"), ("Beer", "200")), TODAY)
    assert findings[0].topic == "Alcohol"
    assert headline(findings) == "1 problem found"


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        ("999", "₹999"),
        ("1234.5", "₹1,234.50"),
        ("125000", "₹1,25,000"),
        ("12345678", "₹1,23,45,678"),
    ],
)
def test_rupees_are_written_the_indian_way(amount, expected):
    assert money(Decimal(amount)) == expected


def test_check_scores_count_right_wrong_and_unexpected_verdicts(tmp_path, checker):
    class FakeModel:
        name = "fake"

        def complete(self, system, prompt, schema):
            lines = {"shop_line": 1, "date_line": 2, "total_line": 4, "item_lines": [3]}
            return {"is_receipt": True, "kind": "meal"} | lines

    sample = {
        "id": "a",
        "set": "policy-test",
        "file": "a.pdf",
        "look": "pdf",
        "checked_on": "2027-01-01",
        "expected": dict.fromkeys(
            ("shop", "date", "total", "currency", "kind", "items", "alcohol", "adds_up")
        ),
        "verdicts": {"Meal allowance": "fits", "Claim deadline": "problem"},
    }
    path = tmp_path / "receipts.jsonl"
    path.write_text(json.dumps(sample))
    texts = ("Cafe", "30 Dec 2026", "Dosa Rs. 700.00", "Total Rs. 700.00")
    rows = [Row(text, text) for text in texts]
    report = evaluate_checks(
        path, "policy-test", ReceiptReader(FakeModel()), lambda file: rows, checker
    )
    assert (report["checks"], report["checks_correct"]) == (2, 1)
    assert report["results"][0]["unexpected"] == {"Itemised receipt": "fits"}
    assert report["receipts_all_correct"] == 0
