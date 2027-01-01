"""Measure how many fields of the sample receipts are read exactly right."""

import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from prism.receipts import CannotRead, NotAReceipt, Receipt, ReceiptReader, Row

FIELDS = ("shop", "date", "total", "currency", "kind", "items", "alcohol", "adds_up")


def describe_receipt(receipt: Receipt) -> dict[str, Any]:
    """Use plain text for dates and amounts, so they can be saved and compared."""
    return {
        "shop": receipt.shop,
        "date": receipt.date.isoformat() if receipt.date else None,
        "total": str(receipt.total),
        "currency": receipt.currency,
        "kind": receipt.kind,
        "items": [[item.name, str(item.amount)] for item in receipt.items],
        "alcohol": [item.name for item in receipt.items if item.alcohol],
        "adds_up": receipt.adds_up,
    }


def evaluate_receipts(
    samples_path: Path, group: str, reader: ReceiptReader, read_rows: Callable[[Path], list[Row]]
) -> dict[str, Any]:
    lines = samples_path.read_text(encoding="utf-8").splitlines()
    samples = [sample for sample in map(json.loads, lines) if sample["set"] == group]
    if not samples:
        raise ValueError(f"{samples_path} has no samples in the group {group!r}")
    results = []
    for sample in samples:
        started, found, problem, rejected = time.perf_counter(), None, "", False
        try:
            found = describe_receipt(reader.read(read_rows(samples_path.parent / sample["file"])))
        except CannotRead as error:
            problem, rejected = str(error), isinstance(error, NotAReceipt)
        expected = sample["expected"]
        if expected is None:
            correct = {"rejected": rejected}
        else:
            correct = {field: bool(found) and found[field] == expected[field] for field in FIELDS}
        results.append(
            {
                "id": sample["id"],
                "look": sample["look"],
                "expected": expected,
                "found": found,
                "problem": problem,
                "correct": correct,
                "seconds": round(time.perf_counter() - started, 1),
            }
        )
    receipts = [result for result in results if result["expected"] is not None]
    others = [result for result in results if result["expected"] is None]
    return {
        "group": group,
        "receipts": len(receipts),
        "fields_correct": {f: sum(r["correct"][f] for r in receipts) for f in FIELDS},
        "fully_correct": sum(all(r["correct"].values()) for r in receipts),
        "not_receipts": len(others),
        "not_receipts_rejected": sum(r["correct"]["rejected"] for r in others),
        "median_seconds": statistics.median(r["seconds"] for r in results),
        "results": results,
    }
