"""Measure how well the sample receipts are read and compared with the policies."""

import json
import statistics
import time
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from prism.receipts import (
    CannotRead,
    Finding,
    NotAReceipt,
    PolicyChecker,
    Receipt,
    ReceiptReader,
    Row,
    headline,
)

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


def describe_findings(findings: Sequence[Finding]) -> dict[str, Any]:
    return {
        "headline": headline(findings),
        "findings": [
            {
                "topic": finding.topic,
                "verdict": finding.verdict,
                "text": finding.text,
                "sources": [
                    {
                        "policy": c.chunk.metadata.title,
                        "section": c.chunk.section_number,
                        "heading": c.chunk.section_heading,
                        "quote": c.quote,
                    }
                    for c in finding.citations
                ],
            }
            for finding in findings
        ],
    }


def _load_samples(path: Path, group: str) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    samples = [sample for sample in map(json.loads, lines) if sample["set"] == group]
    if not samples:
        raise ValueError(f"{path} has no samples in the group {group!r}")
    return samples


def evaluate_checks(
    samples_path: Path,
    group: str,
    reader: ReceiptReader,
    read_rows: Callable[[Path], list[Row]],
    checker: PolicyChecker,
) -> dict[str, Any]:
    """Read each receipt and compare its policy verdicts with the expected ones.

    Each sample holds the date of its check. Otherwise a claim that is in time today would be
    late next month, and the score would change on its own.
    """
    results = []
    for sample in _load_samples(samples_path, group):
        found, described, problem = {}, None, ""
        try:
            receipt = reader.read(read_rows(samples_path.parent / sample["file"]))
            findings = checker.check(receipt, date.fromisoformat(sample["checked_on"]))
            found = {finding.topic: finding.verdict for finding in findings}
            described = describe_receipt(receipt) | describe_findings(findings)
        except CannotRead as error:
            problem = str(error)
        expected = sample["verdicts"]
        results.append(
            {
                "id": sample["id"],
                "look": sample["look"],
                "expected": expected,
                "correct": {topic: found.get(topic) == v for topic, v in expected.items()},
                "unexpected": {t: v for t, v in found.items() if t not in expected},
                "read_correctly": bool(described)
                and all(described[field] == sample["expected"][field] for field in FIELDS),
                "found": described,
                "problem": problem,
            }
        )
    asked = Counter(v for r in results for v in r["expected"].values())
    right = Counter(r["expected"][t] for r in results for t, ok in r["correct"].items() if ok)
    return {
        "group": group,
        "receipts": len(results),
        "checks": asked.total(),
        "checks_correct": right.total(),
        "by_verdict": {v: {"expected": asked[v], "correct": right[v]} for v in asked},
        "unexpected_findings": sum(len(r["unexpected"]) for r in results),
        "receipts_all_correct": sum(
            all(r["correct"].values()) and not r["unexpected"] for r in results
        ),
        "results": results,
    }


def evaluate_receipts(
    samples_path: Path, group: str, reader: ReceiptReader, read_rows: Callable[[Path], list[Row]]
) -> dict[str, Any]:
    results = []
    for sample in _load_samples(samples_path, group):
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
