"""Get the printed rows out of a receipt, using the text reader built into macOS.

Turning a picture of text into text is called OCR (optical character recognition). The Mac can
already do it, so there is no model to download and the receipt never leaves the computer.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from prism.swift import CannotRead, read_with

__all__ = ["CannotRead", "Piece", "Row", "read_rows", "to_rows"]

SOURCE = Path(__file__).with_name("read_text.swift")


@dataclass(frozen=True, slots=True)
class Piece:
    """Some text and the position of its middle, measured in page widths from the top left."""

    text: str
    x: float
    y: float
    height: float
    second: str | None = None  # A second reading of the same spot, used to check amounts.


@dataclass(frozen=True, slots=True)
class Row:
    """Everything printed on one line, such as an item and its price."""

    text: str
    second: str


def to_rows(pieces: Sequence[Piece]) -> list[Row]:
    """Join pieces at the same height. The name and price of an item are often far apart."""
    groups: list[list[Piece]] = []
    for piece in sorted(pieces, key=lambda p: p.y):
        if groups:
            middle = sum(p.y for p in groups[-1]) / len(groups[-1])
            if piece.y - middle < min(piece.height, groups[-1][0].height) / 2:
                groups[-1].append(piece)
                continue
        groups.append([piece])
    rows = []
    for group in groups:
        group.sort(key=lambda p: p.x)
        rows.append(
            Row(
                " ".join(" ".join(p.text.split()) for p in group),
                " ".join(" ".join((p.second or p.text).split()) for p in group),
            )
        )
    return rows


def read_rows(path: Path) -> list[Row]:
    return [row for page in read_with(SOURCE, path) for row in to_rows([Piece(**p) for p in page])]
