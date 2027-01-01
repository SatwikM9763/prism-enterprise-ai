"""Get the printed rows out of a receipt, using the text reader built into macOS.

Turning a picture of text into text is called OCR (optical character recognition). The Mac can
already do it, so there is no model to download and the receipt never leaves the computer.
"""

import hashlib
import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

SOURCE = Path(__file__).with_name("read_text.swift")
BUILD_DIRECTORY = Path(__file__).resolve().parents[3] / "artifacts"


class CannotRead(ValueError):
    """The file cannot be read. The message is written for the person who chose it."""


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


def _build() -> Path:
    """Compile the small Swift program once. A new version of it gets a new name."""
    version = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]
    program = BUILD_DIRECTORY / f"read_text-{version}"
    if program.is_file():
        return program
    BUILD_DIRECTORY.mkdir(exist_ok=True)
    unfinished = program.with_suffix(".part")
    try:
        subprocess.run(
            ["swiftc", "-O", str(SOURCE), "-o", str(unfinished)], check=True, capture_output=True
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            "Reading receipts needs a Mac with Apple's command line tools. "
            "To install them, run: xcode-select --install"
        ) from error
    return unfinished.replace(program)


def read_rows(path: Path) -> list[Row]:
    if not path.is_file():
        raise CannotRead(f"There is no file at {path}.")
    try:
        result = subprocess.run(
            [str(_build()), str(path)], capture_output=True, text=True, timeout=60
        )
    except subprocess.TimeoutExpired as error:
        raise CannotRead("Reading this file took too long. Try a smaller one.") from error
    if result.returncode != 0:
        lines = result.stderr.strip().splitlines()
        raise CannotRead(lines[-1] if lines else "macOS could not read this file.")
    return [
        row for page in json.loads(result.stdout) for row in to_rows([Piece(**p) for p in page])
    ]
