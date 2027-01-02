"""Turn a policy PDF into the same Document that a Markdown policy gives.

A PDF holds letters and their positions, and does not say which line is a heading. PRISM works
that out from the numbering, the size and the bold type. The words themselves are never changed,
apart from "Rs. 500" and "INR 500", which become "₹500" like in the other policies. Otherwise the
dot in "Rs." would look like the end of a sentence, and a quote would stop in front of the amount.

A scanned PDF is a picture, and it is refused. The Mac's text reader can take the rupee sign for a
digit, and a wrong limit that looks like a real quote is worse than no answer.
"""

import hashlib
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from prism.dates import parse_date
from prism.models import Document, DocumentMetadata, Section
from prism.swift import read_with

SOURCE = Path(__file__).with_name("read_pdf.swift")
NOT_STATED = "Not stated"
MAX_HEADING_WORDS = 12
MAX_DETAIL_LINES = 20  # How far down to look for the version, date and owner.
MARGIN = 0.1  # Headers and footers sit in the top or bottom tenth of a page.


@dataclass(frozen=True, slots=True)
class Line:
    """One printed line. Places and height are shares of the page, and size is in points."""

    text: str
    x: float
    end: float  # Where the line stops on the right.
    y: float
    height: float
    size: float
    bold: bool
    page: int = 1
    is_row: bool = False  # True for a table row, which was printed in separate pieces.


_NUMBERED = re.compile(
    r"(?:(?:section|article|clause)\s+)?(\d{1,2}(?:\.\d{1,2}){0,3})[.):]?\s+(.+)", re.I
)
_BULLET = re.compile(r"(?:[•●○◦▪■‣–*-]|\(?(?:\d{1,2}|[a-z]|[ivx]{1,4})[.)])\s", re.IGNORECASE)
_CONTENTS_LINE = re.compile(r"(?:\.\s?){4,}|…\s*\d*$")
_PAGE_NUMBER = re.compile(r"(?:page\s*)?\d{1,3}(?:\s*(?:of|/)\s*\d{1,3})?", re.IGNORECASE)
_RUPEES = re.compile(r"\b(?:Rs\b\.?|INR\b)\s*(?=\d)", re.IGNORECASE)
_LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "\u00ad": ""})

# How policies usually print their details. Only lines above the first section are searched.
_END = r"(?=\s*(?:[|;]|$))"
_VERSION = re.compile(
    r"\b(?:version|revision)(?:\s+(?:no\.?|number))?\s*[:-]?\s*v?(\d+(?:\.\d+)*)\b", re.I
)
_EFFECTIVE = re.compile(r"\beffective(?:\s+(?:date|from|on))*\s*[:-]?\s*(.+)", re.IGNORECASE)
_ID = re.compile(
    r"\b(?:policy|document|doc)\s+(?:id|no\.?|number|code)\s*[:-]?\s*([A-Z0-9][\w./-]*\w)", re.I
)
_NAMED = {
    "owner": re.compile(rf"\b(?:policy |document )?owner\s*[:-]?\s*(.+?){_END}", re.IGNORECASE),
    "department": re.compile(rf"\bdepartment\s*[:-]\s*(.+?){_END}", re.IGNORECASE),
    "classification": re.compile(
        r"\bclassification\s*[:-]?\s*(public|internal|confidential|restricted)\b", re.IGNORECASE
    ),
}


def _clean(text: str) -> str:
    return _RUPEES.sub("₹", " ".join(text.translate(_LIGATURES).split()))


def join_rows(page: Sequence[Line]) -> list[Line]:
    """Join pieces that follow each other at the same height, such as the cells of a table row."""
    lines: list[Line] = []
    for piece in page:
        last = lines[-1] if lines else None
        if last and piece.x > last.x and abs(piece.y - last.y) < min(piece.height, last.height) / 2:
            lines[-1] = replace(
                last,
                text=f"{last.text} {piece.text}",
                end=piece.end,
                height=max(last.height, piece.height),
                bold=last.bold and piece.bold,
                is_row=True,
            )
        else:
            lines.append(piece)
    return lines


def drop_margins(pages: Sequence[Sequence[Line]]) -> list[Line]:
    """Remove page numbers, and headers and footers that come back on another page."""

    def in_margin(line: Line) -> bool:
        return not MARGIN < line.y < 1 - MARGIN

    # The size is part of it, so a title is kept when a smaller header repeats its words.
    def key(line: Line) -> tuple[str, float]:
        return re.sub(r"\d+", "#", line.text.lower()), line.size

    repeats = Counter(k for page in pages for k in {key(line) for line in page if in_margin(line)})
    return [
        line
        for page in pages
        for line in page
        if not in_margin(line) or (repeats[key(line)] < 2 and not _PAGE_NUMBER.fullmatch(line.text))
    ]


def _body_size(lines: Sequence[Line]) -> float:
    letters: Counter[float] = Counter()
    for line in lines:
        letters[line.size] += len(line.text)
    return letters.most_common(1)[0][0]


def _heading_shape(text: str) -> bool:
    starts_well = text[:1].isupper() or not text[:1].isascii()
    return starts_well and len(text.split()) <= MAX_HEADING_WORDS and text[-1] not in ".;,"


def find_headings(lines: Sequence[Line]) -> dict[int, tuple[str, str]]:
    """Say which lines are headings, as {position: (number, words)}. The number may be empty."""
    body = _body_size(lines)

    def stands_out(line: Line) -> bool:
        return line.bold or line.size > body * 1.08

    numbered: dict[int, tuple[str, str]] = {}
    for position, line in enumerate(lines):
        match = _NUMBERED.fullmatch(line.text)
        if match and not line.is_row and _heading_shape(match[2]):
            numbered[position] = (match[1], match[2].rstrip(":"))
    # If some numbered lines stand out, the others are steps in a list.
    if any(stands_out(lines[position]) for position in numbered):
        numbered = {p: found for p, found in numbered.items() if stands_out(lines[p])}
    # The same number twice: the first is in a table of contents.
    last_place = {number: position for position, (number, _) in numbered.items()}
    numbered = {p: found for p, found in numbered.items() if last_place[found[0]] == p}

    # Without numbers, go by looks alone. With them, a line such as "Annexure A" must look like
    # the numbered headings.
    sizes = [lines[position].size for position in numbered if stands_out(lines[position])]
    headings = dict(numbered) if len(numbered) > 1 else {}
    smallest = min(sizes, default=0) if headings else 0
    if not headings or sizes:
        for position, line in enumerate(lines):
            if (
                position not in headings
                and stands_out(line)
                and line.size >= smallest
                and not line.is_row
                and _heading_shape(line.text)
                and not _BULLET.match(line.text)
            ):
                headings[position] = ("", line.text.rstrip(":"))
    return dict(sorted(headings.items()))


def _stopped_early(line: Line, following: Line, edge: float) -> bool:
    """True if the next word would have fitted on the line, so the writer started a new one."""
    letter = (line.end - line.x) / len(line.text)
    return line.end + letter * (len(following.text.split()[0]) + 3) < edge


def _join(lines: Sequence[Line]) -> str:
    """Put printed lines back into paragraphs. List items and table rows stay on their own."""
    text = ""
    edge = max((line.end for line in lines), default=1)
    for position, line in enumerate(lines):
        if not text:
            text = line.text
            continue
        last = lines[position - 1]
        if line.page != last.page:
            new_paragraph = text[-1] in ".!?:"
        else:
            gap = line.y - last.y > 2.2 * line.height
            new_paragraph = gap or _stopped_early(last, line, edge)
        if new_paragraph or line.is_row or last.is_row or _BULLET.match(line.text):
            text += "\n\n" + line.text
        else:
            text += ("" if text.endswith("-") else " ") + line.text
    return text


def _pages(lines: Sequence[Line]) -> str:
    first, last = lines[0].page, lines[-1].page
    return str(first) if first == last else f"{first}-{last}"


def _find_title(lines: Sequence[Line]) -> list[int]:
    """The largest lines on the first page, if they are larger than the normal text."""
    first_page = [p for p, line in enumerate(lines) if line.page == lines[0].page]
    largest = max(lines[p].size for p in first_page)
    if largest <= _body_size(lines) * 1.08:
        return []
    start = next(p for p in first_page if lines[p].size == largest)
    title = [start]
    while title[-1] + 1 in first_page and lines[title[-1] + 1].size == largest:
        title.append(title[-1] + 1)
    # More than three lines of that size are text, and a numbered line is the first section.
    is_title = len(title) <= 3 and not _NUMBERED.fullmatch(lines[start].text)
    return title if is_title else []


def _find_details(lines: Sequence[Line]) -> tuple[dict[str, str], set[int]]:
    """Find the version, date and owner. Also return the positions of the lines that held them."""
    details: dict[str, str] = {}
    used: set[int] = set()
    for position, line in enumerate(lines):
        found = {}
        if match := _VERSION.search(line.text):
            found["version"] = match[1]
        if (match := _EFFECTIVE.search(line.text)) and (day := parse_date(match[1])):
            found["effective_date"] = day.isoformat()
        if match := _ID.search(line.text):
            found["doc_id"] = match[1]
        for name, pattern in _NAMED.items():
            if match := pattern.search(line.text):
                found[name] = match[1].strip()
        # A full sentence, such as "This version 2 replaces ...", stays in the text as well.
        if found and not line.text.endswith("."):
            used.add(position)
        details = found | details
    return details, used


def build_document(pages: Sequence[Sequence[Line]], name: str, sha256: str) -> Document:
    """Find the title, details and sections in the printed lines of a PDF."""
    lines = [
        line for line in drop_margins([join_rows(page) for page in pages])
        if not _CONTENTS_LINE.search(line.text)
    ]  # fmt: skip
    if not any(character.isalnum() for line in lines for character in line.text):
        raise ValueError(
            "this PDF has no text that can be copied, so it is probably a scan. "
            "Use the original PDF, or save one from Word or Google Docs"
        )
    title = _find_title(lines)
    words = " ".join(lines[position].text for position in title)
    rest = [line for position, line in enumerate(lines) if position not in title]
    headings = find_headings(rest) if rest else {}

    starts = [*headings, len(rest)]
    details, used = _find_details(rest[: min(starts[0], MAX_DETAIL_LINES)])
    opening = [line for position, line in enumerate(rest[: starts[0]]) if position not in used]
    sections = []
    if headings:
        if opening:
            sections.append(Section("", "Introduction", _join(opening), _pages(opening)))
        for start, end in zip(starts, starts[1:], strict=False):
            number, heading = headings[start]
            # A heading with nothing under it holds only smaller headings, so it is left out.
            if text := rest[start + 1 : end]:
                sections.append(Section(number, heading, _join(text), _pages(rest[start:end])))
    else:  # No headings at all: one section for each page, so that there is still a source.
        for page in dict.fromkeys(line.page for line in opening):
            text = [line for line in opening if line.page == page]
            sections.append(Section("", f"Page {page}", _join(text), str(page)))
    if not sections:
        raise ValueError("no policy text was found under the headings")

    effective = details.get("effective_date")
    metadata = DocumentMetadata(
        doc_id=details.get("doc_id", Path(name).stem),
        title=words or Path(name).stem.replace("-", " ").replace("_", " "),
        version=details.get("version", ""),
        effective_date=parse_date(effective) if effective else None,
        owner=details.get("owner", NOT_STATED),
        department=details.get("department", NOT_STATED),
        classification=details.get("classification", NOT_STATED).capitalize(),
        source_path=name,
        content_sha256=sha256,
    )
    return Document(metadata=metadata, sections=tuple(sections))


def _has_columns(page: Sequence[Line]) -> bool:
    """True if several lines start in the right half, beside lines that stop in the left half."""
    right = sum(line.x > 0.45 for line in page)
    left = sum(line.end < 0.55 for line in page)
    return min(right, left) >= 4


def _name_pages(numbers: Sequence[int]) -> str:
    return f"page{'s' if len(numbers) > 1 else ''} {', '.join(map(str, numbers))}"


def load_pdf(path: Path) -> Document:
    pages = [
        [Line(**(piece | {"text": _clean(piece["text"])}), page=number) for piece in page]
        for number, page in enumerate(read_with(SOURCE, path), start=1)
    ]
    document = build_document(pages, path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    notes = []
    if empty := [number for number, page in enumerate(pages, start=1) if not page]:
        notes.append(
            f"No text was found on {_name_pages(empty)}. Anything scanned there is missing."
        )
    if mixed := [number for number, page in enumerate(pages, start=1) if _has_columns(page)]:
        notes.append(f"Text in columns on {_name_pages(mixed)} may be in the wrong order.")
    return replace(document, notes=tuple(notes))
