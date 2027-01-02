"""Load policy files and validate their metadata.

Markdown policies are written for PRISM, so loading them is strict: one with no version or
effective date is rejected. A PDF comes from somewhere else. If it does not print those details,
PRISM still reads it and says "not stated" next to every answer from it.

Policies that a person adds live in their own folder. The main folder is what the evaluation
questions were written for, so its contents must not change when somebody adds a file.
"""

import hashlib
import re
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from prism.ingestion.pdf import load_pdf
from prism.models import Document, DocumentMetadata, Section

REQUIRED_FIELDS = (
    "doc_id",
    "title",
    "version",
    "effective_date",
    "owner",
    "department",
    "classification",
)
CLASSIFICATIONS = frozenset({"Public", "Internal", "Confidential", "Restricted"})

_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.DOTALL)
_SECTION_HEADING = re.compile(r"^## +(\d+(?:\.\d+)*)\.? +(.+?) *$", re.MULTILINE)


class DocumentError(ValueError):
    """A source file is missing something PRISM needs."""


def _parse_metadata(raw: str, path: Path, sha256: str) -> DocumentMetadata:
    try:
        fields: Any = yaml.safe_load(raw)
    except yaml.YAMLError as error:
        raise DocumentError(f"{path.name}: front matter is not valid YAML") from error
    if not isinstance(fields, dict):
        raise DocumentError(f"{path.name}: front matter must be a set of fields")

    missing = [name for name in REQUIRED_FIELDS if fields.get(name) in (None, "")]
    if missing:
        raise DocumentError(f"{path.name}: missing metadata: {', '.join(missing)}")
    # YAML reads an unquoted 1.10 as the number 1.1, which would corrupt the version.
    if not isinstance(fields["version"], str):
        raise DocumentError(f"{path.name}: version must be quoted")
    if type(fields["effective_date"]) is not date:
        raise DocumentError(f"{path.name}: effective_date must be written as YYYY-MM-DD")
    if fields["classification"] not in CLASSIFICATIONS:
        raise DocumentError(f"{path.name}: unknown classification {fields['classification']!r}")

    return DocumentMetadata(
        doc_id=str(fields["doc_id"]),
        title=str(fields["title"]),
        version=fields["version"],
        effective_date=fields["effective_date"],
        owner=str(fields["owner"]),
        department=str(fields["department"]),
        classification=fields["classification"],
        source_path=path.name,
        content_sha256=sha256,
    )


def _parse_sections(body: str, path: Path) -> tuple[Section, ...]:
    headings = list(_SECTION_HEADING.finditer(body))
    if not headings:
        raise DocumentError(f"{path.name}: no numbered sections such as '## 1. Purpose'")
    # Anything the heading pattern misses would silently merge into the section above it.
    if len(headings) != len(re.findall(r"^## ", body, re.MULTILINE)):
        raise DocumentError(f"{path.name}: every '## ' heading needs a section number")

    sections = []
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(body)
        text = body[heading.end() : end].strip()
        if not text:
            raise DocumentError(f"{path.name}: section {heading[1]} is empty")
        sections.append(Section(number=heading[1], heading=heading[2], text=text))

    numbers = [section.number for section in sections]
    if len(set(numbers)) != len(numbers):
        raise DocumentError(f"{path.name}: section numbers must be unique")
    return tuple(sections)


def _load_markdown(path: Path) -> Document:
    data = path.read_bytes()
    try:
        content = data.decode("utf-8").replace("\r\n", "\n")
    except UnicodeDecodeError as error:
        raise DocumentError(f"{path.name}: file is not UTF-8 text") from error
    match = _FRONT_MATTER.match(content)
    if match is None:
        raise DocumentError(f"{path.name}: missing front matter")
    metadata = _parse_metadata(match[1], path, hashlib.sha256(data).hexdigest())
    return Document(metadata=metadata, sections=_parse_sections(match[2], path))


def _load_pdf(path: Path) -> Document:
    try:
        return load_pdf(path)
    except ValueError as error:
        raise DocumentError(f"{path.name}: {error}") from error


# Each parser returns the same Document type, so nothing after ingestion needs to know which
# file format the text came from.
_PARSERS: dict[str, Callable[[Path], Document]] = {".md": _load_markdown, ".pdf": _load_pdf}


def load_document(path: Path) -> Document:
    parser = _PARSERS.get(path.suffix.lower())
    if parser is None:
        raise DocumentError(f"{path.name}: unsupported file type {path.suffix!r}")
    return parser(path)


def load_corpus(directory: Path) -> list[Document]:
    """Load every visible file in a folder, in name order so results are repeatable."""
    if not directory.is_dir():
        raise DocumentError(f"{directory} is not a folder")
    paths = sorted(p for p in directory.iterdir() if p.is_file() and not p.name.startswith("."))
    if not paths:
        raise DocumentError(f"{directory} contains no documents")

    documents = [load_document(path) for path in paths]
    seen: dict[str, str] = {}
    for document in documents:
        doc_id, source = document.metadata.doc_id, document.metadata.source_path
        if doc_id in seen:
            raise DocumentError(f"{source}: doc_id {doc_id} is already used by {seen[doc_id]}")
        seen[doc_id] = source
    return documents


def load_added(directory: Path, existing: Sequence[Document]) -> tuple[list[Document], list[str]]:
    """Load the policies a person added, and explain any that cannot be used.

    One bad file does not stop the others, because nobody has checked these files before.
    """
    documents: list[Document] = []
    problems: list[str] = []
    if not directory.is_dir():
        return documents, problems
    used = {d.metadata.doc_id: d.metadata.title for d in existing}
    for path in sorted(p for p in directory.iterdir() if p.is_file() and p.name[0] != "."):
        try:
            document = load_document(path)
            doc_id = document.metadata.doc_id
            if doc_id in used:
                raise DocumentError(
                    f"{path.name}: its ID {doc_id} is already used by {used[doc_id]}"
                )
        except DocumentError as error:
            problems.append(str(error))
        else:
            used[doc_id] = document.metadata.title
            documents.append(document)
    return documents, problems
