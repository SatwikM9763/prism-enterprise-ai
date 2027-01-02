"""Data types shared by every stage of the pipeline."""

from dataclasses import asdict, dataclass
from datetime import date
from typing import Any


@dataclass(frozen=True, slots=True)
class DocumentMetadata:
    """Who owns a document, which version it is, and where it came from.

    PRISM's own policies always have every field. A PDF from somewhere else may not print them
    all. Then the version is empty and the date is None, and PRISM says so instead of guessing.
    """

    doc_id: str
    title: str
    version: str
    effective_date: date | None
    owner: str
    department: str
    classification: str
    source_path: str
    content_sha256: str


@dataclass(frozen=True, slots=True)
class Section:
    number: str  # Empty if the document does not number its sections.
    heading: str
    text: str
    pages: str = ""  # Such as "2" or "2-3". Only files with pages have this.


@dataclass(frozen=True, slots=True)
class Document:
    metadata: DocumentMetadata
    sections: tuple[Section, ...]
    notes: tuple[str, ...] = ()  # Anything a person should know about how the file was read.


@dataclass(frozen=True, slots=True)
class Chunk:
    """The unit that is indexed, retrieved and cited."""

    chunk_id: str
    text: str
    section_number: str
    section_heading: str
    metadata: DocumentMetadata
    pages: str = ""

    @property
    def search_text(self) -> str:
        """Body text plus the title and heading, which often hold the key terms."""
        return f"{self.metadata.title}\n{self.section_heading}\n{self.text}"

    @property
    def citation(self) -> str:
        version = f"v{self.metadata.version}" if self.metadata.version else "(version not stated)"
        number = f"section {self.section_number}" if self.section_number else "section"
        pages = f", page {self.pages}" if self.pages else ""
        return f"{self.metadata.doc_id} {version}, {number} ({self.section_heading}){pages}"

    def to_dict(self) -> dict[str, Any]:
        record = asdict(self)
        effective = self.metadata.effective_date
        record["metadata"]["effective_date"] = effective.isoformat() if effective else None
        return record


@dataclass(frozen=True, slots=True)
class SearchResult:
    """A retrieved chunk. Scores are comparable only within one retriever."""

    chunk: Chunk
    score: float
    rank: int
