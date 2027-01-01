"""Data types shared by every stage of the pipeline."""

from dataclasses import asdict, dataclass
from datetime import date
from typing import Any


@dataclass(frozen=True, slots=True)
class DocumentMetadata:
    """Who owns a document, which version it is, and where it came from."""

    doc_id: str
    title: str
    version: str
    effective_date: date
    owner: str
    department: str
    classification: str
    source_path: str
    content_sha256: str


@dataclass(frozen=True, slots=True)
class Section:
    number: str
    heading: str
    text: str


@dataclass(frozen=True, slots=True)
class Document:
    metadata: DocumentMetadata
    sections: tuple[Section, ...]


@dataclass(frozen=True, slots=True)
class Chunk:
    """The unit that is indexed, retrieved and cited."""

    chunk_id: str
    text: str
    section_number: str
    section_heading: str
    metadata: DocumentMetadata

    @property
    def search_text(self) -> str:
        """Body text plus the title and heading, which often hold the key terms."""
        return f"{self.metadata.title}\n{self.section_heading}\n{self.text}"

    @property
    def citation(self) -> str:
        return (
            f"{self.metadata.doc_id} v{self.metadata.version}, "
            f"section {self.section_number} ({self.section_heading})"
        )

    def to_dict(self) -> dict[str, Any]:
        record = asdict(self)
        record["metadata"]["effective_date"] = self.metadata.effective_date.isoformat()
        return record


@dataclass(frozen=True, slots=True)
class SearchResult:
    """A retrieved chunk. Scores are comparable only within one retriever."""

    chunk: Chunk
    score: float
    rank: int
