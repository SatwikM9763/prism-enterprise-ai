"""Split documents into chunks along section boundaries.

Policies are written so that one section covers one rule. Keeping sections whole gives
each chunk a single topic and a citation a person can look up. Only a section longer than
`max_words` is split, and then between paragraphs or sentences, never inside a sentence.
"""

import re

from prism.models import Chunk, Document

# all-MiniLM-L6-v2 ignores everything after 256 word pieces. English averages roughly 1.3
# pieces per word, so 150 words leaves room for the title and heading.
DEFAULT_MAX_WORDS = 150

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _split_text(text: str, max_words: int) -> list[str]:
    if len(text.split()) <= max_words:
        return [text]

    pieces: list[tuple[str, str]] = []  # (separator before the piece, piece)
    for paragraph in re.split(r"\n\s*\n", text):
        fits = len(paragraph.split()) <= max_words
        parts = [paragraph] if fits else _SENTENCE_END.split(paragraph)
        pieces += [("\n\n" if i == 0 else " ", part) for i, part in enumerate(parts)]

    chunks: list[str] = []
    for separator, piece in pieces:
        if chunks and len(chunks[-1].split()) + len(piece.split()) <= max_words:
            chunks[-1] += separator + piece
        else:
            chunks.append(piece)
    return chunks


def chunk_document(document: Document, max_words: int = DEFAULT_MAX_WORDS) -> list[Chunk]:
    if max_words < 1:
        raise ValueError("max_words must be at least 1")
    metadata = document.metadata
    return [
        Chunk(
            chunk_id=f"{metadata.doc_id}@{metadata.version}#{section.number or f's{place}'}-{part}",
            text=text,
            section_number=section.number,
            section_heading=section.heading,
            metadata=metadata,
            pages=section.pages,
        )
        for place, section in enumerate(document.sections, start=1)
        for part, text in enumerate(_split_text(section.text, max_words), start=1)
    ]
