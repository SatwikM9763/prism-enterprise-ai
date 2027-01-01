import hashlib
from datetime import date

import pytest

from prism.ingestion import DocumentError, chunk_document, load_corpus, load_document

VALID = """---
doc_id: TST-001
title: Test Policy
version: "1.10"
effective_date: 2026-01-01
owner: Test Team
department: Testing
classification: Internal
---

# Test Policy

## 1. First rule

The first rule.

## 2. Second rule

The second rule.
"""


def write(folder, content, name="policy.md"):
    path = folder / name
    path.write_text(content, encoding="utf-8")
    return path


def test_metadata_and_sections_are_extracted(tmp_path):
    path = write(tmp_path, VALID)
    document = load_document(path)

    assert document.metadata.doc_id == "TST-001"
    assert document.metadata.version == "1.10"
    assert document.metadata.effective_date == date(2026, 1, 1)
    assert document.metadata.content_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert [(s.number, s.heading, s.text) for s in document.sections] == [
        ("1", "First rule", "The first rule."),
        ("2", "Second rule", "The second rule."),
    ]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("owner: Test Team\n", "", "missing metadata: owner"),
        ('"1.10"', "1.10", "version must be quoted"),
        ("2026-01-01", "January", "effective_date"),
        ("Internal", "Secret", "unknown classification"),
        ("---\ndoc_id", "doc_id", "missing front matter"),
        ("title: Test Policy", "title: [", "not valid YAML"),
        ("## 2. Second rule", "## Second rule", "needs a section number"),
        ("## 2. Second", "## 1. Second", "must be unique"),
        ("The second rule.", "", "section 2 is empty"),
    ],
)
def test_bad_documents_are_rejected_with_a_reason(tmp_path, old, new, message):
    assert old in VALID
    with pytest.raises(DocumentError, match=message):
        load_document(write(tmp_path, VALID.replace(old, new, 1)))


def test_unsupported_files_and_duplicate_ids_are_rejected(tmp_path):
    with pytest.raises(DocumentError, match="unsupported file type"):
        load_document(write(tmp_path, VALID, "policy.docx"))
    (tmp_path / "policy.docx").unlink()

    write(tmp_path, VALID, "a.md")
    write(tmp_path, VALID, "b.md")
    with pytest.raises(DocumentError, match="already used by a.md"):
        load_corpus(tmp_path)


def test_empty_or_missing_folder_is_rejected(tmp_path):
    with pytest.raises(DocumentError, match="no documents"):
        load_corpus(tmp_path)
    with pytest.raises(DocumentError, match="not a folder"):
        load_corpus(tmp_path / "missing")


def test_short_sections_stay_whole(tmp_path):
    chunks = chunk_document(load_document(write(tmp_path, VALID)))
    assert [chunk.chunk_id for chunk in chunks] == ["TST-001@1.10#1-1", "TST-001@1.10#2-1"]
    assert chunks[0].citation == "TST-001 v1.10, section 1 (First rule)"


def test_long_sections_split_between_sentences_without_losing_text(tmp_path):
    sentences = [f"Rule number {i} has exactly seven words." for i in range(10)]
    long_text = " ".join(sentences[:6]) + "\n\n" + " ".join(sentences[6:])
    path = write(tmp_path, VALID.replace("The first rule.", long_text))
    parts = [
        c for c in chunk_document(load_document(path), max_words=20) if c.section_number == "1"
    ]

    assert len(parts) > 1
    assert all(len(part.text.split()) <= 20 for part in parts)
    assert all(part.text.endswith(".") for part in parts)
    assert " ".join(part.text for part in parts).split() == long_text.split()


def test_policy_corpus_loads(documents, chunks):
    assert len(documents) == 6
    assert len(chunks) == sum(len(document.sections) for document in documents)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
