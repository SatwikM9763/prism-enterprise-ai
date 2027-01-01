from pathlib import Path

import pytest

from prism.ingestion import chunk_document, load_corpus

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def documents():
    return load_corpus(ROOT / "data" / "policies")


@pytest.fixture(scope="session")
def chunks(documents):
    return [chunk for document in documents for chunk in chunk_document(document)]


@pytest.fixture(scope="session")
def questions_path():
    return ROOT / "data" / "evaluation" / "questions.jsonl"
