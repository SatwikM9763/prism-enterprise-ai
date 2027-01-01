# PRISM

Multimodal enterprise document intelligence and verified RAG.

PRISM answers questions about company policies using only what the policies say. The goal is a system that cites the exact section behind each answer, says so when the documents do not cover a question, and raises a flag when two documents disagree.

**Status: retrieval.** Today PRISM loads policies, extracts metadata, and finds relevant sections by keyword, by meaning, or both. It does not write answers yet.

## Architecture

```mermaid
flowchart TD
    docs["Policies and documents"] --> parse["Parse and validate"]
    parse --> chunk["Chunk and add metadata"]
    chunk --> keyword["Keyword index (BM25)"]
    chunk --> vectors["Vector embeddings (MiniLM)"]
    question["User question or receipt"] --> extract["Extract relevant information"]
    keyword --> hybrid["Hybrid retrieval"]
    vectors --> hybrid
    extract --> hybrid
    hybrid --> rank["Rank supporting evidence"]
    rank --> llm["LLM reasoning"]
    llm --> verified{"Evidence verified?"}
    verified -->|Yes| answer["Cited answer and decision"]
    verified -->|No| review["Escalate for human review"]

    classDef built fill:#1b7f4d,stroke:#0f5132,color:#ffffff
    classDef planned fill:#57606a,stroke:#32383f,color:#ffffff
    class docs,parse,chunk,keyword,vectors,question,hybrid built
    class extract,rank,llm,verified,answer,review planned
```

Green is built and tested. Grey is planned. Questions currently go straight to retrieval. [docs/architecture.md](docs/architecture.md) explains the design and the concepts behind it.

## Quick start

You need Python 3.12. On macOS, `brew install python@3.12` provides it without changing the system Python.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Search the policies:

```bash
prism search "What is the nightly hotel limit in metro cities?"
```

To search by meaning, install the extra packages once (about 1 GB, including PyTorch). The model itself downloads on first use and then works offline:

```bash
pip install -e ".[dev,semantic]"
prism search --method semantic "Can I claim a beer with dinner?"
```

To compare the methods in a browser, see [web/README.md](web/README.md).

Other commands:

| Command | What it does |
|---|---|
| `prism ingest` | Writes every chunk and its metadata to `artifacts/chunks.jsonl` |
| `prism evaluate --method hybrid` | Measures one method (`keyword`, `semantic` or `hybrid`) and writes its file in `reports/` |
| `pytest` | Runs the tests |
| `ruff check .` | Checks code style |

Everything runs locally. There are no API keys or paid services.

## Retrieval results

These figures come from `prism evaluate`, run with each method on the same 40 questions. Every question's result is in [reports/](reports/).

| 24 answerable questions | Keyword (BM25) | Semantic (MiniLM) | Hybrid |
|---|---|---|---|
| Some evidence ranked first | 16 | **22** | 19 |
| Some evidence in the top 3 | 20 | **24** | 21 |
| All evidence in the top 5 | 21 | **23** | **23** |
| Mean reciprocal rank (top 5) | 0.76 | **0.95** | 0.85 |

| 8 conflicting questions | Keyword (BM25) | Semantic (MiniLM) | Hybrid |
|---|---|---|---|
| Both sides in the top 3 | **8** | 7 | **8** |
| Both sides in the top 5 | 8 | 8 | 8 |

What they show:

- **Semantic search is the best single method here.** It ranks the right section first for "beer", "chatbot" and "doctor's note", which keyword search missed because the policies say "alcohol", "AI tool" and "medical certificate".
- **Hybrid did not beat semantic search.** It gives both rankings equal weight, so a wrong keyword ranking pulls the right section down. "Beer" still fails. Its one advantage is a single conflicting question, where semantic search placed the second policy fourth. The hybrid settings were fixed before the first run and were not tuned on these questions.
- **Scores still cannot reveal an unsupported question.** "How many days of paid sick leave do contractors receive?" gets a similarity of 0.75, higher than most answerable questions, although no policy answers it. PRISM needs a separate step that checks the evidence.

Read these numbers with care. The corpus has 47 chunks, one author wrote both the policies and the questions, and one question is worth about 4 percentage points. The results are useful for comparing methods on this dataset, not for predicting performance on real documents.

## Project structure

```text
data/policies/       Six fictional policies
data/evaluation/     40 questions with the expected evidence
docs/                Architecture and design decisions
reports/             Measured results
src/prism/
  models.py          Shared data types
  ingestion/         Loading, metadata validation, chunking
  retrieval/         Retriever contract, BM25, semantic and hybrid retrieval
  evaluation/        Question loading and metrics
  cli.py             The prism command
tests/               Automated tests
web/                 Local page for comparing the search methods
```

## Data

Kaveri Ridge Technologies and its policies are invented for this project. [data/README.md](data/README.md) describes the dataset and lists the contradictions placed in it on purpose.

## Roadmap

1. Add PDF and image input, starting with receipts.
2. Generate cited answers with a local Hugging Face model.
3. Verify each answer against its evidence, and send unsupported or conflicting cases to a person.
