# PRISM

Multimodal enterprise document intelligence and verified RAG.

PRISM answers questions about company policies using only what the policies say. The goal is a system that cites the exact section behind each answer, says so when the documents do not cover a question, and raises a flag when two documents disagree.

**Status: retrieval foundation.** Today PRISM loads policies, extracts metadata, and finds relevant sections by keyword. It does not write answers yet.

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
    classDef ready fill:#9a6700,stroke:#6b4700,color:#ffffff
    classDef planned fill:#57606a,stroke:#32383f,color:#ffffff
    class docs,parse,chunk,keyword built
    class vectors ready
    class question,extract,hybrid,rank,llm,verified,answer,review planned
```

Green is built and tested. Amber has its code in place, but the real model has not been run. Grey is planned. [docs/architecture.md](docs/architecture.md) explains the design and the concepts behind it.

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

Other commands:

| Command | What it does |
|---|---|
| `prism ingest` | Writes every chunk and its metadata to `artifacts/chunks.jsonl` |
| `prism evaluate` | Measures retrieval and writes `reports/keyword_baseline.json` |
| `pytest` | Runs the tests |
| `ruff check .` | Checks code style |

Everything runs locally. There are no API keys or paid services.

## Baseline results

These figures come from `prism evaluate` on the 40 questions in this repository. The full output, including every question, is in [reports/keyword_baseline.json](reports/keyword_baseline.json).

| Measure | 24 answerable questions | 8 conflicting questions |
|---|---|---|
| Some evidence ranked first | 16 of 24 | 8 of 8 |
| Some evidence in the top 3 | 20 of 24 | 8 of 8 |
| All evidence in the top 5 | 21 of 24 | 8 of 8 |
| Mean reciprocal rank (top 5) | 0.76 | 1.00 |

What they show:

- **Keyword search misses different wording.** The three questions it failed ask about "beer", a "chatbot" and a "doctor's note". The policies say "alcohol", "AI tool" and "medical certificate". Semantic retrieval should help here.
- **Scores cannot reveal an unsupported question.** "How many days of paid sick leave do contractors receive?" scores 14.8, higher than most answerable questions, although no policy answers it. PRISM needs a separate step that checks the evidence.

Read these numbers with care. The corpus has 47 chunks, one author wrote both the policies and the questions, and the conflicting questions use wording close to the policies. The results are useful for comparing methods on this dataset, not for predicting performance on real documents.

## Project structure

```text
data/policies/       Six fictional policies
data/evaluation/     40 questions with the expected evidence
docs/                Architecture and design decisions
reports/             Measured results
src/prism/
  models.py          Shared data types
  ingestion/         Loading, metadata validation, chunking
  retrieval/         Retriever contract, BM25, semantic retrieval
  evaluation/        Question loading and metrics
  cli.py             The prism command
tests/               Automated tests
```

## Data

Kaveri Ridge Technologies and its policies are invented for this project. [data/README.md](data/README.md) describes the dataset and lists the contradictions placed in it on purpose.

## Roadmap

1. Run MiniLM, compare it with this baseline, and combine the two in hybrid retrieval.
2. Add PDF and image input, starting with receipts.
3. Generate cited answers with a local Hugging Face model.
4. Verify each answer against its evidence, and send unsupported or conflicting cases to a person.
