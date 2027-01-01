# PRISM

Multimodal enterprise document intelligence and verified RAG.

PRISM answers questions about company policies using only what the policies say. The goal is a system that cites the exact section behind each answer, says so when the documents do not cover a question, and raises a flag when two documents disagree.

**Status: cited answers.** PRISM finds the relevant policy sections, writes a short answer with a model that runs on your own computer, and shows the sentence behind it. It points out when two policies disagree and says so when it finds no answer. It still makes mistakes, which are [measured below](#written-answer-results).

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
    vectors --> read["Read each policy (Qwen3 4B)"]
    read --> compare["Compare rules between policies"]
    compare --> verified{"Evidence verified?"}
    verified -->|Yes| answer["Cited answer or reported conflict"]
    verified -->|No| withheld["Answer withheld"]
    withheld --> review["Escalate for human review"]

    classDef built fill:#1b7f4d,stroke:#0f5132,color:#ffffff
    classDef planned fill:#57606a,stroke:#32383f,color:#ffffff
    class docs,parse,chunk,keyword,vectors,question,hybrid,read,compare,verified,answer,withheld built
    class extract,review planned
```

Green is built and tested. Grey is planned. Questions currently go straight to retrieval, and answers use search by meaning. [docs/architecture.md](docs/architecture.md) explains the design and the concepts behind it.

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

To get written answers, install [Ollama](https://ollama.com), then download the model once (2.5 GB):

```bash
ollama pull qwen3:4b
prism ask "Can I use public Wi-Fi if the VPN is on?"
```

To do the same in a browser, see [web/README.md](web/README.md).

Other commands:

| Command | What it does |
|---|---|
| `prism ingest` | Writes every chunk and its metadata to `artifacts/chunks.jsonl` |
| `prism evaluate --method hybrid` | Measures one method (`keyword`, `semantic`, `hybrid` or `trained`) and writes its file in `reports/` |
| `prism train` | Fine-tunes a copy of MiniLM on the practice questions |
| `prism evaluate-answers` | Writes an answer to all 40 questions and saves them in `reports/answers.json` |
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
- **Scores still cannot reveal an unsupported question.** "How many days of paid sick leave do contractors receive?" gets a similarity of 0.75, higher than most answerable questions, although no policy answers it. This is why the answering step reads the evidence instead of trusting the score.

Read these numbers with care. The corpus has 47 chunks, one author wrote both the policies and the questions, and one question is worth about 4 percentage points. The results are useful for comparing methods on this dataset, not for predicting performance on real documents.

## Fine-tuning result

MiniLM was fine-tuned on 162 new practice questions about rules the 40 evaluation questions do not ask about. It improved on held-out practice questions but not on the evaluation set, so **PRISM keeps the original model**.

| Right section ranked first | Original | Trained |
|---|---|---|
| 162 practice questions, held out from training | 116 | **123** |
| 24 answerable evaluation questions | **22** | 20 |

The trained model did find both sides of all 8 conflicts in the top 3, against 7 for the original. The rule for choosing was written down before the test. [docs/training.md](docs/training.md) has the method, the full results and the likely reasons.

## Written answer results

These figures come from one run of `prism evaluate-answers` on the 40 questions, with Qwen3 4B on a 16 GB MacBook Air M4. The middle (median) time was 9.8 seconds per question.

| Questions | Right behaviour | What went wrong |
|---|---|---|
| 24 answerable | 23 answered | Q24 was withheld, because the draft contained a number its sources did not |
| 8 conflicting | 7 reported both rules | Q25 was withheld, because the model garbled ₹500 |
| 8 unsupported | 6 said no answer was found | Q33 and Q37 were answered wrongly |

"Right behaviour" is checked by code. It does not judge the wording, so the AI assistant that built this step also read each answer beside its reference answer. No independent person has reviewed them. That reading found:

- **Two wrong answers were shown with sources.** Q33 says the company does not offer pet insurance, when the policies never mention it. Q37 gives London the limit for "other Indian cities". The checks confirm that a quote and its numbers are real, but not that the reasoning is right.
- **One answer is incomplete.** Q23 mentions the signed agreement but leaves out encryption.
- Some answers leave out a condition, such as the purchase order number in Q18.

The prompts were written using 14 separate practice questions about three other made-up policies, in [data/development/](data/development/), and were not changed after the 40-question run. The choice to answer from search by meaning did come from the retrieval results above, on the same 40 questions. On the practice set PRISM chose the right behaviour 14 out of 14 times, but one of those answers was wrong: it told someone who passed their test last year that they could take a pool car.

## Project structure

```text
data/policies/       Six fictional policies
data/evaluation/     40 questions with the expected evidence
data/development/    Separate practice policies and questions for writing prompts
data/training/       162 practice questions for fine-tuning
docs/                Architecture, design decisions and the fine-tuning experiment
reports/             Measured results
src/prism/
  models.py          Shared data types
  ingestion/         Loading, metadata validation, chunking
  retrieval/         Retriever contract, BM25, semantic and hybrid retrieval
  answering/         Local model, answer writing and evidence checks
  evaluation/        Question loading and metrics
  training/          Practice questions and fine-tuning
  cli.py             The prism command
tests/               Automated tests
web/                 Local page for asking questions and comparing search methods
```

## Data

Kaveri Ridge Technologies and its policies are invented for this project. [data/README.md](data/README.md) describes the dataset and lists the contradictions placed in it on purpose.

## Roadmap

1. Add PDF and image input, starting with receipts.
2. Check the reasoning in an answer, not only its quotes and numbers.
3. Send unsupported, conflicting and withheld cases to a person.
