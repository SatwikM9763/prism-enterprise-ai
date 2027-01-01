# PRISM

Multimodal enterprise document intelligence and verified RAG.

PRISM answers questions about company policies using only what the policies say. The goal is a system that cites the exact section behind each answer, says so when the documents do not cover a question, and raises a flag when two documents disagree.

**Status: cited answers and receipt checks.** PRISM finds the relevant policy sections, writes a short answer with a model that runs on your own computer, and shows the sentence behind it. It points out when two policies disagree and says so when it finds no answer. It also reads photos and PDFs of receipts and compares them with the policy limits, such as the nightly hotel limit. It still makes mistakes, which are [measured below](#written-answer-results).

## Architecture

```mermaid
flowchart TD
    docs["Policies and documents"] --> parse["Parse and validate"]
    parse --> chunk["Chunk and add metadata"]
    chunk --> keyword["Keyword index (BM25)"]
    chunk --> vectors["Vector embeddings (MiniLM)"]
    receipt["Receipt photo or PDF"] --> extract["Read text (macOS) and find fields (Qwen3 4B)"]
    extract --> sums["Check that the amounts add up"]
    sums --> limits["Compare with policy limits (code)"]
    parse --> limits
    limits --> findings["Problem, fits, or ask a person"]
    question["User question"]
    keyword --> hybrid["Hybrid retrieval"]
    vectors --> hybrid
    question --> hybrid
    vectors --> read["Read each policy (Qwen3 4B)"]
    read --> compare["Compare rules between policies"]
    compare --> verified{"Evidence verified?"}
    verified -->|Yes| answer["Cited answer or reported conflict"]
    verified -->|No| withheld["Answer withheld"]
    withheld --> review["Escalate for human review"]

    classDef built fill:#1b7f4d,stroke:#0f5132,color:#ffffff
    classDef planned fill:#57606a,stroke:#32383f,color:#ffffff
    class docs,parse,chunk,keyword,vectors,receipt,extract,sums,limits,findings,question,hybrid,read,compare,verified,answer,withheld built
    class review planned
```

Green is built and tested. Grey is planned. Answers use search by meaning. A receipt is compared with the policy limits by plain code, and PRISM also suggests questions to ask about it. [docs/architecture.md](docs/architecture.md) explains the design and the concepts behind it.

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

Read a receipt and check it against the policies (Mac only, and nothing extra to download if you have Apple's command line tools):

```bash
prism receipt data/receipts/practice-dinner.jpg
```

To do the same in a browser, see [web/README.md](web/README.md).

Other commands:

| Command | What it does |
|---|---|
| `prism ingest` | Writes every chunk and its metadata to `artifacts/chunks.jsonl` |
| `prism evaluate --method hybrid` | Measures one method (`keyword`, `semantic`, `hybrid` or `trained`) and writes its file in `reports/` |
| `prism train` | Fine-tunes a copy of MiniLM on the practice questions |
| `prism evaluate-answers` | Writes an answer to all 40 questions and saves them in `reports/answers.json` |
| `prism evaluate-receipts` | Reads the test receipts and saves the scores in `reports/receipts.json` |
| `prism evaluate-checks` | Compares 10 more receipts with the policies and saves the scores in `reports/checks.json` |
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

## Receipt results

These figures come from `prism evaluate-receipts` on 8 made-up test receipts: 5 photos, 2 PDFs and 1 scan. The middle (median) time was 3.3 seconds.

| Detail | Exactly right |
|---|---|
| Shop, date, total, currency, kind of expense, alcohol, whether the amounts add up | 8 of 8 each |
| Every item with its price | 7 of 8 |
| **Every detail right** | **7 of 8** |

The miss left a packing charge out of the items. PRISM also refused both files that were not receipts.

**The first version did much worse.** Its one test run got every detail right on only 1 of 7 receipts, and that run is kept in [reports/receipts-first-run.json](reports/receipts-first-run.json). The biggest problem was the rupee sign: macOS does not know it and read ₹640 as 2640. Those receipts then became practice material for the fixes, and 10 new files were drawn for the second test, which was run once. [docs/architecture.md](docs/architecture.md#receipts) explains the fix.

Read this with care too. The same AI assistant built the reader and drew the receipts, and it had seen the first failures. The photos are computer-made: tilted, shaded and slightly blurred, but not crumpled, faded or handwritten. Real receipts will be harder.

## Policy check results

These figures come from `prism evaluate-checks` on 10 made-up receipts. The expected results were written before the first run. It was run again after Bengaluru and Hyderabad were added to the metro cities, which changed the expected result for one Bengaluru hotel from "a person should check" to "fits". The score was 28 of 30 both times.

| Expected result | Right |
|---|---|
| Problem, such as a hotel over the limit | 5 of 5 |
| Two policies disagree | 1 of 1 |
| A person should check | 5 of 6 |
| Fits the policy | 17 of 18 |
| **All checks** | **28 of 30** |

Both misses are on one hotel bill. PRISM read its total but not its room charge, so it asked for a person to check instead of comparing the amount. No expected problem was missed, and nothing was wrongly called a problem.

The comparison itself is ordinary code, so these results mostly show how well the receipts were read. The same AI assistant wrote the code, the receipts and the expected results, so this is not an independent test. PRISM also does not check every rule. [docs/architecture.md](docs/architecture.md#comparing-a-receipt-with-the-policies) lists what it covers.

## Project structure

```text
data/policies/       Six fictional policies
data/evaluation/     40 questions with the expected evidence
data/development/    Separate practice policies and questions for writing prompts
data/receipts/       Made-up receipts with the right details, and the script that draws them
data/training/       162 practice questions for fine-tuning
docs/                Architecture, design decisions and the fine-tuning experiment
reports/             Measured results
src/prism/
  models.py          Shared data types
  places.py          Which cities are metros, and which places are outside India
  ingestion/         Loading, metadata validation, chunking
  retrieval/         Retriever contract, BM25, semantic and hybrid retrieval
  answering/         Local model, answer writing and evidence checks
  receipts/          Reading receipts and comparing them with policy limits
  evaluation/        Question loading and metrics
  training/          Practice questions and fine-tuning
  cli.py             The prism command
tests/               Automated tests
web/                 Local page for asking questions, reading receipts and comparing searches
```

## Data

Kaveri Ridge Technologies and its policies are invented for this project. [data/README.md](data/README.md) describes the dataset and lists the contradictions placed in it on purpose.

## Roadmap

1. Check the reasoning in an answer, not only its quotes and numbers.
2. Read policies from PDF files.
3. Send unsupported, conflicting and withheld cases to a person.
