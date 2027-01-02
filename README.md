# PRISM

Multimodal enterprise document intelligence and verified RAG.

PRISM answers questions about company policies using only what the policies say. The goal is a system that cites the exact section behind each answer, says so when the documents do not cover a question, and raises a flag when two documents disagree.

**Status: cited answers and receipt checks.** PRISM finds the relevant policy sections, writes a short answer with a model that runs on your own computer, and shows the sentence behind it. It points out when two policies disagree and says so when it finds no answer. You can add your own policy as a PDF. PRISM also reads photos and PDFs of receipts and compares them with the policy limits, such as the nightly hotel limit. It still makes mistakes, which are [measured below](#written-answer-results).

## Architecture

```mermaid
flowchart TD
    docs["Policies (Markdown or PDF)"] --> parse["Parse and validate"]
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

Add your own policy (Mac only). Put the PDF in a folder named `added-policies` inside the project, then search or ask as usual. Git ignores that folder, so your files are not uploaded to GitHub. To try it with the sample PDFs:

```bash
prism ask --added data/policy-pdfs "How much can I claim for my gym each month?"
```

To do the same in a browser, see [web/README.md](web/README.md).

Other commands:

| Command | What it does |
|---|---|
| `prism ingest` | Writes every chunk and its metadata to `artifacts/chunks.jsonl` |
| `prism evaluate --method hybrid` | Measures one method (`keyword`, `semantic`, `hybrid` or `trained`) and writes its file in `reports/` |
| `prism train` | Fine-tunes a copy of MiniLM on the practice questions |
| `prism evaluate-answers` | Writes an answer to the 44 newer test questions and saves them in `reports/answers-fresh.json` |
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

The first test, on the 40 questions, showed a few kinds of mistakes, such as saying "no" when the policies never mention a subject. PRISM now checks that a rule is really about the question before it answers. To test that fairly, 44 new questions were written and saved before the change. The old and new versions each answered them once, with Qwen3 4B on a 16 GB MacBook Air M4.

| 44 new questions | Before | After |
|---|---|---|
| 16 unsupported: said no answer was found | 8 | **16** |
| 8 conflicting: reported both rules | 6 | **7** |
| 20 answerable: gave an answer | 15 | **18** |
| **Right behaviour in total** | **29** | **41** |
| 20 answerable: also stated every key fact | **14** | 13 |
| Middle (median) time per question | **16.4 s** | 22.1 s |

The Mac slept on and off during this run, so the times are only a rough guide. On the practice questions the middle time went from 8.9 to 11.1 seconds.

**The improvement is in not making things up.** The old version told people there was no life insurance or gym membership benefit, when the policies never mention them. The new one says it found no answer, all 16 times.

**Answers to questions the policies do cover did not get better.** "Right behaviour" is checked by code and does not judge the wording. The AI assistant that built this also read every answer beside its reference, and found 14 of 20 fully right in both versions. (Code counts 13 for the new one because it did not recognise "12-month" as "12 months".) The new version fixed some questions and broke others:

- **F10 is wrong, and was right before.** It says two days of illness need a medical certificate. It used a flight rule that mentions "medical need".
- **F15 is wrong.** It gives 90 days to answer a deletion request instead of 30, from the wrong rule.
- **F18 found no answer** about business class, which the old version answered.
- **F01 showed the model's own instructions as the answer.** A check added after this test now shows the policy sentence instead. The scores above are from before that check.
- **F08** reported a disagreement that is not there, **F22** missed a real one, and **F13** leaves out encryption in both versions.
- A few right answers have garbled words, such as "airport Wi as long as".

Always read the policy sentence shown under an answer. The same AI assistant wrote the policies, the questions and the code, and the 8 conflict questions reuse the contradictions in the first 40, so this is not an independent test. Both sets of 44 questions have now been seen, so the next change needs new ones.

### Day 8: a redesign that did not do better

The next round tried to make covered questions more reliable. The answering steps were redesigned using the older questions, and 44 new ones were saved before any change. Each version then answered the new ones once.

| 44 newer questions | Kept version | Redesign |
|---|---|---|
| 24 answerable: gave an answer | **23** | 21 |
| 8 conflicting: reported both rules | **8** | 7 |
| 12 unsupported: said no answer was found | **12** | 11 |
| **Right behaviour in total** | **43** | 39 |
| 24 answerable: fully right when read by the AI assistant | **22** | 20 |
| Middle (median) time per question | 10.6 s | **8.1 s** |

**The redesign was worse, so PRISM does not use it.** It fixed most of the older mistakes but made new ones. That means the known mistakes above, such as the medical certificate one, are still there.

The kept version got two covered questions wrong here. It found no answer about browser extensions (G15), and mixed up office days with leave days (G09). Its score is higher than on Day 7 although it did not change, so these questions were probably easier. The true quality is likely somewhere between the two results. Both sets of answers are in [reports/answers-day8-kept.json](reports/answers-day8-kept.json) and [reports/answers-day8-tried.json](reports/answers-day8-tried.json), and [docs/architecture.md](docs/architecture.md#a-redesign-that-was-tried-on-day-8-and-not-kept) explains what was tried.

### How the questions were used

The Day 7 changes were developed on 34 practice questions about five other made-up policies, in [data/development/](data/development/). Right answers there, with their evidence and key facts, went from 24 to 31. The first 40-question test gave the right behaviour on 36 of 40 and is kept in [reports/answers.json](reports/answers.json). It was not run again, because those questions inspired the changes. [docs/architecture.md](docs/architecture.md#how-the-day-3-mistakes-were-reduced) explains each change.

## Policy PDF results

PRISM finds the title, version, date, sections and page numbers in a PDF, and then treats it like any other policy. Two made-up PDFs were tested with 8 questions, written before the one test run. The results are in [reports/answers-pdf.json](reports/answers-pdf.json).

| 8 questions, with the two PDFs added | Right behaviour |
|---|---|
| 5 about the PDFs | 5 of 5 |
| 1 about an existing policy | 1 of 1 |
| 1 where a PDF and an existing policy disagree | 1 of 1 |
| 1 that no policy answers | 1 of 1 |

Two answers were not perfect. The one about the referral bonus gave the right amount but left out that it is paid after 90 days. In the one about the disagreement, both rules were right but one was worded badly: "After 3 days of sick: you need a medical certificate".

**This is a small test.** The same AI assistant made the PDFs, the questions and the code, and real PDFs have more varied layouts. Scans are refused, and text in columns can end up in the wrong order. Look at the list of sections PRISM shows after you add a file.

Added files are kept apart from the six main policies, so the scores in the other sections still mean the same thing. All three search methods were measured again after this change and gave identical results.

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
data/evaluation/     40 questions, and two newer sets of 44 for written answers
data/development/    Separate practice policies and questions for writing prompts
data/policy-pdfs/    Sample policy PDFs and 8 questions about them
data/receipts/       Made-up receipts with the right details, and the script that draws them
data/training/       162 practice questions for fine-tuning
docs/                Architecture, design decisions and the fine-tuning experiment
reports/             Measured results
src/prism/
  models.py          Shared data types
  dates.py           Reading dates as written in India
  swift.py           Running the small programs that use the Mac's file readers
  places.py          Which cities are metros, and which places are outside India
  ingestion/         Loading Markdown and PDF policies, metadata validation, chunking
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

1. Send unsupported, conflicting and withheld cases to a person.
2. Make answers to covered questions more reliable. Two rounds of changes did not improve this, so it may need a larger model.
