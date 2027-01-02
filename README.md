# PRISM

**Ask a question about company policies and get a short answer with the exact sentence behind it.** PRISM also checks receipts against the policy limits. It runs completely on one laptop, with no API keys and no paid services.

![PRISM's first page, with a question box and four example questions](docs/images/ask.png)

## Why I built it

I wanted to work on a cool AI project related to my field. Company policies are a good test for AI, because a wrong answer can cost money or break a rule.

It is also a current need:

- **Companies are using AI more widely.** 44% of people surveyed say AI is scaling across their company, up from 38% a year before ([McKinsey, August 2026](https://www.mckinsey.com/capabilities/quantumblack/our-insights/the-state-of-ai)).
- **They worry about wrong answers.** 74% call inaccuracy a highly relevant risk ([McKinsey, March 2026](https://www.mckinsey.com/capabilities/tech-and-ai/our-insights/tech-forward/state-of-ai-trust-in-2026-shifting-to-the-agentic-era)).
- **They hire for this skill.** US job adverts for AI work that ask for RAG, the method used here, grew from 2,885 in 2024 to 12,609 in 2025 ([Stanford AI Index 2026, figure 4.4.5](https://hai.stanford.edu/assets/files/ai_index_report_2026_chapter_4_economy.pdf)).

## What it does

- **Answers with proof.** Every answer shows the policy sentence it came from. Code copies the sentence, so the AI model cannot invent it.
- **Says "the policies don't answer this"** instead of guessing.
- **Notices when two policies disagree** and shows both rules side by side.
- **Reads receipts** from a photo or PDF, adds up the amounts, and compares them with the policy limits.
- **Accepts your own policy** as a PDF.

It still makes mistakes, and they are [measured below](#results). Always read the quoted sentence.

### Two policies disagree

![A question about an 800 rupee taxi, where the travel policy asks for a receipt and the procurement policy does not](docs/images/two-policies-disagree.png)

### A receipt with a problem

![A dinner receipt with a beer, which PRISM says to leave out because alcohol is not paid back](docs/images/receipt-check.png)

## How it works

This is retrieval-augmented generation (RAG): first find the right passages, then let a language model answer from those passages only.

```mermaid
flowchart TD
    docs["Policies (Markdown or PDF)"] --> chunk["Split into sections"]
    chunk --> vectors["Turn each section into numbers that hold its meaning (MiniLM)"]
    question["Your question"] --> search["Find the 5 closest sections"]
    vectors --> search
    search --> read["Read each policy and pick the sentences (Qwen3 4B)"]
    read --> check["Is the rule really about this question? Write the answer (Qwen3 4B)"]
    check --> numbers["Check the numbers (code)"]
    numbers --> compare["Compare rules if two policies answer (Qwen3 4B)"]
    compare --> answer["Answer with its policy sentence"]
    compare --> conflict["Both rules, side by side"]
    check --> none["The policies don't answer this"]
```

```mermaid
flowchart TD
    receipt["Receipt photo or PDF"] --> text["Read the text (macOS)"]
    text --> fields["Point to the shop, date, items and total (Qwen3 4B)"]
    fields --> sums["Check that the amounts add up (code)"]
    sums --> limits["Compare with the policy limits (code)"]
    limits --> findings["Problem, policies disagree, please check, or fits"]
```

The model does the reading. Plain code does what a small model is bad at: copying quotes, comparing amounts and adding up. [docs/architecture.md](docs/architecture.md) explains each step and why it was chosen.

| Part | Tool |
|---|---|
| Language | Python 3.12, with small Swift programs for the Mac's own file readers |
| Written answers | Qwen3 4B, running in Ollama |
| Search by meaning | all-MiniLM-L6-v2, through Sentence Transformers |
| Search by words | BM25, written in this project |
| Receipt and PDF text | Apple Vision and PDFKit |
| Web page | One HTML file and Python's built-in web server |
| Tests and code style | pytest and Ruff |

## Results

All policies, receipts and questions are made up. The same AI assistant wrote them and the code, so **these are small tests, not an independent check**. [docs/results.md](docs/results.md) has every result and the known mistakes.

**Written answers.** Doing the right thing (answering, reporting a disagreement, or saying there is no answer) is easier than getting every detail right, so both are shown. Each set of questions was saved before the change it tested. Two small fixes came after these tests, for copied instructions and for a cut "Wi-Fi", and the scores were not run again.

| Current version | 44 questions, Day 7 | 44 newer questions, Day 8 |
|---|---|---|
| Did the right thing | 41 of 44 | 43 of 44 |
| Said so when no policy has the answer | 16 of 16 | 12 of 12 |
| Reported both rules when policies disagree | 7 of 8 | 8 of 8 |
| Gave an answer when a policy covers the question | 18 of 20 | 23 of 24 |
| **That answer was fully right, when read by the AI assistant** | **14 of 20** | **22 of 24** |

**Search**, on 24 questions that the policies answer:

| | Same words (BM25) | Meaning (MiniLM) | Both together |
|---|---|---|---|
| Right section came first | 16 | **22** | 19 |
| Right section in the top 3 | 20 | **24** | 21 |

**Receipts.** Every detail was right on 7 of 8 test receipts, and 28 of 30 policy checks on 10 other receipts gave the expected result. The pictures are computer-made, so real receipts will be harder.

### Tried and not kept

| Experiment | Result | Decision |
|---|---|---|
| Fine-tuning MiniLM on 162 practice questions (Day 4) | Right section first on 20 of 24 test questions, down from 22 | Keep the original model |
| Redesigned answering steps (Day 8) | Did the right thing on 39 of 44 questions, against 43 | Keep the existing steps |

Both looked better on the questions used to build them, and worse on the test. That is why the test questions were saved first.

## Try it

You need Python 3.12. On a Mac, `brew install python@3.12` adds it without changing the system Python.

```bash
git clone https://github.com/SatwikM9763/prism-enterprise-ai.git
cd prism-enterprise-ai
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,semantic]"
```

This downloads about 1 GB, including PyTorch. MiniLM downloads on first use and then works offline. For written answers and receipts, install [Ollama](https://ollama.com) and download the model once (2.5 GB):

```bash
ollama pull qwen3:4b
```

Then open the web page:

```bash
python web/app.py
```

On a Mac you can also double-click `web/open-prism.command`. [docs/demo.md](docs/demo.md) is a three-minute tour of the page.

**What runs where:** questions and search were built and tested on a 16 GB MacBook Air M4. Receipts and policy PDFs work only on a Mac with Apple's command line tools.

### From the command line

```bash
prism search --method semantic "Can I claim a beer with dinner?"
prism ask "Can I use public Wi-Fi if the VPN is on?"
prism receipt --on 2026-11-16 data/receipts/practice-dinner.jpg
prism ask --added data/policy-pdfs "How much can I claim for my gym each month?"
```

`--on` checks the claim deadline as if it were that day, because the sample receipts have fixed dates. Leave it out for your own receipts. Keyword search alone needs only `pip install -e .`

Policies you add on the web page, or put in a folder named `added-policies`, stay on your computer. Git ignores that folder.

| Command | What it does |
|---|---|
| `prism ingest` | Writes every chunk and its metadata to `artifacts/chunks.jsonl` |
| `prism evaluate --method hybrid` | Measures one way of searching (`keyword`, `semantic`, `hybrid` or `trained`) |
| `prism train` | Fine-tunes a copy of MiniLM on the practice questions |
| `prism evaluate-answers` | Measures written answers |
| `prism evaluate-receipts` | Measures receipt reading |
| `prism evaluate-checks` | Measures the policy checks of receipts |
| `pytest tests web` | Runs the automated tests |
| `ruff check .` | Checks the code style |

The `evaluate` commands replace the saved files in [reports/](reports/).

## Limits

- Answers can be wrong even with a real quote. For example, in the Day 7 test PRISM said that two days of illness need a medical certificate, but the policy asks for one only after 3 days.
- It has been tested only on six made-up policies, two sample PDFs and made-up receipts.
- Everyone can search every policy. Real use would need sign-in and access control.
- Scanned policy PDFs are refused, because a misread limit would be shown as a quote.
- Receipts are checked one at a time, and only against [some of the rules](docs/architecture.md#comparing-a-receipt-with-the-policies).

Next, I would like a person to review the cases PRISM cannot answer, and answers to covered questions to be more reliable. That may need a larger model.

## Project structure

```text
data/policies/       Six made-up policies, with eight deliberate disagreements
data/evaluation/     40 questions, and two newer sets of 44 for written answers
data/development/    Separate practice policies and questions for writing prompts
data/policy-pdfs/    Sample policy PDFs and 8 questions about them
data/receipts/       Made-up receipts with the right details, and the script that draws them
data/training/       162 practice questions for fine-tuning
docs/                Design, results, the fine-tuning experiment and the demo script
reports/             Saved test results
src/prism/
  ingestion/         Loading Markdown and PDF policies, and splitting them into chunks
  retrieval/         Keyword, semantic and hybrid search
  answering/         The local model, answer writing and evidence checks
  receipts/          Reading receipts and comparing them with policy limits
  evaluation/        Loading questions and scoring
  training/          Practice questions and fine-tuning
  cli.py             The prism command
tests/               Automated tests
web/                 The web page and its tests
```

[data/README.md](data/README.md) describes the made-up company, Kaveri Ridge Technologies, and lists the disagreements.

## How this was built

I led this project from the idea to the finished demo, and directed an AI coding assistant to build it in stages.

- **Direction.** I set the vision, the brief and the rules: run locally within 16 GB of memory, no paid services, and no invented scores.
- **Technical choices.** I kept one local model, the Qwen3 4B I already had, instead of downloading a second one.
- **Training.** I asked for a model to be trained and approved the plan. It scored lower on the test, so PRISM keeps the original.
- **Monitoring.** I watched memory and heat on my Mac during the long runs, and the later runs were kept lighter.
- **Review.** I looked at the results of each stage before approving the next, and asked for fewer wrong answers when I saw them.
- **Business rules.** I decided which cities count as metros for the hotel limit.

The code was written and the tests were run by the assistant, Claude, under my direction. The Git history shows every stage, including what was tried and dropped.

## Copyright

© 2027 Satwik M. All rights reserved. You're welcome to read this project; please ask before reusing it.

The AI models and software libraries that PRISM uses belong to their own authors and keep their own licenses.
