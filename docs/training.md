# Fine-tuning the search model

## The plan, written before the 40-question test

- **Practice data.** `data/training/practice.jsonl` has 162 questions about 75 policy sentences. None of those sentences is evidence for an evaluation question, and a test enforces this.
- **Choosing the amount of training.** Only the practice questions decide it, through five-fold cross-validation. Two epochs scored best.
- **Final test.** The trained model runs on the 40 evaluation questions once.
- **Which model PRISM uses.** The trained model becomes the default only if it is at least as good as the original on every retrieval measure in the [retrieval tables](results.md#retrieval-results), and better on at least one. Otherwise the original stays.

## What happened

On the 162 practice questions, each scored by a model that had not seen its policy sentence:

| Practice questions | Original MiniLM | After 2 epochs |
|---|---|---|
| Right section first | 116 | **123** |
| Right section in the top 3 | 142 | **146** |
| Mean reciprocal rank (top 5) | 0.79 | **0.83** |

16 questions moved into first place and 9 dropped out of it. Two epochs was also picked because it scored best here, so the gain is probably a little smaller than it looks. More training erased it: from four epochs on, the scores were about the same as the original.

On the 40 evaluation questions, run once:

| Evaluation questions | Original MiniLM | Trained MiniLM |
|---|---|---|
| Answerable: some evidence ranked first (of 24) | **22** | 20 |
| Answerable: some evidence in the top 3 (of 24) | **24** | 23 |
| Answerable: all evidence in the top 5 (of 24) | 23 | 23 |
| Answerable: mean reciprocal rank (top 5) | **0.95** | 0.90 |
| Conflicting: both sides in the top 3 (of 8) | 7 | **8** |
| Conflicting: both sides in the top 5 (of 8) | 8 | 8 |

**Decision: PRISM keeps the original model**, following the rule above. The trained model is worse on three measures and better on one.

- Q12 (critical security updates) and Q19 (vacation days) fell from first place to second.
- Q23 (payment card data) fell from third to fifth.
- Q25 (receipt threshold) improved: its second policy rose from fourth to second.

## Why it may not have helped

These are likely reasons, not proven ones.

- The original already ranked 22 of 24 first, so there was little to gain and more to lose.
- 162 questions is a small training set, and an AI assistant wrote all of them, so they share one style.
- To keep the test fair, the practice questions avoid the exact rules the test asks about. Training pulled each section towards its other rules. The annual leave section, for example, was practised only with questions about how early to ask for a long break.

One question is worth about 4 percentage points, so a change of two questions is weak evidence either way. Trying other settings until these 40 questions improve would make the score meaningless. A better next attempt needs more practice questions, ideally written by other people, and a new test set.

## Run it yourself

```bash
prism train                        # about 5 minutes on a MacBook Air M4, up to 3.7 GB of memory
prism evaluate --method trained
prism search --method trained "How long is maternity leave?"
```

`prism train` saves its model in `models/prism-minilm` (87 MB, not stored in Git). The original is never changed. Every practice result is in [reports/training.json](../reports/training.json), and every evaluation result is in [reports/trained.json](../reports/trained.json).
