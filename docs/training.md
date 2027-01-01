# Fine-tuning the search model

## The plan, written before the 40-question test

- **Practice data.** `data/training/practice.jsonl` has 162 questions about 75 policy sentences. None of those sentences is evidence for an evaluation question, and a test enforces this.
- **Choosing the amount of training.** Only the practice questions decide it, through five-fold cross-validation. Two epochs scored best.
- **Final test.** The trained model runs on the 40 evaluation questions once.
- **Which model PRISM uses.** The trained model becomes the default only if it is at least as good as the original on every retrieval measure in the README tables, and better on at least one. Otherwise the original stays.
