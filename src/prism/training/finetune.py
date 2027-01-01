"""Fine-tune MiniLM so that a question lands closer to the section that answers it.

For every practice question the model scores all policy sections. The loss is low when the right
section scores far above the others, so each step nudges the model in that direction. This is
the usual contrastive loss for search models (InfoNCE, called MultipleNegativesRankingLoss in
Sentence Transformers). The corpus is small enough to compare with every section each time.

The settings below are common defaults, chosen before any result was seen. Only the number of
passes over the data is picked by measurement, on practice questions held out from training.
"""

import copy
import random
from collections.abc import Callable, Sequence
from statistics import mean
from typing import Any

from prism.evaluation import EvaluationQuestion, evaluate
from prism.models import Chunk
from prism.retrieval import DenseRetriever, SentenceTransformerEmbedder
from prism.training.practice import PracticeFact, to_questions

LEARNING_RATE = 2e-5
BATCH_SIZE = 16
SCALE = 20.0
MAX_EPOCHS = 8
FOLDS = 5
SEED = 7


def _score(
    embedder: SentenceTransformerEmbedder,
    questions: Sequence[EvaluationQuestion],
    chunks: Sequence[Chunk],
) -> list[int | None]:
    """Return the rank of the right section for each question, or None if outside the top 5."""
    report = evaluate(questions, DenseRetriever(chunks, embedder), chunks)
    return [row["evidence_ranks"][0] for row in report["questions"]]


def fine_tune(
    embedder: SentenceTransformerEmbedder,
    questions: Sequence[EvaluationQuestion],
    chunks: Sequence[Chunk],
    epochs: int,
    after_epoch: Callable[[int], None] = lambda epoch: None,
) -> None:
    """Train the embedder's model in place."""
    import torch

    targets = [
        next(i for i, chunk in enumerate(chunks) if question.evidence[0].is_in(chunk))
        for question in questions
    ]
    texts = [chunk.search_text for chunk in chunks]
    model = embedder.model
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    torch.manual_seed(SEED)
    shuffle = random.Random(SEED).shuffle
    order = list(range(len(questions)))

    def vectors(batch: list[str]):
        return model(model.preprocess(batch))["sentence_embedding"]

    for epoch in range(1, epochs + 1):
        model.train()
        shuffle(order)
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE]
            scores = vectors([questions[i].question for i in batch]) @ vectors(texts).T
            right = torch.tensor([targets[i] for i in batch])
            loss = torch.nn.functional.cross_entropy(scores * SCALE, right)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        after_epoch(epoch)


def cross_validate(
    embedder: SentenceTransformerEmbedder, facts: Sequence[PracticeFact], chunks: Sequence[Chunk]
) -> list[dict[str, Any]]:
    """Measure every number of epochs on practice questions the model was not trained on.

    The facts are split into five groups. Five times, a fresh copy of the model trains on four
    groups and is scored on the fifth, so every question is scored once without being seen.
    """
    shuffled = list(facts)
    random.Random(SEED).shuffle(shuffled)
    rows: list[dict[str, Any]] = []
    for fold in range(FOLDS):
        held_out = to_questions(shuffled[fold::FOLDS])
        training = to_questions([f for i, f in enumerate(shuffled) if i % FOLDS != fold])
        candidate = copy.deepcopy(embedder)
        history = [_score(candidate, held_out, chunks)]

        def record(epoch: int, model=candidate, scored=held_out, into=history) -> None:
            into.append(_score(model, scored, chunks))

        fine_tune(candidate, training, chunks, MAX_EPOCHS, record)
        rows += [
            {"id": question.id, "question": question.question, "rank_by_epoch": list(ranks)}
            for question, ranks in zip(held_out, zip(*history, strict=True), strict=True)
        ]
        print(f"Practice check {fold + 1} of {FOLDS} done")
    return sorted(rows, key=lambda row: row["id"])


def summarise_folds(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One line for each number of epochs. Epoch 0 is the original model."""
    summary = []
    for epoch in range(len(rows[0]["rank_by_epoch"])):
        ranks = [row["rank_by_epoch"][epoch] for row in rows]
        summary.append(
            {
                "epochs": epoch,
                "questions": len(ranks),
                "first": sum(rank == 1 for rank in ranks),
                "top3": sum(rank is not None and rank <= 3 for rank in ranks),
                "mrr@5": round(mean(1 / rank if rank else 0.0 for rank in ranks), 4),
            }
        )
    return summary
