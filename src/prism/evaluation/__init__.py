"""Measure retrieval quality against questions with known evidence."""

from prism.evaluation.dataset import EvaluationQuestion, Evidence, load_questions
from prism.evaluation.runner import evaluate

__all__ = ["EvaluationQuestion", "Evidence", "evaluate", "load_questions"]
