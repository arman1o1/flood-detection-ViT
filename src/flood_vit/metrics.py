"""Offline binary classification metrics computed directly with NumPy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class BinaryMetrics:
    """Structured binary classification evaluation metrics."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    tp: int
    tn: int
    fp: int
    fn: int

    def to_dict(self) -> dict[str, float]:
        """Return Hugging Face Trainer-compatible scalar metric dictionary."""
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


def compute_binary_metrics(predictions: ArrayLike, references: ArrayLike) -> BinaryMetrics:
    """Compute accuracy, precision, recall, F1, and confusion counts locally.

    Accepts either 1D integer class predictions (0/1) or 2D logits/probabilities
    of shape ``(N, C)``, in which case ``argmax(axis=-1)`` is applied.
    """
    preds = np.asarray(predictions)
    refs = np.asarray(references, dtype=np.int64).reshape(-1)

    if preds.size == 0 or refs.size == 0:
        if preds.size == 0 and refs.size == 0:
            raise ValueError("Cannot compute metrics on an empty prediction array.")
        raise ValueError(
            f"Predictions length ({preds.size}) does not match references length ({refs.size})."
        )

    if np.issubdtype(preds.dtype, np.floating) and not np.all(np.isfinite(preds)):
        raise ValueError("Predictions contain non-finite values (NaN or Inf).")

    if preds.ndim == 2:
        if preds.shape[1] < 2:
            raise ValueError(f"Expected at least 2 class scores per row, got shape {preds.shape}.")
        preds = np.argmax(preds, axis=-1)
    elif preds.ndim == 1:
        if np.issubdtype(preds.dtype, np.floating):
            raise ValueError(
                "1D predictions must be integer class labels (0/1), not floating-point scores."
            )
    else:
        raise ValueError(f"Expected 1D labels or 2D logits, got {preds.ndim}D array.")

    preds = preds.astype(np.int64).reshape(-1)

    if preds.shape != refs.shape:
        raise ValueError(
            f"Predictions length ({preds.size}) does not match references length ({refs.size})."
        )

    tp = int(np.sum((preds == 1) & (refs == 1)))
    tn = int(np.sum((preds == 0) & (refs == 0)))
    fp = int(np.sum((preds == 1) & (refs == 0)))
    fn = int(np.sum((preds == 0) & (refs == 1)))

    total = preds.size
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return BinaryMetrics(
        accuracy=float(accuracy),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
    )
