"""Unit tests for offline NumPy binary classification metrics."""

from __future__ import annotations

import numpy as np
import pytest

from flood_vit.metrics import compute_binary_metrics


def test_compute_binary_metrics_from_1d_predictions() -> None:
    # TP=2, TN=1, FP=1, FN=1 -> acc=0.6, prec=2/3, rec=2/3, f1=2/3
    preds = [1, 1, 0, 1, 0]
    refs = [1, 1, 0, 0, 1]
    result = compute_binary_metrics(preds, refs)

    assert (result.tp, result.tn, result.fp, result.fn) == (2, 1, 1, 1)
    assert result.accuracy == pytest.approx(0.6)
    assert result.precision == pytest.approx(2 / 3)
    assert result.recall == pytest.approx(2 / 3)
    assert result.f1 == pytest.approx(2 / 3)
    assert set(result.to_dict()) == {"accuracy", "precision", "recall", "f1"}


def test_compute_binary_metrics_from_2d_logits() -> None:
    logits = np.array([[2.0, -1.0], [-0.5, 3.0], [-1.0, 0.5]])
    refs = np.array([0, 1, 1])
    result = compute_binary_metrics(logits, refs)

    assert result.accuracy == pytest.approx(1.0)
    assert result.f1 == pytest.approx(1.0)


def test_compute_binary_metrics_handles_zero_positive_predictions() -> None:
    result = compute_binary_metrics([0, 0, 0], [0, 1, 0])
    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.f1 == 0.0
    assert result.accuracy == pytest.approx(2 / 3)


def test_compute_binary_metrics_validation_errors() -> None:
    with pytest.raises(ValueError, match="empty"):
        compute_binary_metrics([], [])
    with pytest.raises(ValueError, match="does not match"):
        compute_binary_metrics([0, 1], [0])
    with pytest.raises(ValueError, match="non-finite"):
        compute_binary_metrics([[float("nan"), 1.0]], [1])
    with pytest.raises(ValueError, match="integer class labels"):
        compute_binary_metrics([0.2, 0.8], [0, 1])
    with pytest.raises(ValueError, match="at least 2 class scores"):
        compute_binary_metrics([[0.9], [0.1]], [1, 0])
