"""Tests for the range-based time series precision and recall utilities."""

import numpy as np
import pytest

from sktime.performance_metrics.detection import TimeSeriesAUPRC
from sktime.performance_metrics.detection.utils import (
    _improved_cardinality_fn,
    _ts_precision_and_recall,
)
from sktime.tests.test_switch import run_test_for_class


def _labels(n, windows):
    """Return binary labels of length n, with 1 inside the given windows."""
    labels = np.zeros(n, dtype=int)
    for start, end in windows:
        labels[start:end] = 1
    return labels


@pytest.mark.skipif(
    not run_test_for_class(TimeSeriesAUPRC),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "weighted, expected_precision, expected_recall",
    [(False, 1.0, 1 / 3), (True, 1.0, 2 / 17)],
)
def test_ts_recall_counts_all_true_windows(
    weighted, expected_precision, expected_recall
):
    """Recall counts true windows after the last predicted window.

    True windows have lengths 2, 5 and 10, only the first one is detected.
    Unweighted recall is 1 / 3, length weighted recall is 2 / (2 + 5 + 10).
    """
    y_true = _labels(30, [(0, 2), (5, 10), (20, 30)])
    y_pred = _labels(30, [(0, 2)])

    precision, recall = _ts_precision_and_recall(
        y_true,
        y_pred,
        alpha=0,
        recall_cardinality_fn=_improved_cardinality_fn,
        weighted_precision=weighted,
    )

    assert np.isclose(precision, expected_precision)
    assert np.isclose(recall, expected_recall)


@pytest.mark.skipif(
    not run_test_for_class(TimeSeriesAUPRC),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "weighted, expected_precision, expected_recall",
    [(False, 1 / 3, 1.0), (True, 2 / 11, 1.0)],
)
def test_ts_precision_counts_all_predicted_windows(
    weighted, expected_precision, expected_recall
):
    """Precision counts predicted windows after the last true window.

    Predicted windows have lengths 2, 5 and 4, only the first one is correct.
    Unweighted precision is 1 / 3, length weighted precision is 2 / (2 + 5 + 4).
    """
    y_true = _labels(30, [(0, 2)])
    y_pred = _labels(30, [(0, 2), (20, 25), (26, 30)])

    precision, recall = _ts_precision_and_recall(
        y_true,
        y_pred,
        alpha=0,
        recall_cardinality_fn=_improved_cardinality_fn,
        weighted_precision=weighted,
    )

    assert np.isclose(precision, expected_precision)
    assert np.isclose(recall, expected_recall)
