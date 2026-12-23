
"""Tests for binary medical-image evaluation metrics."""

import pytest

from ep_apt.evaluation.metrics import evaluate_binary_predictions


def test_perfect_predictions():
    labels = [0, 0, 1, 1]
    probabilities = [0.1, 0.4, 0.6, 0.9]

    results = evaluate_binary_predictions(
        labels,
        probabilities,
    )

    assert results["sample_count"] == 4
    assert results["positive_count"] == 2
    assert results["auroc"] == pytest.approx(1.0)
    assert results["auprc"] == pytest.approx(1.0)
    assert results["sensitivity"] == pytest.approx(1.0)
    assert results["specificity"] == pytest.approx(1.0)
    assert results["brier_score"] == pytest.approx(0.085)


def test_single_class():
    labels = [0, 0, 0]
    probabilities = [0.1, 0.2, 0.3]

    results = evaluate_binary_predictions(
        labels,
        probabilities,
    )

    assert results["auroc"] is None
    assert results["auprc"] is None
    assert results["sensitivity"] is None
    assert results["specificity"] == 1.0


def test_invalid_probabilities():
    with pytest.raises(ValueError):
        evaluate_binary_predictions(
            [0, 1],
            [0.2, 1.5],
        )


def test_custom_threshold():
    labels = [0, 0, 1, 1]
    probabilities = [0.2, 0.5, 0.5, 0.8]

    results = evaluate_binary_predictions(
        labels,
        probabilities,
        threshold=0.7,
    )

    assert results["sensitivity"] == pytest.approx(0.5)
    assert results["specificity"] == pytest.approx(1.0)
