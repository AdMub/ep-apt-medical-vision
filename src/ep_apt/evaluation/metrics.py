
"""Evaluation metrics for binary medical-image classification."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)


def evaluate_binary_predictions(
    targets,
    probabilities,
    threshold=0.5,
):
    """Evaluate binary predictions using true labels and probabilities."""

    labels = np.asarray(targets)
    scores = np.asarray(probabilities, dtype=float)

    # Check that both inputs are valid.
    if (
        labels.ndim != 1
        or scores.ndim != 1
        or len(labels) == 0
        or len(labels) != len(scores)
    ):
        raise ValueError(
            "Labels and probabilities must be non-empty, "
            "one-dimensional arrays of equal length."
        )

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1.")

    if not np.isfinite(scores).all():
        raise ValueError("Probabilities must be finite.")

    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    labels = labels.astype(int)

    # Convert probabilities into predicted classes.
    predictions = (scores >= threshold).astype(int)

    # Calculate confusion-matrix counts.
    tp = int(np.sum((labels == 1) & (predictions == 1)))
    tn = int(np.sum((labels == 0) & (predictions == 0)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))

    # These metrics require both positive and negative labels.
    if np.unique(labels).size == 2:
        auroc = float(roc_auc_score(labels, scores))
        auprc = float(average_precision_score(labels, scores))
    else:
        auroc = None
        auprc = None

    sensitivity = tp / (tp + fn) if tp + fn > 0 else None
    specificity = tn / (tn + fp) if tn + fp > 0 else None

    brier_score = float(brier_score_loss(labels, scores))

    return {
        "sample_count": len(labels),
        "positive_count": int(labels.sum()),
        "auroc": auroc,
        "auprc": auprc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "brier_score": brier_score,
        "threshold": threshold,
    }
