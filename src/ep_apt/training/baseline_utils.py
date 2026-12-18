
"""Utilities for reproducible fixed-patch ViT training."""

from __future__ import annotations

import math

import numpy as np


def calculate_positive_weight(
    targets,
    cap: float | None = None,
) -> float:
    """Calculate negative-to-positive class weight from training labels."""

    labels = np.asarray(targets)

    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("Targets must be a non-empty 1D array.")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Targets must contain only 0 and 1.")

    positives = int(labels.sum())
    negatives = int(len(labels) - positives)

    if positives == 0 or negatives == 0:
        raise ValueError("Both classes are required.")

    weight = negatives / positives

    if cap is not None:
        if not math.isfinite(cap) or cap < 1:
            raise ValueError("Weight cap must be finite and >= 1.")

        weight = min(weight, cap)

    return float(weight)


def is_better_score(
    candidate: float | None,
    best: float | None,
    min_improvement: float = 0.0,
) -> bool:
    """Check whether a development metric has improved."""

    if min_improvement < 0:
        raise ValueError("Minimum improvement cannot be negative.")

    if candidate is None or not math.isfinite(candidate):
        return False

    if best is None:
        return True

    return candidate > best + min_improvement
