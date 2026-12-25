"""Evaluation protocol: development-only thresholds and patient-cluster uncertainty."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ep_apt.evaluation.metrics import evaluate_binary_predictions

REQUIRED_COLUMNS = {"image_id", "patient_id", "split", "target", "probability"}


def validate_predictions(frame: pd.DataFrame) -> str:
    """Validate a single development or expert-validation prediction cohort."""
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    if frame.empty or frame[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Prediction records must be nonempty and non-null")
    if frame["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in predictions")
    splits = set(frame["split"])
    if len(splits) != 1 or not splits.issubset({"dev", "expert_val"}):
        raise ValueError("Only one dev or expert_val cohort is permitted")
    evaluate_binary_predictions(frame["target"], frame["probability"])
    return next(iter(splits))


def choose_development_threshold(
    frame: pd.DataFrame, *, target_specificity: float = 0.90
) -> dict:
    """Choose the lowest score cutoff achieving target specificity on dev.

    A prediction is positive when probability >= threshold. Moving just above
    an observed negative score excludes its entire tied-score group.
    """
    split = validate_predictions(frame)
    if split != "dev":
        raise ValueError("Threshold selection is allowed on dev only")
    if not math.isfinite(target_specificity) or not 0 < target_specificity <= 1:
        raise ValueError("Target specificity must be in (0, 1]")

    labels = frame["target"].to_numpy(dtype=int)
    scores = frame["probability"].to_numpy(dtype=float)
    if np.unique(labels).size != 2:
        raise ValueError("Threshold selection requires positive and negative dev labels")

    negative_scores = np.sort(scores[labels == 0])
    required_tn = max(1, math.ceil(target_specificity * len(negative_scores) - 1e-10))
    threshold = float(np.nextafter(negative_scores[required_tn - 1], np.inf))
    if threshold > 1:
        raise ValueError("No threshold in [0, 1] achieves the requested specificity")
    metrics = evaluate_binary_predictions(labels, scores, threshold=threshold)
    assert metrics["specificity"] >= target_specificity - 1e-12

    return {
        "selection_split": "dev",
        "target_specificity": float(target_specificity),
        "threshold": threshold,
        "achieved_dev_specificity": metrics["specificity"],
        "achieved_dev_sensitivity": metrics["sensitivity"],
        "dev_positive_count": metrics["positive_count"],
        "dev_negative_count": metrics["sample_count"] - metrics["positive_count"],
        "decision_rule": "positive if probability >= threshold",
    }


def expected_calibration_error(targets, probabilities, *, bins: int = 10) -> float:
    """Compute equal-width, absolute-difference expected calibration error."""
    if not isinstance(bins, int) or bins < 2:
        raise ValueError("bins must be an integer >= 2")
    evaluate_binary_predictions(targets, probabilities)
    labels = np.asarray(targets, dtype=float)
    scores = np.asarray(probabilities, dtype=float)
    assignments = np.minimum((scores * bins).astype(int), bins - 1)
    error = 0.0
    for index in range(bins):
        mask = assignments == index
        if mask.any():
            error += mask.mean() * abs(labels[mask].mean() - scores[mask].mean())
    return float(error)


def evaluate_cohort(
    frame: pd.DataFrame,
    *,
    threshold: float,
    calibration_bins: int = 10,
    bootstrap_samples: int = 0,
    seed: int = 17,
) -> dict:
    """Evaluate frozen-threshold predictions; resample whole patients for CIs."""
    split = validate_predictions(frame)
    if not isinstance(bootstrap_samples, int) or bootstrap_samples < 0:
        raise ValueError("bootstrap_samples must be non-negative")
    labels = frame["target"].to_numpy(dtype=int)
    scores = frame["probability"].to_numpy(dtype=float)
    result = {
        "split": split,
        **evaluate_binary_predictions(labels, scores, threshold=threshold),
        "ece_equal_width": expected_calibration_error(labels, scores, bins=calibration_bins),
        "calibration_bins": calibration_bins,
        "patient_count": int(frame["patient_id"].nunique()),
    }
    decisions = scores >= threshold
    result["prevalence"] = float(labels.mean())
    result["confusion_counts"] = {
        "tp": int(np.sum((labels == 1) & decisions)),
        "tn": int(np.sum((labels == 0) & ~decisions)),
        "fp": int(np.sum((labels == 0) & decisions)),
        "fn": int(np.sum((labels == 1) & ~decisions)),
    }
    if not bootstrap_samples:
        return result

    patient_rows: dict[str, list[int]] = {}
    for index, patient in enumerate(frame["patient_id"].astype(str)):
        patient_rows.setdefault(patient, []).append(index)
    groups = [np.asarray(indices, dtype=int) for indices in patient_rows.values()]
    rng = np.random.default_rng(seed)
    names = ["auroc", "auprc", "sensitivity", "specificity", "brier_score"]
    samples = {name: [] for name in names}
    for _ in range(bootstrap_samples):
        draw = rng.integers(0, len(groups), size=len(groups))
        indices = np.concatenate([groups[j] for j in draw])
        metrics = evaluate_binary_predictions(labels[indices], scores[indices], threshold)
        for name in names:
            if metrics[name] is not None:
                samples[name].append(metrics[name])
    result["patient_bootstrap"] = {
        "samples_requested": bootstrap_samples,
        "seed": seed,
        "method": "patient-cluster percentile, 95%",
        "intervals": {
            name: (
                {
                    "lower": float(np.quantile(values, 0.025)),
                    "upper": float(np.quantile(values, 0.975)),
                    "valid_samples": len(values),
                }
                if values else None
            )
            for name, values in samples.items()
        },
    }
    return result
