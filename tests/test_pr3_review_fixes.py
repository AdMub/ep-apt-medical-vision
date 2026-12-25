"""Regression tests for PR #3 preprocessing and threshold integrity."""

import json

import pytest

from ep_apt.evaluation.checkpoint_eval import (
    load_locked_threshold,
    preprocessing_fingerprint,
)


def sample_metadata():
    return {
        "image_resolution": 224,
        "normalization_mean": [0.5, 0.5, 0.5],
        "normalization_std": [0.5, 0.5, 0.5],
        "resize_interpolation": "bicubic",
    }


def test_preprocessing_fingerprint_is_stable():
    metadata = sample_metadata()
    assert preprocessing_fingerprint(metadata) == preprocessing_fingerprint(
        json.loads(json.dumps(metadata, sort_keys=True))
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("image_resolution", 192),
        ("normalization_mean", [0.4, 0.5, 0.5]),
        ("normalization_std", [0.5, 0.3, 0.5]),
        ("resize_interpolation", "bilinear"),
    ],
)
def test_preprocessing_changes_invalidate_fingerprint(key, value):
    original = sample_metadata()
    modified = sample_metadata()
    modified[key] = value
    assert preprocessing_fingerprint(original) != preprocessing_fingerprint(modified)


def test_frozen_threshold_rejects_preprocessing_mismatch(tmp_path):
    record = {
        "selection_split": "dev",
        "checkpoint_sha256": "same-checkpoint",
        "preprocessing_sha256": preprocessing_fingerprint(sample_metadata()),
        "threshold": 0.42,
        "decision_rule": "positive if probability >= threshold",
    }
    path = tmp_path / "threshold_selection.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert load_locked_threshold(
        path, "same-checkpoint", record["preprocessing_sha256"]
    ) == 0.42
    altered = sample_metadata()
    altered["resize_interpolation"] = "bilinear"
    with pytest.raises(ValueError, match="preprocessing"):
        load_locked_threshold(
            path, "same-checkpoint", preprocessing_fingerprint(altered)
        )


def test_legacy_threshold_without_preprocessing_is_rejected(tmp_path):
    record = {
        "selection_split": "dev",
        "checkpoint_sha256": "same-checkpoint",
        "threshold": 0.42,
        "decision_rule": "positive if probability >= threshold",
    }
    path = tmp_path / "threshold_selection.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="preprocessing"):
        load_locked_threshold(
            path, "same-checkpoint", preprocessing_fingerprint(sample_metadata())
        )


def test_invalid_normalization_is_rejected():
    metadata = sample_metadata()
    metadata["normalization_std"] = [0.5, 0.0, 0.5]
    with pytest.raises(ValueError, match="normalization"):
        preprocessing_fingerprint(metadata)
