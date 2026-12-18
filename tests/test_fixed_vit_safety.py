
"""Safety tests for the EP-APT fixed-patch ViT baseline."""

import pandas as pd
import pytest

from ep_apt.training.baseline_utils import is_better_score
from ep_apt.training.fixed_vit import (
    assert_fresh_run_directory,
    validate_manifest,
)


def make_manifest():
    """Create synthetic metadata for four separate patient groups."""
    return pd.DataFrame([
        {
            "image_id": "train.png",
            "patient_id": "P001",
            "split": "train",
            "target": 1,
            "image_path": "train.png",
        },
        {
            "image_id": "dev.png",
            "patient_id": "P002",
            "split": "dev",
            "target": 0,
            "image_path": "dev.png",
        },
        {
            "image_id": "expert_val.png",
            "patient_id": "P003",
            "split": "expert_val",
            "target": 1,
            "image_path": "expert_val.png",
        },
        {
            "image_id": "expert_test.png",
            "patient_id": "P004",
            "split": "expert_test",
            "target": 0,
            "image_path": "expert_test.png",
        },
    ])


def test_expert_cohorts_excluded_from_training():
    df = make_manifest()

    train, dev = validate_manifest(df)

    assert train["image_id"].tolist() == ["train.png"]
    assert dev["image_id"].tolist() == ["dev.png"]


@pytest.mark.parametrize(
    "overlapping_split",
    ["dev", "expert_val", "expert_test"],
)
def test_patient_leakage_is_rejected(overlapping_split):
    df = make_manifest()

    df.loc[
        df["split"] == overlapping_split,
        "patient_id",
    ] = "P001"

    with pytest.raises(ValueError, match="Patient leakage"):
        validate_manifest(df)


def test_duplicate_images_are_rejected():
    df = make_manifest()

    df.loc[1, "image_id"] = "train.png"

    with pytest.raises(ValueError, match="duplicate image IDs"):
        validate_manifest(df)


def test_invalid_labels_are_rejected():
    df = make_manifest()

    df.loc[0, "target"] = 2

    with pytest.raises(ValueError, match="Targets"):
        validate_manifest(df)


def test_missing_image_paths_are_rejected():
    df = make_manifest()

    df.loc[0, "image_path"] = None

    with pytest.raises(ValueError, match="Missing image paths"):
        validate_manifest(df)


def test_checkpoint_requires_improvement():
    assert is_better_score(0.70, None)
    assert is_better_score(0.75, 0.70)
    assert not is_better_score(0.70, 0.70)
    assert not is_better_score(0.65, 0.70)


def test_minimum_improvement():
    assert not is_better_score(0.75, 0.70, 0.10)
    assert is_better_score(0.85, 0.70, 0.10)


# ---------------------------------------------------------
# NEW TESTS: Protect saved experiment checkpoints
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "artifact",
    [
        "run_metadata.json",
        "best_weights_state_dict.pt",
        "weights_state_dict.pt",
    ],
)
def test_existing_run_artifacts_are_rejected(tmp_path, artifact):
    """Reject directories containing previous training artifacts."""

    run_dir = tmp_path / "experiment"
    run_dir.mkdir()

    (run_dir / artifact).write_text(
        "existing experiment",
        encoding="utf-8",
    )

    with pytest.raises(FileExistsError):
        assert_fresh_run_directory(run_dir)


def test_fresh_run_directory_is_allowed(tmp_path):
    """Allow new and empty experiment directories."""

    new_dir = tmp_path / "new_experiment"

    assert_fresh_run_directory(new_dir)

    new_dir.mkdir()

    assert_fresh_run_directory(new_dir)
