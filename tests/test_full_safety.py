"""Software safety tests; no NIH images or protected labels are included."""

from argparse import Namespace

import pandas as pd
import pytest

from ep_apt.training.full_safety import (
    check_hyperparameters,
    ensure_resume_matches,
    training_signature,
    validate_full_cohort,
)


def cohort(tmp_path):
    image = tmp_path / "fake.png"
    image.write_bytes(b"dummy fixture: manifest checks only")
    return pd.DataFrame({
        "image_id": ["a", "b", "c", "d"],
        "patient_id": ["p1", "p2", "p3", "p4"],
        "split": ["train", "train", "dev", "dev"],
        "target": [0, 1, 0, 1],
        "image_path": [str(image)] * 4,
        "label_source": ["nih_report_weak"] * 4,
    })


def test_valid_weak_label_cohorts(tmp_path):
    train, dev = validate_full_cohort(cohort(tmp_path))
    assert len(train) == len(dev) == 2


@pytest.mark.parametrize("split", ["expert_val", "expert_test"])
def test_expert_rows_forbidden_even_if_train_dev_exist(tmp_path, split):
    data = cohort(tmp_path)
    data.loc[0, "split"] = split
    with pytest.raises(ValueError, match="expert cohorts are forbidden"):
        validate_full_cohort(data)


def test_expert_label_provenance_forbidden(tmp_path):
    data = cohort(tmp_path)
    data.loc[0, "label_source"] = "nih_expert_adjudicated"
    with pytest.raises(ValueError, match="weak labels"):
        validate_full_cohort(data)


def test_patient_leakage_forbidden(tmp_path):
    data = cohort(tmp_path)
    data.loc[2, "patient_id"] = "p1"
    with pytest.raises(ValueError, match="Patient leakage"):
        validate_full_cohort(data)


def test_duplicate_image_ids_forbidden(tmp_path):
    data = cohort(tmp_path)
    data.loc[2, "image_id"] = "a"
    with pytest.raises(ValueError, match="duplicate image IDs"):
        validate_full_cohort(data)


def test_signature_is_stable_and_detects_changes():
    current = {"seed": 17, "manifest_sha256": "abc", "batch_size": 16}
    assert training_signature(current) == training_signature(dict(reversed(list(current.items()))))
    changed = {**current, "batch_size": 8}
    assert training_signature(current) != training_signature(changed)


def test_recovery_fails_if_dataset_changed():
    saved = {
        "format_version": 1, "training_signature": "previous", "completed_epoch": 1,
        "model_state": {"weights": 1}, "best_model_state": {"weights": 2},
    }
    with pytest.raises(ValueError, match="manifest changed"):
        ensure_resume_matches(saved, "different")


def test_recovery_requires_full_model_state():
    saved = {"format_version": 1, "training_signature": "same", "completed_epoch": 1}
    with pytest.raises(ValueError, match="lacks model"):
        ensure_resume_matches(saved, "same")


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_positive_weight_invalid(value):
    args = Namespace(
        epochs=5, batch_size=16, num_workers=2, image_side=224, seed=17,
        patience=3, lr=3e-5, positive_weight=value, min_improvement=0.0,
        model="some_timm_model", pretrained=True,
    )
    with pytest.raises(ValueError, match="Positive weight"):
        check_hyperparameters(args)


def test_timm_requires_224_resolution():
    args = Namespace(
        epochs=5, batch_size=16, num_workers=2, image_side=384, seed=17,
        patience=3, lr=3e-5, positive_weight=1.0, min_improvement=0.0,
        model="some_timm_model", pretrained=True,
    )
    with pytest.raises(ValueError, match="224"):
        check_hyperparameters(args)
