import pandas as pd
import pytest

from ep_apt.evaluation.protocol import (
    choose_development_threshold,
    evaluate_cohort,
    expected_calibration_error,
    validate_predictions,
)


def cohort(split="dev"):
    return pd.DataFrame({
        "image_id": [f"x{i}" for i in range(8)],
        "patient_id": [f"p{i // 2}" for i in range(8)],
        "split": [split] * 8,
        "target": [0, 0, 0, 0, 1, 1, 1, 1],
        "probability": [0.10, 0.20, 0.40, 0.40, 0.40, 0.50, 0.80, 0.90],
    })


def test_tied_negatives_are_all_excluded():
    selected = choose_development_threshold(cohort(), target_specificity=0.75)
    assert selected["achieved_dev_specificity"] == 1.0
    assert selected["achieved_dev_sensitivity"] == 0.75
    assert 0.4 < selected["threshold"] < 0.5


def test_expert_validation_cannot_select_threshold():
    with pytest.raises(ValueError, match="dev only"):
        choose_development_threshold(cohort("expert_val"))


def test_expert_test_forbidden():
    with pytest.raises(ValueError, match="Only one dev or expert_val"):
        validate_predictions(cohort("expert_test"))


def test_ties_at_one_are_infeasible():
    df = cohort()
    df.loc[0, "probability"] = 1.0
    with pytest.raises(ValueError, match="No threshold"):
        choose_development_threshold(df, target_specificity=1.0)


def test_single_class_fails_selection():
    df = cohort()
    df["target"] = 0
    with pytest.raises(ValueError, match="both|positive and negative"):
        choose_development_threshold(df)


def test_invalid_score_rejected():
    df = cohort()
    df.loc[0, "probability"] = 1.5
    with pytest.raises(ValueError, match="Probabilities"):
        choose_development_threshold(df)


def test_ece_known_example():
    assert expected_calibration_error([0, 1], [0.2, 0.8], bins=2) == pytest.approx(0.2)


def test_patient_bootstrap_is_reproducible():
    a = evaluate_cohort(cohort(), threshold=0.5, bootstrap_samples=25, seed=17)
    b = evaluate_cohort(cohort(), threshold=0.5, bootstrap_samples=25, seed=17)
    assert a == b
    assert a["patient_bootstrap"]["intervals"]["brier_score"]["valid_samples"] == 25


def test_duplicate_image_id_rejected():
    df = cohort()
    df.loc[1, "image_id"] = df.loc[0, "image_id"]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_predictions(df)


def test_confusion_counts_and_prevalence():
    result = evaluate_cohort(cohort(), threshold=0.5)
    assert result["prevalence"] == 0.5
    assert result["confusion_counts"] == {"tp": 3, "tn": 4, "fp": 0, "fn": 1}
