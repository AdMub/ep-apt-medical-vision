from pathlib import Path

import pandas as pd
import pytest

from ep_apt.data.nih import (
    attach_local_images,
    build_manifest,
    check_separation,
    load_expert,
    load_source,
    read_official_ids,
)

FIX = Path(__file__).resolve().parents[1] / "examples" / "fixtures"


def inputs():
    source = load_source(FIX / "nih_synthetic.csv")
    tr = read_official_ids(FIX / "train_val_list.txt")
    te = read_official_ids(FIX / "test_list.txt")
    ev = load_expert(FIX / "expert_validation_synthetic.csv", "Pneumothorax")
    et = load_expert(FIX / "expert_test_synthetic.csv", "Pneumothorax")
    return source, tr, te, ev, et


def test_complete_manifest_is_patient_disjoint():
    source, tr, te, ev, et = inputs()
    out, report = build_manifest(source, tr, te, expert_val=ev, expert_test=et)
    assert len(out) == 12  # 10 weak-development + 2 expert
    assert set(out["split"]) == {"train", "dev", "expert_val", "expert_test"}
    assert report["excluded_training_images_sharing_expert_patient"] == 2
    assert out.loc[out["image_id"].eq("expert_011.png"), "target"].item() == 1
    assert out.loc[out["image_id"].eq("expert_012.png"), "target"].item() == 0
    assert "SYN_P11" not in set(out.loc[out["split"].eq("train"), "patient_id"])
    check_separation(out)


def test_cannot_overlap_expert_images():
    source, tr, te, ev, _ = inputs()
    with pytest.raises(ValueError, match="overlap"):
        build_manifest(source, tr, te, expert_val=ev, expert_test=ev)


def test_cannot_overlap_expert_patients():
    source, tr, te, ev, et = inputs()
    altered = et.copy()
    altered.loc[:, "image_id"] = "synthetic_011.png"  # same patient as expert validation
    with pytest.raises(ValueError, match="patients overlap"):
        build_manifest(source, tr, te, expert_val=ev, expert_test=altered)


def test_expert_labels_must_be_yes_no(tmp_path):
    path = tmp_path / "expert.csv"
    pd.DataFrame({"Image Index": ["a.png"], "Pneumothorax": ["HEDGE"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="YES/NO"):
        load_expert(path, "Pneumothorax")


def test_explicit_label_column_required():
    with pytest.raises(ValueError, match="exact label column"):
        load_expert(FIX / "expert_validation_synthetic.csv", "Pneumonia")


def test_metadata_image_duplicate_rejected(tmp_path):
    data = pd.read_csv(FIX / "nih_synthetic.csv")
    data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
    path = tmp_path / "dupe.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Duplicate NIH image"):
        load_source(path)


def test_missing_images_fail_closed(tmp_path):
    source, tr, te, ev, et = inputs()
    out, _ = build_manifest(source, tr, te, expert_val=ev, expert_test=et)
    with pytest.raises(FileNotFoundError, match="required image files missing"):
        attach_local_images(out, tmp_path)


def test_nih_label_token_matching(tmp_path):
    df = pd.DataFrame({"Image Index": ["a.png", "b.png", "c.png"], "Patient ID": [1,2,3], "Finding Labels": ["Pneumothorax|Edema", "No Finding", "NotPneumothorax"]})
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    assert load_source(path)["target"].tolist() == [1, 0, 0]
