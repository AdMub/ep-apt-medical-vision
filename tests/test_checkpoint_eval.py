import json

import pytest

from ep_apt.evaluation.checkpoint_eval import load_locked_threshold, sha256_file


def test_frozen_threshold_matches_checkpoint(tmp_path):
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"mock-weights")
    digest = sha256_file(checkpoint)
    path = tmp_path / "threshold.json"
    path.write_text(json.dumps({
        "selection_split": "dev", "checkpoint_sha256": digest,
        "threshold": 0.42, "preprocessing_sha256": "pipeline123",
        "decision_rule": "positive if probability >= threshold",
    }), encoding="utf-8")
    assert load_locked_threshold(path, digest, "pipeline123") == 0.42
    with pytest.raises(ValueError, match="different checkpoint"):
        load_locked_threshold(path, "different", "pipeline123")


def test_frozen_threshold_rejects_test_selection(tmp_path):
    path = tmp_path / "threshold.json"
    path.write_text(json.dumps({
        "selection_split": "expert_test", "checkpoint_sha256": "abc",
        "threshold": 0.42,
        "decision_rule": "positive if probability >= threshold",
    }))
    with pytest.raises(ValueError, match="development"):
        load_locked_threshold(path, "abc", "pipeline123")


def test_infer_with_local_synthetic_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    Image = pytest.importorskip("PIL.Image")
    pytest.importorskip("torchvision")
    from ep_apt.models.fixed_patch import TinyFixedPatchViT
    from ep_apt.evaluation.checkpoint_eval import infer_checkpoint
    model = TinyFixedPatchViT(image_side=64)
    checkpoint = tmp_path / "best_weights_state_dict.pt"
    torch.save(model.state_dict(), checkpoint)
    image = tmp_path / "sample.png"
    Image.new("L", (64, 64), color=80).save(image)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("image_id,patient_id,split,target,image_path\n"
                        f"sample.png,p001,dev,0,{image.as_posix()}\n", encoding="utf-8")
    meta = {
        "image_resolution": 64, "model": "local_tiny_vit",
        "normalization_mean": [0.5, 0.5, 0.5],
        "normalization_std": [0.5, 0.5, 0.5],
        "resize_interpolation": "bilinear",
    }
    df = infer_checkpoint(manifest, meta, checkpoint, "dev", batch_size=1)
    assert len(df) == 1
    assert 0 <= df["probability"].iloc[0] <= 1
    with pytest.raises(ValueError, match="expert_test"):
        infer_checkpoint(manifest, meta, checkpoint, "expert_test")
