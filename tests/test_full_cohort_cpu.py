"""Tiny synthetic-only CPU execution test for checkpoint/recovery mechanics."""

from argparse import Namespace
from zipfile import ZipFile

import pandas as pd
import pytest


def test_epoch_checkpoint_and_resume(tmp_path):
    torch = pytest.importorskip("torch")
    Image = pytest.importorskip("PIL.Image")
    pytest.importorskip("torchvision")
    from ep_apt.training.full_cohort import run

    records = []
    for split in ("train", "dev"):
        for idx in range(4):
            path = tmp_path / f"{split}_{idx}.png"
            Image.new("L", (64, 64), color=(40 + 30 * idx)).save(path)
            records.append({
                "image_id": path.name, "patient_id": f"{split}_{idx}",
                "split": split, "target": idx % 2,
                "image_path": str(path), "label_source": "nih_report_weak",
            })
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(records).to_csv(manifest, index=False)
    out = tmp_path / "run"
    args = Namespace(
        manifest=manifest, out_dir=out, model="local_tiny_vit", pretrained=False,
        image_side=64, epochs=1, batch_size=2, lr=1e-4,
        positive_weight=1.0, seed=17, num_workers=0, amp=False,
        patience=0, min_improvement=0.0, expected_train=4, expected_dev=4,
        resume=None, recovery_archive=True, log_every=100,
    )
    first = run(args)
    assert first["epochs_completed"] == 1
    for name in ["best_weights_state_dict.pt", "run_metadata.json", "training_state.pt",
                 "recovery_latest.zip"]:
        assert (out / name).is_file()
    with ZipFile(out / "recovery_latest.zip") as archive:
        assert "training_state.pt" in archive.namelist()
    state = torch.load(out / "training_state.pt", map_location="cpu", weights_only=True)
    assert state["completed_epoch"] == 1
    assert state["best_model_state"]

    # Resume for an additional epoch, preserving the original optimizer state.
    args.resume = out / "training_state.pt"
    args.epochs = 2
    second = run(args)
    assert second["epochs_completed"] == 2
    assert [record["epoch"] for record in second["history"]] == [1, 2]

    # Continuing for two epochs must match an uninterrupted two-epoch CPU run.
    uninterrupted_out = tmp_path / "uninterrupted"
    args.resume = None
    args.out_dir = uninterrupted_out
    uninterrupted = run(args)
    assert uninterrupted["epochs_completed"] == 2
    uninterrupted_state = torch.load(
        uninterrupted_out / "training_state.pt", map_location="cpu", weights_only=True
    )
    resumed_state = torch.load(out / "training_state.pt", map_location="cpu", weights_only=True)
    for name, tensor in resumed_state["model_state"].items():
        assert torch.equal(tensor, uninterrupted_state["model_state"][name]), name

    # Refuse to resume with different hyperparameters or changed manifest.
    args.resume = out / "training_state.pt"
    args.out_dir = out
    args.epochs = 3
    args.lr *= 2
    with pytest.raises(ValueError, match="settings or dataset manifest changed"):
        run(args)


def test_recovery_files_can_be_restored_to_new_directory(tmp_path):
    from ep_apt.training.full_cohort import create_recovery_archive
    folder = tmp_path / "recovery"
    folder.mkdir()
    for name in ["training_state.pt", "best_weights_state_dict.pt", "run_metadata.json"]:
        (folder / name).write_bytes(b"synthetic fixture")
    backup = create_recovery_archive(folder)
    assert backup.is_file()
    with ZipFile(backup) as archive:
        assert set(archive.namelist()) == {
            "training_state.pt", "best_weights_state_dict.pt", "run_metadata.json"
        }
