"""Offline checkpoint inference and leakage-aware medical-image evaluation.

Development only for threshold selection; expert validation requires a
previously frozen development threshold. Expert test is intentionally blocked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ep_apt.evaluation.protocol import (
    choose_development_threshold,
    evaluate_cohort,
    validate_predictions,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preprocessing_fingerprint(metadata: dict) -> str:
    """Hash the exact input transform configuration used by checkpoint inference.

    Keep this definition in sync with infer_checkpoint's preprocessing steps;
    increment transform_version if the pipeline's behavior changes.
    """
    settings = {
        "image_resolution": int(metadata["image_resolution"]),
        "normalization_mean": [float(v) for v in metadata["normalization_mean"]],
        "normalization_std": [float(v) for v in metadata["normalization_std"]],
        "resize_interpolation": str(metadata["resize_interpolation"]),
        "convert_color_mode": "RGB",
        "resize_antialias": True,
        "transform_version": 1,
    }
    mean, std = settings["normalization_mean"], settings["normalization_std"]
    if settings["image_resolution"] < 1 or len(mean) != 3 or len(std) != 3:
        raise ValueError("Invalid preprocessing dimensions")
    if not all(math.isfinite(v) for v in mean + std) or any(v <= 0 for v in std):
        raise ValueError("Preprocessing normalization must be finite with positive std")
    canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_locked_threshold(
    path: Path, checkpoint_sha256: str, preprocessing_sha256: str
) -> float:
    """Accept only a dev-selected threshold for the exact same checkpoint."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("selection_split") != "dev":
        raise ValueError("Threshold must have been selected on development data")
    if record.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("Frozen threshold belongs to a different checkpoint")
    if record.get("preprocessing_sha256") != preprocessing_sha256:
        raise ValueError("Frozen threshold preprocessing differs from this evaluation run")
    if record.get("decision_rule") != "positive if probability >= threshold":
        raise ValueError("Unsupported decision rule")
    threshold = float(record["threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Frozen threshold must be in [0, 1]")
    return threshold


def infer_checkpoint(manifest: Path, metadata: dict, checkpoint: Path, split: str,
                     *, batch_size: int = 8) -> pd.DataFrame:
    """Compute predictions without downloading upstream pretrained weights."""
    if split not in {"dev", "expert_val"}:
        raise ValueError("Inference supports only dev or expert_val; expert_test is locked")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms as T

    df = pd.read_csv(manifest, dtype={"image_id": str, "patient_id": str})
    if "split" in df and df["split"].eq("expert_test").any():
        raise ValueError("Expert-test rows are forbidden in this development runner")
    required = {"image_id", "patient_id", "split", "target", "image_path"}
    if required - set(df.columns):
        raise ValueError(f"Missing manifest columns: {sorted(required - set(df.columns))}")
    if df["image_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate image IDs")
    selected = df[df["split"] == split].copy().reset_index(drop=True)
    if selected.empty:
        raise ValueError(f"No images found in {split} partition")
    if selected[list(required)].isna().any().any():
        raise ValueError("Selected manifest contains missing fields")
    if not selected["target"].isin([0, 1]).all():
        raise ValueError("Target labels must be 0 or 1")
    if "label_source" in selected:
        expected = "nih_report_weak" if split == "dev" else "nih_expert_adjudicated"
        if not selected["label_source"].eq(expected).all():
            raise ValueError(f"Unexpected {split} label provenance")

    image_side = int(metadata["image_resolution"])
    model_name = str(metadata["model"])
    mean = tuple(float(v) for v in metadata["normalization_mean"])
    std = tuple(float(v) for v in metadata["normalization_std"])
    interpolation = T.InterpolationMode(str(metadata["resize_interpolation"]))
    transform = T.Compose([
        T.Resize((image_side, image_side), interpolation=interpolation, antialias=True),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    if model_name == "local_tiny_vit":
        from ep_apt.models.fixed_patch import TinyFixedPatchViT
        model = TinyFixedPatchViT(image_side=image_side)
    else:
        import timm
        # The complete fine-tuned state_dict is already saved in checkpoint.
        model = timm.create_model(model_name, pretrained=False, num_classes=1)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    class Images(Dataset):
        def __init__(self, paths):
            self.paths = list(paths)

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, index):
            with Image.open(self.paths[index]) as image:
                return transform(image.convert("RGB"))

    loader = DataLoader(Images(selected["image_path"]), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    probabilities: list[float] = []
    with torch.inference_mode():
        for images in loader:
            logits = model(images.to(device)).reshape(-1)
            probabilities.extend(torch.sigmoid(logits).cpu().tolist())
    selected["probability"] = probabilities
    output = selected[["image_id", "patient_id", "split", "target", "probability"]]
    validate_predictions(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned EP-APT baseline")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "expert_val"], required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-specificity", type=float, default=0.90)
    parser.add_argument("--locked-threshold", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--bootstrap-samples", type=int, default=0)
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("Output directory is not empty; select a fresh folder")
    if args.split == "dev" and args.locked_threshold is not None:
        parser.error("Development threshold must be selected from this dev cohort")
    if args.split == "expert_val" and args.locked_threshold is None:
        parser.error("Expert validation requires --locked-threshold from dev")

    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    preprocessing_hash = preprocessing_fingerprint(metadata)
    checkpoint_hash = sha256_file(args.checkpoint)
    if args.split == "expert_val":
        threshold = load_locked_threshold(
            args.locked_threshold, checkpoint_hash, preprocessing_hash
        )
        selection = None
    else:
        threshold = None
        selection = None
    predictions = infer_checkpoint(args.manifest, metadata, args.checkpoint, args.split,
                                   batch_size=args.batch_size)
    if args.split == "dev":
        selection = choose_development_threshold(
            predictions, target_specificity=args.target_specificity
        )
        selection["checkpoint_sha256"] = checkpoint_hash
        selection["preprocessing_sha256"] = preprocessing_hash
        threshold = selection["threshold"]

    report = evaluate_cohort(
        predictions,
        threshold=threshold,
        calibration_bins=args.calibration_bins,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    report["utc"] = datetime.now(timezone.utc).isoformat()
    report["checkpoint_sha256"] = checkpoint_hash
    report["preprocessing_sha256"] = preprocessing_hash
    report["manifest_sha256"] = sha256_file(args.manifest)
    report["training_git_sha"] = metadata.get("git_sha")
    report["model"] = metadata["model"]
    report["status"] = (
        "research expert-validation evaluation; not independent test or clinical validation"
        if args.split == "expert_val"
        else "research development evaluation; not clinical validation"
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.out_dir / "predictions_PRIVATE.csv", index=False)
    (args.out_dir / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if selection is not None:
        (args.out_dir / "threshold_selection.json").write_text(
            json.dumps(selection, indent=2), encoding="utf-8"
        )
    print(json.dumps({"split": args.split, "evaluation": str(args.out_dir / "evaluation.json"),
                      "auroc": report["auroc"], "auprc": report["auprc"],
                      "sensitivity": report["sensitivity"],
                      "specificity": report["specificity"]}, indent=2))


if __name__ == "__main__":
    main()
