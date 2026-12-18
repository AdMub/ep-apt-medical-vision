
"""Fixed-patch ViT development trainer for NIH ChestXray14.

Supports reproducible training, optional positive-class weighting,
development checkpoint selection, and early stopping.

The expert test cohort is never used for training or model selection.
This is not the published APT or the proposed EP-APT architecture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from ep_apt.training.baseline_utils import (
    calculate_positive_weight,
    is_better_score,
)


def git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def hash_file(path: Path) -> str:
    sha = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)

    return sha.hexdigest()


def safe_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    if np.unique(labels).size < 2:
        return {
            "auroc": None,
            "auprc": None,
            "warning": "Development partition contains only one class",
        }

    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
    }


def validate_manifest(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {
        "image_id", "patient_id", "split", "target", "image_path"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")

    allowed = {"train", "dev", "expert_val", "expert_test"}

    if df["split"].isna().any() or not set(df["split"]).issubset(allowed):
        raise ValueError("Unknown or missing dataset split")

    if df["image_id"].isna().any() or df["image_id"].duplicated().any():
        raise ValueError("Missing or duplicate image IDs")

    if df["patient_id"].isna().any():
        raise ValueError("Missing patient IDs")

    if df["target"].isna().any() or not df["target"].isin([0, 1]).all():
        raise ValueError("Targets must contain only 0 or 1")

    if df["image_path"].isna().any():
        raise ValueError("Missing image paths")

    # Prevent patient leakage between every supplied partition.
    groups = {
        split: set(group["patient_id"])
        for split, group in df.groupby("split")
    }

    for left, right in combinations(groups, 2):
        if groups[left] & groups[right]:
            raise ValueError(
                f"Patient leakage between {left} and {right}"
            )

    # Only these two weak-label cohorts are used by this trainer.
    train_df = df[df["split"] == "train"].copy()
    dev_df = df[df["split"] == "dev"].copy()

    if train_df.empty or dev_df.empty:
        raise ValueError("Training and development sets are required")

    return train_df, dev_df


def assert_fresh_run_directory(directory: Path) -> None:
    """Prevent mixing checkpoints from different training runs."""

    artifacts = [
        "run_metadata.json",
        "best_weights_state_dict.pt",
        "weights_state_dict.pt",
    ]

    existing = [
        name
        for name in artifacts
        if (directory / name).exists()
    ]

    if existing:
        raise FileExistsError(
            "Output directory already contains training artifacts: "
            + ", ".join(existing)
            + ". Choose a new --out-dir."
        )

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproducible fixed-patch ViT development trainer"
    )

    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", default="vit_tiny_patch16_224")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--image-side", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument(
        "--balance-loss",
        action="store_true",
        help="Use training-set positive class weighting",
    )
    parser.add_argument(
        "--positive-weight-cap",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Epochs without improvement; 0 disables early stopping",
    )
    parser.add_argument(
        "--min-improvement",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/fixed_vit_smoke"),
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("Invalid epochs, batch size, or worker count")

    if args.patience < 0 or args.min_improvement < 0:
        parser.error("Patience and improvement must be non-negative")

    if args.positive_weight_cap is not None and not args.balance_loss:
        parser.error("--positive-weight-cap requires --balance-loss")

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms as T

    df = pd.read_csv(args.manifest)
    train_df, dev_df = validate_manifest(df)

    # Reproducible random-number generation.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Initialise the model.
    if args.model == "local_tiny_vit":
        if args.pretrained:
            raise ValueError("local_tiny_vit has no pretrained weights")

        from ep_apt.models.fixed_patch import TinyFixedPatchViT

        model = TinyFixedPatchViT(
            image_side=args.image_side
        ).to(device)

        timm_version = None
        pretrained_config = {}

    else:
        if args.image_side != 224:
            raise ValueError("The configured timm ViT requires 224px")

        import timm

        model = timm.create_model(
            args.model,
            pretrained=args.pretrained,
            num_classes=1,
        ).to(device)

        timm_version = timm.__version__
        pretrained_config = getattr(model, "pretrained_cfg", {}) or {}

    # Use pretrained normalization when pretrained weights are requested.
    if args.pretrained:
        mean = tuple(
            pretrained_config.get("mean", (0.485, 0.456, 0.406))
        )
        std = tuple(
            pretrained_config.get("std", (0.229, 0.224, 0.225))
        )
    else:
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)

    # Match the pretrained model's image interpolation.
    if args.pretrained:
        interpolation_name = pretrained_config.get(
            "interpolation", "bicubic"
        )
    else:
        interpolation_name = "bilinear"

    interpolation = T.InterpolationMode(interpolation_name)

    transform = T.Compose([
        T.Resize(
            (args.image_side, args.image_side),
            interpolation=interpolation,
            antialias=True,
        ),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


    class LocalDataset(Dataset):
        def __init__(self, frame):
            self.rows = frame.reset_index(drop=True)

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = self.rows.iloc[index]

            with Image.open(row["image_path"]) as image:
                image = transform(image.convert("RGB"))

            target = torch.tensor(
                float(row["target"]),
                dtype=torch.float32,
            )

            return image, target

    generator = torch.Generator().manual_seed(args.seed)

    train_loader = DataLoader(
        LocalDataset(train_df),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=generator,
    )

    dev_loader = DataLoader(
        LocalDataset(dev_df),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # Optional positive-class weighting, calculated from training only.
    positive_weight = None

    if args.balance_loss:
        positive_weight = calculate_positive_weight(
            train_df["target"].to_numpy(),
            cap=args.positive_weight_cap,
        )

        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                [positive_weight],
                dtype=torch.float32,
                device=device,
            )
        )
    else:
        loss_fn = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    assert_fresh_run_directory(args.out_dir)

    best_score = None
    best_epoch = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()

        total_loss = 0.0
        total_images = 0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images).squeeze(-1)
            loss = loss_fn(logits, targets)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(targets)
            total_images += len(targets)

        model.eval()

        labels = []
        probabilities = []

        with torch.inference_mode():
            for images, targets in dev_loader:
                images = images.to(device)

                logits = model(images).squeeze(-1)
                predictions = torch.sigmoid(logits)

                probabilities.extend(
                    predictions.cpu().numpy().tolist()
                )
                labels.extend(targets.numpy().tolist())

        metrics = safe_metrics(
            np.array(labels),
            np.array(probabilities),
        )

        result = {
            "epoch": epoch,
            "train_loss": total_loss / total_images,
            **metrics,
        }

        history.append(result)
        print(json.dumps(result), flush=True)

        # Model selection uses development AUPRC only.
        score = metrics["auprc"]

        if is_better_score(
            score,
            best_score,
            args.min_improvement,
        ):
            best_score = score
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                args.out_dir / "best_weights_state_dict.pt",
            )

            print(
                f"Best development checkpoint updated: epoch {epoch}",
                flush=True,
            )
        else:
            epochs_without_improvement += 1

        if (
            args.patience > 0
            and epochs_without_improvement >= args.patience
        ):
            print("Early stopping activated.", flush=True)
            break

    # Preserve the final weights separately from the best weights.
    torch.save(
        model.state_dict(),
        args.out_dir / "weights_state_dict.pt",
    )

    metadata = {
        "study": "Fixed-patch ViT development baseline",
        "status": "Development only; expert test not evaluated",
        "utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "manifest_sha256": hash_file(args.manifest),
        "python": sys.version,
        "torch": torch.__version__,
        "timm": timm_version,
        "device": device,
        "cuda_name": (
            torch.cuda.get_device_name(0)
            if device == "cuda" else None
        ),
        "seed": args.seed,
        "model": args.model,
        "pretrained": args.pretrained,
        "pretrained_source": (
            pretrained_config.get("hf_hub_id")
            or pretrained_config.get("url")
            if args.pretrained else None
        ),
        "epochs_requested": args.epochs,
        "epochs_completed": len(history),
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "image_resolution": args.image_side,
        "resize_interpolation": interpolation_name,
        "normalization_mean": mean,
        "normalization_std": std,
        "balance_loss": args.balance_loss,
        "positive_weight": positive_weight,
        "positive_weight_cap": args.positive_weight_cap,
        "train_count": len(train_df),
        "dev_count": len(dev_df),
        "best_epoch": best_epoch,
        "best_development_auprc": best_score,
        "checkpoint_selection": "Highest development AUPRC",
        "early_stopping_patience": args.patience,
        "min_improvement": args.min_improvement,
        "history": history,
        "note": (
            "NIH weak labels are not adjudicated. "
            "No expert-test evaluation or clinical validation."
        ),
    }

    (args.out_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(
        "Training completed. Checkpoints saved:",
        args.out_dir,
        flush=True,
    )


if __name__ == "__main__":
    main()
