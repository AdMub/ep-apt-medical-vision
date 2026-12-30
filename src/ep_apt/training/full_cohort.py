"""Recoverable NIH weak-label full-cohort fixed-patch ViT training.

This is a development baseline, not APT, EP-APT or clinical validation.
The expert cohorts cannot enter this trainer. Saving a Kaggle file is NOT a
persistent backup; download the epoch recovery ZIP or save a Kaggle version.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pandas as pd
from PIL import Image

from ep_apt.training.baseline_utils import is_better_score
from ep_apt.training.fixed_vit import safe_metrics
from ep_apt.training.full_safety import (
    check_hyperparameters,
    ensure_resume_matches,
    validate_resume_runtime,
    sha256_file,
    training_signature,
    validate_full_cohort,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def atomic_torch_save(value, destination: Path) -> None:
    """Replace a complete file, never a partially written checkpoint."""
    import torch

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=".epapt-", suffix=".tmp", delete=False
    ) as handle:
        staging = Path(handle.name)
    try:
        torch.save(value, staging)
        os.replace(staging, destination)
    finally:
        staging.unlink(missing_ok=True)


def atomic_json(value: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=".epapt-", suffix=".tmp", delete=False,
        mode="w", encoding="utf-8"
    ) as handle:
        staging = Path(handle.name)
        json.dump(value, handle, indent=2, allow_nan=False)
    try:
        os.replace(staging, destination)
    finally:
        staging.unlink(missing_ok=True)


def create_recovery_archive(out_dir: Path) -> Path:
    """One self-contained latest-epoch archive; NOT persisted off Kaggle."""
    names = ["training_state.pt", "best_weights_state_dict.pt", "run_metadata.json"]
    archive = out_dir / "recovery_latest.zip"
    staging = out_dir / ".recovery_latest.tmp"
    try:
        with ZipFile(staging, "w", compression=ZIP_STORED) as stream:
            for name in names:
                stream.write(out_dir / name, arcname=name)
        os.replace(staging, archive)
    finally:
        staging.unlink(missing_ok=True)
    return archive


def configure_model(args, recovery):
    if args.model == "local_tiny_vit":
        from ep_apt.models.fixed_patch import TinyFixedPatchViT
        return TinyFixedPatchViT(image_side=args.image_side), None, {
            "normalization_mean": [0.5, 0.5, 0.5],
            "normalization_std": [0.5, 0.5, 0.5],
            "resize_interpolation": "bilinear",
        }

    import timm

    # Resume MUST NOT redownload initial pretrained weights.
    model = timm.create_model(
        args.model, pretrained=(args.pretrained and recovery is None), num_classes=1
    )
    if recovery is not None:
        preprocessing = recovery["preprocessing"]
    else:
        cfg = getattr(model, "pretrained_cfg", {}) or {}
        preprocessing = {
            "normalization_mean": list(
                cfg.get("mean", (0.485, 0.456, 0.406))
                if args.pretrained else (0.5, 0.5, 0.5)
            ),
            "normalization_std": list(
                cfg.get("std", (0.229, 0.224, 0.225))
                if args.pretrained else (0.5, 0.5, 0.5)
            ),
            "resize_interpolation": str(
                cfg.get("interpolation", "bicubic") if args.pretrained else "bilinear"
            ),
        }
    return model, timm.__version__, preprocessing


def build_loader(frame, transform, *, batch_size, workers, shuffle, generator, pin_memory):
    import torch
    from torch.utils.data import DataLoader, Dataset

    class Images(Dataset):
        def __init__(self, rows):
            self.rows = rows.reset_index(drop=True)

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            item = self.rows.iloc[index]
            with Image.open(item["image_path"]) as image:
                tensor = transform(image.convert("RGB"))
            return tensor, torch.tensor(float(item["target"]), dtype=torch.float32)

    return DataLoader(
        Images(frame), batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        generator=generator, pin_memory=pin_memory,
    )


def run(args) -> dict:
    import torch
    from torch import nn
    from torchvision import transforms as T

    check_hyperparameters(args)
    if args.resume and not args.resume.is_file():
        raise FileNotFoundError(f"Recovery checkpoint not found: {args.resume}")
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.resume:
        raise FileExistsError("Choose a new output directory or supply --resume")
    if args.resume and args.out_dir.exists() and any(args.out_dir.iterdir()):
        if (args.out_dir / "training_state.pt").resolve() != args.resume.resolve():
            raise FileExistsError("Restore into a fresh output directory or resume in-place")

    # Do not train on an expert-labelled split, even if an expert manifest was attached.
    frame = pd.read_csv(
        args.manifest, dtype={"image_id": str, "patient_id": str}
    )
    train, dev = validate_full_cohort(frame)
    if args.expected_train is not None and len(train) != args.expected_train:
        raise ValueError("Training count differs from the prespecified cohort")
    if args.expected_dev is not None and len(dev) != args.expected_dev:
        raise ValueError("Development count differs from the prespecified cohort")

    settings = {
        "manifest_sha256": sha256_file(args.manifest),
        "model": args.model,
        "pretrained": bool(args.pretrained),
        "image_side": args.image_side,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "num_workers": args.num_workers,
        "positive_weight": args.positive_weight,
        "amp": bool(args.amp),
        "patience": args.patience,
        "min_improvement": args.min_improvement,
        "train_count": len(train),
        "dev_count": len(dev),
        "torch_version": str(torch.__version__),
    }
    if args.model != "local_tiny_vit":
        import timm
        settings["timm_version"] = timm.__version__
    signature = training_signature(settings)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(args.amp and device.type == "cuda")
    if args.amp and not amp_enabled:
        print("AMP requested but CUDA unavailable; running float32", flush=True)

    recovery = (
        torch.load(args.resume, map_location="cpu", weights_only=True)
        if args.resume else None
    )
    if recovery is not None:
        ensure_resume_matches(recovery, signature)
        validate_resume_runtime(
            recovery, effective_amp=amp_enabled, patience=args.patience
        )
        if args.epochs <= recovery["completed_epoch"]:
            raise ValueError("--epochs must exceed the recovered completed epoch")
    model, timm_version, preprocessing = configure_model(args, recovery)
    model.to(device)

    interpolation = T.InterpolationMode(preprocessing["resize_interpolation"])
    transform = T.Compose([
        T.Resize((args.image_side, args.image_side), interpolation=interpolation, antialias=True),
        T.ToTensor(),
        T.Normalize(preprocessing["normalization_mean"], preprocessing["normalization_std"]),
    ])
    train_gen = torch.Generator().manual_seed(args.seed)
    dev_gen = torch.Generator().manual_seed(args.seed + 10000)
    train_loader = build_loader(
        train, transform, batch_size=args.batch_size, workers=args.num_workers,
        shuffle=True, generator=train_gen, pin_memory=device.type == "cuda",
    )
    dev_loader = build_loader(
        dev, transform, batch_size=args.batch_size, workers=args.num_workers,
        shuffle=False, generator=dev_gen, pin_memory=device.type == "cuda",
    )
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([args.positive_weight], device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    # torch.amp.GradScaler("cuda") became available after the earliest supported
    # PyTorch versions; keep a compatible fallback for torch 2.2 environments.
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    history = []
    best_epoch, best_score, stale = None, None, 0
    best_state = None
    start_epoch = 1
    if recovery is not None:
        model.load_state_dict(recovery["model_state"], strict=True)
        optimizer.load_state_dict(recovery["optimizer_state"])
        scaler.load_state_dict(recovery["scaler_state"])
        torch.set_rng_state(recovery["torch_rng_state"])
        if device.type == "cuda" and recovery.get("torch_cuda_rng_state_all"):
            torch.cuda.set_rng_state_all(recovery["torch_cuda_rng_state_all"])
        train_gen.set_state(recovery["train_generator_state"])
        dev_gen.set_state(recovery["dev_generator_state"])
        history = list(recovery["history"])
        best_epoch, best_score = recovery["best_epoch"], recovery["best_score"]
        best_state = recovery["best_model_state"]
        stale = recovery["epochs_without_improvement"]
        start_epoch = recovery["completed_epoch"] + 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "study": "NIH full-cohort fixed-patch ViT development baseline",
        "status": "Development only; weak report labels; no clinical validation",
        "git_sha": git_sha(),
        "model": args.model,
        "pretrained": bool(args.pretrained),
        "timm": timm_version,
        "torch": torch.__version__,
        "python": sys.version,
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "seed": args.seed,
        "image_resolution": args.image_side,
        **preprocessing,
        "manifest_sha256": settings["manifest_sha256"],
        "train_count": len(train),
        "train_positives": int(train["target"].sum()),
        "dev_count": len(dev),
        "dev_positives": int(dev["target"].sum()),
        "positive_weight": args.positive_weight,
        "balance_loss": args.positive_weight != 1.0,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "amp": amp_enabled,
        "train_augmentation": "none: RGB resize/to-tensor/native normalization",
        "checkpoint_selection": "Highest development AUPRC",
        "training_signature": signature,
        "best_epoch": best_epoch,
        "best_development_auprc": best_score,
        "history": history,
    }
    print(json.dumps({
        "train": len(train), "train_positive": metadata["train_positives"],
        "dev": len(dev), "dev_positive": metadata["dev_positives"],
        "device": str(device), "start_epoch": start_epoch, "amp": amp_enabled,
    }), flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total_loss, seen = 0.0, 0
        for step, (images, targets) in enumerate(train_loader, 1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp_enabled):
                logits = model(images).reshape(-1)
                loss = loss_fn(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss; no checkpoint was written")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(targets)
            seen += len(targets)
            if step % args.log_every == 0:
                print(json.dumps({
                    "epoch": epoch, "train_batches": step,
                    "training_examples_processed": seen,
                }), flush=True)

        model.eval()
        labels, probabilities = [], []
        with torch.inference_mode():
            for images, targets in dev_loader:
                images = images.to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp_enabled):
                    logits = model(images).reshape(-1)
                scores = torch.sigmoid(logits.float()).cpu().tolist()
                labels.extend(targets.tolist())
                probabilities.extend(scores)
        metrics = safe_metrics(np.asarray(labels), np.asarray(probabilities))
        record = {"epoch": epoch, "train_loss": total_loss / seen, **metrics}
        history.append(record)
        if is_better_score(metrics["auprc"], best_score, args.min_improvement):
            best_epoch, best_score, stale = epoch, metrics["auprc"], 0
            best_state = {
                key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()
            }
        else:
            stale += 1

        metadata.update({
            "epochs_completed": epoch,
            "best_epoch": best_epoch,
            "best_development_auprc": best_score,
            "history": history,
            "last_epoch_utc": utc_now(),
        })
        state = {
            "format_version": 1,
            "completed_epoch": epoch,
            "training_signature": signature,
            "preprocessing": preprocessing,
            "model_state": {
                key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()
            },
            "best_model_state": best_state,
            "optimizer_state": copy.deepcopy(optimizer.state_dict()),
            "effective_amp": amp_enabled,
            "scaler_state": scaler.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "torch_cuda_rng_state_all": (
                torch.cuda.get_rng_state_all() if device.type == "cuda" else []
            ),
            "train_generator_state": train_gen.get_state(),
            "dev_generator_state": dev_gen.get_state(),
            "best_epoch": best_epoch,
            "best_score": best_score,
            "epochs_without_improvement": stale,
            "history": history,
        }
        atomic_torch_save(best_state, args.out_dir / "best_weights_state_dict.pt")
        atomic_torch_save(state, args.out_dir / "training_state.pt")
        atomic_json(metadata, args.out_dir / "run_metadata.json")
        if args.recovery_archive:
            archive = create_recovery_archive(args.out_dir)
            print(f"EPOCH RECOVERY ZIP (download/save version): {archive}", flush=True)
        print(json.dumps(record), flush=True)
        if args.patience and stale >= args.patience:
            print("Development early stopping activated", flush=True)
            break
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Full NIH weak-label fixed-ViT baseline trainer")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--image-side", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--positive-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-improvement", type=float, default=0.0)
    parser.add_argument("--expected-train", type=int)
    parser.add_argument("--expected-dev", type=int)
    parser.add_argument("--resume", type=Path, help="Previously saved training_state.pt")
    parser.add_argument("--recovery-archive", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-every", type=int, default=200)
    args = parser.parse_args()
    if args.log_every < 1:
        parser.error("--log-every must be positive")
    run(args)


if __name__ == "__main__":
    main()
