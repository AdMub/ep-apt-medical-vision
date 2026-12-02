"""Train a *fixed-patch* timm ViT baseline on local NIH weak-label images.

This is not the official APT nor the proposed evidence-aware architecture.
The expert test partition is prohibited in all training/selection routines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score


def git_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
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
        return {"auroc": None, "auprc": None, "warning": "Only one class in development partition"}
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Fixed ViT baseline; development evaluation only")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--model", default="vit_tiny_patch16_224")
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--image-side", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("experiments/fixed_vit_smoke"))
    args = ap.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        ap.error("epochs and batch-size must be positive")

    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Dataset
        from torchvision import transforms as T
    except ImportError as exc:
        raise SystemExit("Install training dependencies: python -m pip install -e '.[train]' ") from exc

    df = pd.read_csv(args.manifest)
    required = {"image_id", "patient_id", "target", "split", "image_path"}
    if not required.issubset(df.columns):
        raise ValueError(f"Manifest missing {sorted(required - set(df.columns))}; run NIH audit with --images-root")
    if df["image_path"].isna().any():
        raise ValueError("Missing image paths")
    if not set(df["split"]).issubset({"train", "dev", "expert_val", "expert_test"}):
        raise ValueError("Unrecognized manifest partitions")
    # Never train on expert validation or test. Only weak-label development split may be evaluated here.
    train_df = df.loc[df["split"] == "train"].copy()
    dev_df = df.loc[df["split"] == "dev"].copy()
    if train_df.empty or dev_df.empty:
        raise ValueError("Both train and dev must be nonempty")
    if set(train_df["patient_id"]) & set(dev_df["patient_id"]):
        raise ValueError("Train/dev patient overlap detected")
    if not {0, 1}.issuperset(set(df["target"].dropna())):
        raise ValueError("Targets must be binary (0/1)")

    transform = T.Compose(
        [T.Resize((args.image_side, args.image_side)), T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)]
    )

    class LocalDataset(Dataset):
        def __init__(self, frame: pd.DataFrame):
            self.rows = frame.reset_index(drop=True)

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int):
            row = self.rows.iloc[index]
            with Image.open(row["image_path"]) as pil:
                image = transform(pil.convert("RGB"))
            return image, torch.tensor(float(row["target"]), dtype=torch.float32)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader = DataLoader(LocalDataset(train_df), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    dev_loader = DataLoader(LocalDataset(dev_df), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    if args.model == "local_tiny_vit":
        if args.pretrained:
            raise ValueError("local_tiny_vit has no pretrained weights")
        from ep_apt.models.fixed_patch import TinyFixedPatchViT

        model = TinyFixedPatchViT(image_side=args.image_side).to(device)
        timm_version = None
    else:
        if args.image_side != 224:
            raise ValueError("timm smoke model expects --image-side 224")
        try:
            import timm
        except ImportError as exc:
            raise SystemExit("timm missing: python -m pip install -e '[train]' ") from exc
        model = timm.create_model(args.model, pretrained=args.pretrained, num_classes=1).to(device)
        timm_version = timm.__version__
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history = []
    for epoch in range(args.epochs):
        model.train()
        total, total_n = 0.0, 0
        for images, y in train_loader:
            images, y = images.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images).squeeze(-1)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().item()) * len(y)
            total_n += len(y)
        model.eval()
        ys, ps = [], []
        with torch.inference_mode():
            for images, y in dev_loader:
                logits = model(images.to(device)).squeeze(-1)
                ps.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                ys.extend(y.numpy().tolist())
        result = {"epoch": epoch + 1, "train_loss": total / total_n, **safe_metrics(np.array(ys), np.array(ps))}
        history.append(result)
        print(json.dumps(result))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out_dir / "weights_state_dict.pt")
    metadata = {
        "study": "Fixed-patch ViT exploratory development baseline, NOT published APT",
        "status": "smoke/development, no expert test evaluation",
        "utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "manifest_sha256": hash_file(args.manifest),
        "python": sys.version,
        "torch": torch.__version__,
        "timm": timm_version,
        "device": device,
        "cuda_name": torch.cuda.get_device_name() if device == "cuda" else None,
        "seed": args.seed,
        "model": args.model,
        "pretrained": args.pretrained,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "image_resolution": args.image_side,
        "transform": f"Resize({args.image_side},{args.image_side}), RGB, ToTensor, Normalize(mean=.5,std=.5)",
        "train_count": len(train_df),
        "dev_count": len(dev_df),
        "history": history,
        "methodological_note": "High-resolution confirmatory study requires separately specified resolution and a matched APT comparator.",
    }
    (args.out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Development checkpoint and metadata saved locally: {args.out_dir}")


if __name__ == "__main__":
    main()
