"""Dataset and configuration guards for full-cohort development training.

No expert-labelled cohort can enter this training workflow. These functions
have no torch dependency, so they are exercised in ordinary CI.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from ep_apt.training.fixed_vit import validate_manifest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_full_cohort(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Accept only NIH weak-labelled, patient-disjoint train and dev cohorts."""
    required = {"image_id", "patient_id", "split", "target", "image_path", "label_source"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Full-cohort manifest missing columns: {sorted(missing)}")
    if set(frame["split"].dropna()) != {"train", "dev"} or frame["split"].isna().any():
        raise ValueError("Full trainer accepts train/dev only; expert cohorts are forbidden")
    if frame["label_source"].isna().any() or not frame["label_source"].eq(
        "nih_report_weak"
    ).all():
        raise ValueError("Only NIH report-derived weak labels are permitted")
    train, dev = validate_manifest(frame)
    for name, cohort in (("train", train), ("dev", dev)):
        if cohort["target"].nunique() != 2:
            raise ValueError(f"{name} cohort must contain both binary target classes")
        # Fail on obviously broken mount paths without scanning 80k images.
        for path in cohort["image_path"].iloc[[0, -1]]:
            if not Path(path).is_file():
                raise FileNotFoundError(f"{name} image does not exist: {path}")
    return train, dev


def training_signature(settings: dict) -> str:
    """Bind a recovery checkpoint to frozen training settings and manifest."""
    canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def ensure_resume_matches(saved: dict, expected_signature: str) -> None:
    if saved.get("format_version") != 1:
        raise ValueError("Unsupported training recovery format")
    if saved.get("training_signature") != expected_signature:
        raise ValueError("Recovery checkpoint settings or dataset manifest changed")
    if not isinstance(saved.get("completed_epoch"), int) or saved["completed_epoch"] < 1:
        raise ValueError("Invalid completed epoch in recovery checkpoint")
    if not saved.get("model_state") or not saved.get("best_model_state"):
        raise ValueError("Recovery checkpoint lacks model or best-checkpoint state")


def validate_resume_runtime(
    saved: dict, *, effective_amp: bool, patience: int
) -> None:
    """Reject incompatible AMP mode or a training run already stopped early.

    AMP can be requested on a CPU but is disabled there. The saved requested
    AMP flag alone therefore cannot determine whether CUDA scaler state exists.
    Legacy epoch-1 recovery records are checked using the saved scaler state.
    This guard runs before optimizer/scaler restoration or output creation.
    """
    saved_amp = saved.get("effective_amp")
    if saved_amp is None:
        scaler_state = saved.get("scaler_state")
        if not isinstance(scaler_state, dict):
            raise ValueError("Recovery checkpoint lacks valid AMP scaler state")
        saved_amp = bool(scaler_state)
    if not isinstance(saved_amp, bool):
        raise ValueError("Recovery checkpoint has invalid effective AMP setting")
    if saved_amp != effective_amp:
        raise ValueError(
            "Recovery AMP/device mismatch: checkpoint was saved with "
            f"effective_amp={saved_amp}, but this session uses "
            f"effective_amp={effective_amp}. Use a matching device/AMP mode."
        )
    stale = saved.get("epochs_without_improvement")
    if not isinstance(stale, int) or stale < 0:
        raise ValueError("Invalid early-stopping counter in recovery checkpoint")
    if patience > 0 and stale >= patience:
        raise ValueError(
            "Recovered run already stopped early; use its saved best weights "
            "rather than training an extra epoch"
        )


def check_hyperparameters(args) -> None:
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("Epochs/batch size must be positive and workers nonnegative")
    if args.image_side < 16 or args.seed < 0 or args.patience < 0:
        raise ValueError("Invalid image resolution, seed, or patience")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Learning rate must be positive and finite")
    if not math.isfinite(args.positive_weight) or args.positive_weight < 1:
        raise ValueError("Positive weight must be finite and >= 1")
    if not math.isfinite(args.min_improvement) or args.min_improvement < 0:
        raise ValueError("Minimum improvement must be finite and non-negative")
    if args.model == "local_tiny_vit" and args.pretrained:
        raise ValueError("local_tiny_vit has no pretrained initialization")
    if args.model != "local_tiny_vit" and args.image_side != 224:
        raise ValueError("The current timm baseline is pinned to 224-pixel input")
