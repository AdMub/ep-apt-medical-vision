"""Leakage-aware NIH ChestXray14 manifest creation. Not a data downloader."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

REQUIRED_SOURCE = {"Image Index", "Finding Labels", "Patient ID"}
IMAGE_ID_OPTIONS = ("Image Index", "image_id", "Image ID", "imageId", "image_index")


def load_source(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = REQUIRED_SOURCE - set(df.columns)
    if missing:
        raise ValueError(f"NIH metadata missing columns: {sorted(missing)}")
    if df["Image Index"].isna().any() or df["Patient ID"].isna().any():
        raise ValueError("Null image or patient identifiers are not permitted")
    if df["Image Index"].duplicated().any():
        raise ValueError("Duplicate NIH image IDs: manifest cannot be built safely")
    df["image_id"] = df["Image Index"].astype(str)
    df["patient_id"] = df["Patient ID"].astype(str)
    # NIH report-extracted labels are weak supervision, NOT adjudicated evidence.
    df["target"] = df["Finding Labels"].fillna("").map(
        lambda v: int("Pneumothorax" in {t.strip() for t in str(v).split("|")})
    )
    return df[["image_id", "patient_id", "target"]].copy()


def read_official_ids(path: str | Path) -> set[str]:
    ids = {line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()}
    if not ids:
        raise ValueError(f"Empty official split file: {path}")
    return ids


def load_expert(path: str | Path, label_column: str) -> pd.DataFrame:
    """Require label column to be configured explicitly. No automatic clinical label mapping."""
    df = pd.read_csv(path)
    ids = next((name for name in IMAGE_ID_OPTIONS if name in df.columns), None)
    if ids is None or label_column not in df.columns:
        raise ValueError(f"Expert CSV must have an image ID and exact label column {label_column!r}")
    if df[ids].isna().any() or df[ids].duplicated().any():
        raise ValueError("Expert image IDs must be unique and non-null")
    values = df[label_column].astype(str).str.strip().str.upper()
    bad = set(values) - {"YES", "NO"}
    if bad:
        raise ValueError(f"Expert labels require explicit YES/NO, found {sorted(bad)}")
    return pd.DataFrame({"image_id": df[ids].astype(str), "target": values.eq("YES").astype(int)})


def hash_ids(items: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(items)).encode()).hexdigest()


def check_separation(manifest: pd.DataFrame) -> None:
    if manifest["image_id"].duplicated().any():
        raise ValueError("An image appears in more than one manifest partition")
    groups = {name: set(subset["patient_id"]) for name, subset in manifest.groupby("split")}
    for i, left in enumerate(groups):
        for right in list(groups)[i + 1 :]:
            if groups[left] & groups[right]:
                raise ValueError(f"Patient leakage between {left} and {right}")


def build_manifest(
    source: pd.DataFrame,
    official_train_ids: set[str],
    official_test_ids: set[str],
    *,
    expert_val: pd.DataFrame | None = None,
    expert_test: pd.DataFrame | None = None,
    seed: int = 17,
    dev_fraction: float = 0.15,
) -> tuple[pd.DataFrame, dict]:
    if not (0 < dev_fraction < 0.5):
        raise ValueError("dev_fraction must be in (0, 0.5)")
    if official_train_ids & official_test_ids:
        raise ValueError("Official NIH train and test image lists overlap")
    all_ids = set(source["image_id"])
    for name, ids in (("official_train", official_train_ids), ("official_test", official_test_ids)):
        if not ids.issubset(all_ids):
            raise ValueError(f"{name} has {len(ids - all_ids)} IDs missing from metadata")
    v = expert_val if expert_val is not None else pd.DataFrame(columns=["image_id", "target"])
    t = expert_test if expert_test is not None else pd.DataFrame(columns=["image_id", "target"])
    v_ids, t_ids = set(v["image_id"]), set(t["image_id"])
    if v_ids & t_ids:
        raise ValueError("Expert validation and test images overlap")
    if not (v_ids | t_ids).issubset(all_ids):
        raise ValueError("Expert images not all present in source metadata")
    # All expert-cohort patients are excluded from training, even on different images.
    val_patients = set(source.loc[source["image_id"].isin(v_ids), "patient_id"])
    test_patients = set(source.loc[source["image_id"].isin(t_ids), "patient_id"])
    if val_patients & test_patients:
        raise ValueError("Expert validation and test patients overlap; cannot claim patient independence")
    candidates = source[source["image_id"].isin(official_train_ids)].copy()
    removed_shared_patients = candidates["patient_id"].isin(val_patients | test_patients).sum()
    candidates = candidates[~candidates["patient_id"].isin(val_patients | test_patients)].copy()
    if candidates["patient_id"].nunique() < 3:
        raise ValueError("Insufficient training patients for grouped train/dev partition")
    selector = GroupShuffleSplit(n_splits=1, test_size=dev_fraction, random_state=seed)
    tr, dv = next(selector.split(candidates, groups=candidates["patient_id"]))
    train = candidates.iloc[tr].copy().assign(split="train", label_source="nih_report_weak")
    dev = candidates.iloc[dv].copy().assign(split="dev", label_source="nih_report_weak")
    out_parts = [train, dev]
    for name, labels in (("expert_val", v), ("expert_test", t)):
        if labels.empty:
            continue
        part = source.loc[source["image_id"].isin(set(labels["image_id"]))][
            ["image_id", "patient_id"]
        ].merge(labels, on="image_id", how="inner", validate="one_to_one")
        part["split"] = name
        part["label_source"] = "nih_expert_adjudicated"
        out_parts.append(part)
    manifest = pd.concat(out_parts, ignore_index=True)[
        ["image_id", "patient_id", "split", "target", "label_source"]
    ]
    check_separation(manifest)
    counts = {
        str(split): {"images": int(len(group)), "patients": int(group["patient_id"].nunique()), "positives": int(group["target"].sum())}
        for split, group in manifest.groupby("split")
    }
    report = {
        "seed": seed,
        "source_rows": len(source),
        "excluded_official_test_images_not_used_for_training": len(official_test_ids),
        "excluded_training_images_sharing_expert_patient": int(removed_shared_patients),
        "expert_validation_provided": expert_val is not None,
        "expert_test_provided": expert_test is not None,
        "splits": counts,
        "split_image_id_sha256": {
            name: hash_ids(set(group["image_id"])) for name, group in manifest.groupby("split")
        },
        "caution": "Weak NIH report labels are not adjudicated. No evidence of clinical generalization.",
    }
    return manifest, report


def attach_local_images(manifest: pd.DataFrame, images_root: str | Path) -> pd.DataFrame:
    """Index existing PNGs under a local root; fail on missing or ambiguous filenames."""
    root = Path(images_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"NIH images root not found: {root}")
    index: dict[str, str] = {}
    for image in root.rglob("*.png"):
        if image.name in index:
            raise ValueError(f"Duplicate filename across image folders: {image.name}")
        index[image.name] = str(image.resolve())
    missing = set(manifest["image_id"]) - set(index)
    if missing:
        raise FileNotFoundError(f"{len(missing)} required image files missing; first: {sorted(missing)[:5]}")
    result = manifest.copy()
    result["image_path"] = result["image_id"].map(index)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Build patient-disjoint NIH manifest with protected expert sets")
    ap.add_argument("--metadata", required=True, type=Path)
    ap.add_argument("--official-train-list", required=True, type=Path)
    ap.add_argument("--official-test-list", required=True, type=Path)
    ap.add_argument("--expert-val", type=Path)
    ap.add_argument("--expert-test", type=Path)
    ap.add_argument("--expert-label-column", help="Exact expert pneumothorax label column name")
    ap.add_argument("--images-root", type=Path, help="Existing PNG directory; validate all manifest images")
    ap.add_argument("--out-dir", type=Path, default=Path("manifests/nih"))
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    if bool(args.expert_val) != bool(args.expert_test):
        ap.error("Supply BOTH expert --expert-val and --expert-test, or neither")
    if args.expert_val and not args.expert_label_column:
        ap.error("Provide the exact --expert-label-column from the expert CSV header")
    source = load_source(args.metadata)
    v = load_expert(args.expert_val, args.expert_label_column) if args.expert_val else None
    t = load_expert(args.expert_test, args.expert_label_column) if args.expert_test else None
    manifest, report = build_manifest(
        source,
        read_official_ids(args.official_train_list),
        read_official_ids(args.official_test_list),
        expert_val=v,
        expert_test=t,
        seed=args.seed,
    )
    if args.images_root:
        manifest = attach_local_images(manifest, args.images_root)
        report["images_verified"] = True
    else:
        report["images_verified"] = False
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out_dir / "manifest.csv", index=False)
    (args.out_dir / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Local-only manifest: {args.out_dir / 'manifest.csv'}")


if __name__ == "__main__":
    main()
