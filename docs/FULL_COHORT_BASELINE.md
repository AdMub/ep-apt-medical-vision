# Phase 4: NIH full-cohort fixed-patch ViT development baseline

## Purpose and limits

This is the **first full-cohort training baseline**, not a trained EP-APT allocator, the
published APT implementation, a high-resolution radiology study, or a clinical model.
It supersedes the 512-image engineering pilot only **after** successful full-cohort
training and separate evaluation. Weak NIH report-derived labels are not the adjudicated
reference standard. Do not infer clinical utility from internal development metrics.

The training corpus must contain only `train` and `dev` rows. Expert-validation and
expert-test rows, or adjudicated `label_source` values, cause hard failures.
The saved development split must remain patient-disjoint from training and expert
cohorts; train/dev patient overlap is checked by code. Check the original manifest
audit as well. No expert data are needed for this phase.

## Recommended first controlled run (prespecify before execution)

- **Architecture:** `vit_tiny_patch16_224.augreg_in21k_ft_in1k`, pretrained ImageNet weights.
- **Input:** 224 pixels, RGB, timm-native mean/std and interpolation, deterministic resize.
- **Images:** all 67,621 NIH weak-label training images; 11,990 development images.
- **Loss:** unweighted BCEWithLogitsLoss (`--positive-weight 1.0`). This avoids
  repeating the pilot's simultaneous positive enrichment and positive weighting.
- **Optimizer:** AdamW, learning rate `3e-5`, batch size `16`, up to 5 epochs,
  seed 17. These are initial engineering configurations, *not* optimized or
  justified hyperparameters for a confirmatory comparison.
- **Selection:** highest development AUPRC, early stopping patience 3.
- **Precision:** CUDA mixed precision via `torch.autocast` + `torch.amp.GradScaler`.
- **No augmentation:** first ensure reproducible baseline. Later controlled
  augmentations, higher resolutions, and stronger pretrained backbones need
  prespecified, fair comparisons with published APT and EP-APT.
- **Output:** current training state, best inference weights, metadata and
  latest self-contained epoch recovery ZIP. The recovery archive is an ordinary
  Kaggle working file, **not automatically persistent**.

## Local software testing first

In VS Code / Git Bash after integrating this bundle on its own branch:

```bash
python -m ruff check src scripts tests
python -m pytest -q
python -m compileall -q src scripts
python -m ep_apt.training.full_cohort --help
```

Do not push patient-level manifests or images. Review CodeRabbit once for the
completed cohesive milestone, then merge before training on Kaggle.

## Kaggle execution (AFTER code is merged)

Restore the already verified `development_with_paths.csv` via your existing private
Kaggle development checkpoint dataset and attach the public NIH image dataset.
Enable GPU. Clone the verified merged repository revision as in the previous
inference notebook; verify it matches the new merge commit. Install the package's
`train` extra if necessary. In a Kaggle shell or notebook cell, run:

```bash
PYTHONPATH=/kaggle/working/epapt_full_code/src python -u -m ep_apt.training.full_cohort \
  --manifest /kaggle/working/epapt_restored/development_with_paths.csv \
  --expected-train 67621 --expected-dev 11990 \
  --model vit_tiny_patch16_224.augreg_in21k_ft_in1k \
  --pretrained --image-side 224 \
  --epochs 5 --batch-size 16 --lr 3e-5 \
  --positive-weight 1.0 --seed 17 --num-workers 2 \
  --amp --patience 3 \
  --out-dir /kaggle/working/epapt_full_training_01
```

This is a **template**: verify the checkout, path, environment, model weight access,
remaining Kaggle session/GPU quota and available disk before running. The first
model initialization may require internet or a cached pretrained timm model.
If Kaggle disallows network access and weights are not cached, stop; do not
silently train from scratch and compare it to the pretrained pilot.

At the end of every completed epoch, the trainer emits:

- `training_state.pt` — last model, optimizer, AMP scaler and RNG states, plus
  best model state, manifest/settings signature and history.
- `best_weights_state_dict.pt` — evaluator-compatible inference weights.
- `run_metadata.json` — exact preprocessing, hyperparameters and provenance.
- `recovery_latest.zip` — contains all three above and can resume from an epoch.

**Download `recovery_latest.zip` after each completed epoch or save a Kaggle
notebook version that preserves outputs.** It does not automatically upload to
persistent Kaggle Datasets, Google Drive or GitHub. Note that interrupted
mid-epoch training resumes from the last *completed* epoch, not the last batch.

### Resume (after Kaggle reset)

Attach/upload the most recently downloaded recovery ZIP as a **private** Kaggle
input, extract it to a new working directory, then use its `training_state.pt`:

```bash
PYTHONPATH=/kaggle/working/epapt_full_code/src python -u -m ep_apt.training.full_cohort \
  --manifest /kaggle/working/epapt_restored/development_with_paths.csv \
  --expected-train 67621 --expected-dev 11990 \
  --model vit_tiny_patch16_224.augreg_in21k_ft_in1k --pretrained \
  --epochs 5 --batch-size 16 --lr 3e-5 \
  --positive-weight 1.0 --seed 17 --num-workers 2 --amp --patience 3 \
  --resume /kaggle/working/epapt_recovery/training_state.pt \
  --out-dir /kaggle/working/epapt_full_training_resumed_01
```

The resume guard checks both the original dataset/settings and the effective
AMP mode (CPU float32 versus CUDA mixed precision). It also refuses to
continue a checkpoint that already met the early-stopping patience. These
checks prevent a device-specific scaler crash and an unintended extra epoch.

A separate GitHub Actions CPU job runs the synthetic training/recovery test
with installed PyTorch and torchvision, avoiding silent CI skips.

The output directory for restored sessions must start empty. Do not change the
manifest contents, model, learning rate, batch size, image size, seed or other
frozen settings. The epoch target (`--epochs`) may increase; it must be greater
than the recovered epoch. In-place resumption is also supported when the
original output directory still exists.

Only restore recovery archives you generated yourself; even restricted PyTorch
loading is not a reason to accept untrusted checkpoint files. Cross-GPU or
library-version changes can affect exact bitwise reproducibility; record versions
and compare resumed experiments carefully.

## Evaluation and future confirmatory design

After training, evaluate `best_weights_state_dict.pt` using the merged Phase 2
evaluator with the matching `run_metadata.json`. Select a threshold on development
at the prespecified specificity target, report weak-label AUROC/AUPRC, Brier/ECE,
and patient-grouped bootstrap intervals. Keep expert test **untouched**.

This single initial model run is insufficient for paper-level claims. Plan repeated
seeds, a prespecified unweighted-vs-weighted loss comparison, high-resolution
fixed-token baselines, a faithful upstream APT reproduction pinned to its commit,
matched token and measured-latency budgets, and predefined EP-APT ablations.
The four key dimensions must be reported: accuracy/sensitivity, actual measured
latency, token count, and uncertainty. Document null/negative results and comply
with CLAIM 2024 reporting guidance; the checklist alone does not establish a
sound design or clinical applicability.
