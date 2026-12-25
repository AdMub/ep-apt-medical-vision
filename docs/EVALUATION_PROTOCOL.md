# EP-APT Phase 2: Checkpoint evaluation (development only)

This module makes **no diagnostic claims**. It evaluates the previously trained fixed-patch ViT, not the proposed evidence-preserving architecture or the published APT comparator. The NIH weak labels are report-derived.

## Files

- `evaluation/protocol.py`: prediction validation, development-only threshold selection, ECE, patient-grouped bootstrap confidence intervals.
- `evaluation/checkpoint_eval.py`: reconstructs a model from the trainer's `run_metadata.json`, safely loads `state_dict` weights and produces private predictions and evaluation reports.
- `evaluation/metrics.py`: existing AUROC, AUPRC, sensitivity, specificity and Brier score implementation; unchanged.

## Protocol

1. Choose **one** model checkpoint and document its training provenance. The training script chose the checkpoint with development AUPRC. This is model selection, not independent testing.
2. Run prediction only on a **development** manifest with verified image paths and `split=dev`. The threshold selector chooses the smallest score threshold satisfying the *empirical* target specificity. Predictions use `probability >= threshold`. Scores tied at the cutoff are all handled together.
3. Freeze `threshold_selection.json` (contains checkpoint SHA-256) **before** any expert validation evaluation. This does not calibrate the predicted probabilities.
4. An optional `expert_val` run requires the locked development threshold and matching exact checkpoint. The separate `expert_test` split is **intentionally unsupported**.
5. The output includes a Brier score, equal-width 10-bin expected calibration error (ECE), optional 95% patient-resampled bootstrap intervals, and predicted probabilities. These are **exploratory summaries**, not calibrated risk estimates or clinical validation.

## Example usage once the relevant private files are available

Run this in an environment with `torch`, `torchvision`, and `timm` installed; **no model retraining is required**. Existing checkpoints hold the complete trained weights; `pretrained=False` is used when rebuilding the network to avoid unnecessary model downloads.

```bash
python -m ep_apt.evaluation.checkpoint_eval \
  --manifest PRIVATE_DEV_MANIFEST.csv \
  --metadata run_metadata.json \
  --checkpoint best_weights_state_dict.pt \
  --split dev \
  --target-specificity 0.90 \
  --bootstrap-samples 200 \
  --out-dir experiments/eval_dev_01
```

An expert **validation** evaluation, after checking cohort separation and freezing the threshold:

```bash
python -m ep_apt.evaluation.checkpoint_eval \
  --manifest PRIVATE_EXPERT_VALIDATION_MANIFEST.csv \
  --metadata run_metadata.json \
  --checkpoint best_weights_state_dict.pt \
  --split expert_val \
  --locked-threshold experiments/eval_dev_01/threshold_selection.json \
  --bootstrap-samples 200 \
  --out-dir experiments/eval_expert_val_01
```

The real NIH images and manifests must be available separately and locally. This example **does not** supply or recreate private datasets. Do not commit `predictions_PRIVATE.csv`, raw manifests or checkpoints to GitHub. Keep output directories unique and under ignored `experiments/`.

## Interpret with care

- Our first pretrained ViT pilot was trained on 512 images and its checkpoint selected using only **128 deliberately enriched development images**. Its AUPRC is not a clinically valid estimate. Evaluating that same model on the full weak-label development cohort is still developmental and may include some images previously involved in checkpoint selection; it is **not** an independent test.
- Threshold selection and reporting metrics on the same development cohort are optimistic. Patient-bootstrap CIs do not eliminate model-selection, threshold-selection, site, or weak-label biases. A fixed threshold should be applied to a genuinely held-out expert-validation cohort for exploratory external assessment; the expert test remains locked.
- Ties, small numbers of positives and severe class imbalance can cause sensitivity at a fixed empirical specificity to be unstable. Calibration diagnostics are descriptive; they do not constitute calibration fitting.
- A final manuscript study needs prespecified evaluation rules, correctly segregated patient-level cohorts, exact environment and checkpoint hashes, repeated-seed models, high-resolution and matched-latency controls, and a separate locked expert test after all methods are frozen.


## Frozen-threshold preprocessing integrity

Development threshold selection records both the SHA-256 of the exact model
checkpoint and a canonical SHA-256 fingerprint of the input preprocessing
configuration (image resolution, RGB conversion, bicubic/bilinear resize mode,
antialias setting, three-channel normalization, and transform version).
Expert-validation runs must present both matching hashes **before inference**;
otherwise they fail closed. A threshold file created before this safeguard
must be regenerated on development data; do not manually add a hash.
The inference implementation and transform-version constant must be updated
together whenever preprocessing behavior changes.

This check guards against inconsistent declared transformations, not data
leakage through identical images or unexpected dataset modifications. The
separate patient-disjoint dataset audit remains essential.
