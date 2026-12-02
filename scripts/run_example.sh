#!/usr/bin/env bash
set -euo pipefail
# Run from repository root. Synthetic files only; no actual clinical data.
python -m pip install -e '.[dev]'
python scripts/preflight.py
python -m pytest -q
epapt-demo --out outputs/synthetic_allocation.png --max-tokens 64
epapt-audit \
  --metadata examples/fixtures/nih_synthetic.csv \
  --official-train-list examples/fixtures/train_val_list.txt \
  --official-test-list examples/fixtures/test_list.txt \
  --expert-val examples/fixtures/expert_validation_synthetic.csv \
  --expert-test examples/fixtures/expert_test_synthetic.csv \
  --expert-label-column Pneumothorax \
  --out-dir manifests/synthetic_demo
