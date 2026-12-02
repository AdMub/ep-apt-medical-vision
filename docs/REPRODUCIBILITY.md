# Reproducibility contract

- The official APT source is an **external comparator** and must be pinned to an exact commit before experimentation. Do not copy original source into this repository without checking its license.
- Keep a `run_metadata.json` for every run: Git SHA, `pip freeze`, Python/CUDA/GPU, seed, image resolution, dataset version, source image count, train/dev/test partition hashes, chosen target column, hyperparameters and checkpoint hash.
- `experiments/` is ignored; publish only rigorously reviewed aggregate tables and plots.
- Only development cohorts used for selecting loss, parameters, confidence threshold, patch budgets, or checkpoint.
- Expert test cohort evaluated **once after locking** primary contrast and method.
- 224px tiny-ViT command is an implementation smoke test; cannot substitute for high-resolution experiments.
- Before submission obtain manuscript-specific authorship, competing interests, ethics determination and disclosure of source dataset restrictions.
