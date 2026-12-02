# Phase 1 checkpoint — 2 December 2026

## Completed in this checkpoint
- Created independent installable research repository with `src/` layout and GitHub CI workflow.
- Added prospective EP-APT research protocol, data-governance rules and manuscript shell.
- Implemented NIH metadata loader, source image-ID verification against official NIH lists, patient-grouped train/dev split, expert validation/test image/patient exclusion and expert YES/NO label parsing.
- Implemented **experimental quadtree budget allocator**, with exact coverage and budget tests. This is NOT published APT and is NOT the final EP-APT model.
- Implemented a 64px miniature fixed-patch Transformer and a timm fixed-ViT trainer entry point. The former only demonstrates a runnable learning pipeline; 224px timm training is unexecuted here.
- Created synthetic NIH-like metadata, expert labels and random non-medical PNG generator. None of the fixture IDs or images are patient data.
- Executed synthetic end-to-end workflow: generated images; audited grouped split; ran miniature model one epoch; wrote ignored checkpoint and local run metadata.
- Executed **15 unit tests successfully**, including gradient propagation and leakage checks.
- Verified Python compilation and example CLI entry points.

## Environment used for these checks
- Local sandbox: Python 3.13, CPU PyTorch; no CUDA GPU available for this checkpoint.
- No real NIH or VinDr images were processed.
- The official APT implementation was **not cloned, installed, reproduced or benchmarked**.
- The proposed EP-APT learned policy has **not** been trained or evaluated.
- No claim of image classification quality, manuscript novelty, or publication acceptance is made.

## Planned immediate next research checkpoint (not yet complete)
1. Download NIH original image metadata and official lists from NIH, with required attribution.
2. Obtain NIH Four Findings Expert Labels through Google's official form, inspect exact column names and class totals.
3. Run NIH audit against actual dataset; resolve missing files, original official split provenance, near-duplicate and patient overlap issues.
4. Clone official APT under `third_party/apt`, record exact SHA, inspect requirements/source license, reproduce published baseline on agreed hardware.
5. Predefine clinical targets, feasible high-resolution variants and 3 token budgets after verifying actual original pixel sizes and hardware capacity.
6. Record an ethics determination and VinDr-CXR authorized use before external evaluation.

## Caveat
The existence of a test suite does not mean a paper is validated. For this work, software readiness and scientific validity are separate milestones.
