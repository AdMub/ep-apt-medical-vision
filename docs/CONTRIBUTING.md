# Contributing to EP-APT research software

This repository is currently maintained as a *pre-publication research project*. Open contribution rights depend on a pending repository license decision.

- Open an issue with a reproducible problem statement and references.
- Contribute on a short-lived branch: `git switch -c feat/<short-description>`.
- Keep model code in `src/ep_apt`, experimental configs in `configs`, unit tests in `tests`, and source methodology in `docs`.
- Add/modify tests whenever changing cohort partitioning, label parsing, token budgeting, or evaluation logic.
- Before requesting review: `python -m pytest -q`, `ruff check src scripts tests`, and `git diff --check`.
- Never upload patient images, DICOM, proprietary datasets, real patient identifiers, API tokens, credentials, or unapproved pretrained weights.
- Research results must report exact data/version/seed/hardware, be independently reproducible, and may not be selectively chosen to imply clinical readiness.
- Respect authorship and competing-interest disclosures. Approval of a pull request does not establish coauthorship.
