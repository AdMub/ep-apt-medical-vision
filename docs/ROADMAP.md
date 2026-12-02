# GitHub issues / Jira-ready roadmap

## G0: governance
- [ ] Confirm NIH terms, NIH expert-label attribution and permission to use VinDr under research DUA.
- [ ] Obtain local institution ethics/IRB determination as required.
- [ ] Decide release policy, coauthor responsibilities, COI and authorship plan.
## G1: data verification
- [x] Create partition-aware NIH manifest pipeline and synthetic tests.
- [ ] Run against actual NIH images and metadata; audit missing and duplicate scans.
- [ ] Access expert label files and inspect exact columns/label definitions.
- [ ] Freeze and hash patient-disjoint partitions; perform source duplication checks.
## G2: reproducible baseline
- [x] Provide installable `src/` package with fixed-patch timm ViT training entry point.
- [x] Include synthetic patch-allocation demonstrator with budget tests (not APT).
- [ ] Run fixed ViT training on NIH **real** images and capture benchmark logs.
- [ ] Clone official ICLR2026 APT, review license, pin SHA, reproduce baseline under matched configs.
## G3: novelty pilot
- [ ] Measure APT patch choices vs expert regions, image quality and missing features.
- [ ] Implement learned evidence utility module; prove ablation over texture baselines.
## G4: preregistration/lock
- [ ] Freeze outcome, token budgets, specificity target, seeds, exclusions and comparisons.
## G5: analysis
- [ ] Conduct locked NIH expert test once, external VinDr testing only if authorized.
## G6: manuscript
- [ ] Fill Methods and Results with observed, cited experiments only; CLAIM checklist.
