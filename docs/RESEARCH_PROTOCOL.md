# Proposal 3: scientific research protocol (prospective)

**Working title:** Clinically Informed Adaptive Tokenization for Efficient High-Resolution Visual Recognition.
**Working system name:** Evidence-Preserving APT (EP-APT). **Status:** hypothesis only; no claims of trained/validated model.

## Primary scientific question
Under matched measured latency and token budgets, can training-derived diagnostic-utility maps preserve sensitivity to subtle radiographic signs better than texture/entropy-driven adaptive patching?

## Research hypotheses (unverified)
- H1: texture-driven patch allocation may miss diagnostically important low-texture evidence.
- H2: a learned evidence-aware allocation policy improves the sensitivity–latency frontier versus fixed ViT and *published* APT under identical source data and training controls.
- H3: improvement persists under compatible external source or task testing.
- H4: score shuffling, weak-label removal, and quality perturbation reduce the effect if the proposed mechanism matters.

## Dataset decisions
- Primary public source: NIH ChestXray14, original PNGs and Data_Entry_2017.csv. The original labels are report-derived and noisy.
- Expert reference: NIH Four Findings (pneumothorax primary), **2,412 expert validation** and **1,962 expert test** image IDs; obtain through Google's official form. Strictly preserve these partitions.
- External: VinDr-CXR, only after each researcher obtains PhysioNet credentialing and signs the DUA. Spatial box labels are not complete pixel masks.
- Optional FracAtlas fracture task is a separate secondary transfer analysis *if prespecified*, not the chest-study primary endpoint.

## Label protocol
- NIH training target: 1 iff `Pneumothorax` explicitly appears in `Finding Labels`, else 0. This is weak report-derived supervision, not expert ground truth.
- NIH expert validation/test targets: require **explicitly configured column**, accepting only YES/NO. Do not infer its name from near-matching strings. HEDGE is not silently mapped.
- All non-target findings remain eligible as true task-negative labels only under the source's definition; report possible label noise.
- No test-box annotations, expert test votes, or adjudication outcomes enter the train-time policy.

## Partition rules
- Explicit expert validation and expert test image IDs must not overlap.
- Remove ALL patients appearing in either expert cohort from weak-label training/development, even if other patient images are not expert-labeled.
- Any expert validation/test patient overlap is a hard error; do not claim independence otherwise.
- Split remaining weak-label patients into train/dev using frozen seed and grouped split; do not random-split by image.
- External VinDr official test remains locked and is not a substitute for initial validation.
- Original NIH official test list and original expert lists may require reconciling; record provenance and every exclusion.

## Baselines and methods (no results)
1. Fixed-patch ViT with fair pretrained initialization, native and downsampled resolution controls.
2. Published APT (must run exact upstream implementation; record commit, patch selector, weights and config).
3. Random-token and entropy/texture policy controls with equal effective budgets.
4. Proposed learned clinical-utility allocator with no lesion annotation available at test time.

A **research-only quadtree patch-budget module** is included for algorithmic and software validation. It is NOT the published APT, not a trained EP-APT, and does not establish performance.

## Intended mathematical mechanism
For pilot feature map H(x), predict region utility s_j; choose allocation a_j to optimize evidence loss under budget: `sum_j token_cost(a_j) <= B`. Feature model sees only its own predictions at inference. Training-only weak region supervision is not accepted as a perfect lesion boundary.

## Confirmatory plan
- Freeze three token budgets and a single primary comparison after pilot; measure latency on a **specified GPU** with warm-up, synchronization and batch size one.
- Report sensitivity at prespecified specificity (threshold tuned on development only); AUROC, AUPRC, ECE/Brier, bootstrap CIs grouped by patient where possible, seeds, mean/p95 latency, peak GPU RAM.
- Report both number of tokens and *actual wall-clock latency*; fewer patches do not ensure faster execution.
- Subgroups: AP/PA view, quality/resolution, class prevalence, small annotated lesion regions where boxes exist; monitor low event counts.
- Leakage controls: hash duplicates, grouped partitions, no forbidden expert/test use, pretrained-data audit.

## Stop criterion
If proposed allocation does not outperform published APT at matched token **and** measured latency under prespecified endpoint, do not claim efficiency advantage. Document a negative result honestly.

## Ethics and claims
Research only. No clinical or Nigerian-hospital validation. Permission to publish code does not grant permission to redistribute restricted images or make commercial use of VinDr. CITI training is not institutional IRB determination.

## Publication artifacts
Exact environment lock from final runs, Git revision, upstream APT SHA, manifests with hashes (non-public if contain sensitive identifiers), methods, quantitative tables, model card, trained checkpoints subject to license review, independent test protocol, CLAIM 2024 checklist, negative results, authorship/COI declarations.
