# Clinically Informed Adaptive Tokenization for Efficient High-Resolution Visual Recognition

**Status: working draft, no results available.**

## Abstract (structured placeholder)
Background: variable patch sizes can compress subtle signals in low-texture regions. Objective: test clinically motivated patch utility under matched compute. Methods: NIH ChestXray14 weak-label training, prespecified NIH expert validation/test, permitted external VinDr. Results: **not yet collected**. Conclusions: **must be based on observed results**.

## 1 Introduction
- High-resolution chest radiography and subtle clinical findings.
- Fixed-patch costs; published APT; diagnostic utility != image entropy.
- Primary question, hypotheses, non-novel aspects, proposed contribution.

## 2 Related work
- Efficient tokenization, adaptive patches, token pruning, learned downsampling, medical region proposals.
- Dataset label reliability and cross-institution shifts.
- Cite primary work and conduct a systematic up-to-submission novelty search.

## 3 Materials and methods
- Dataset provenance, license, exclusions, NIH official expert cohorts.
- Patient/duplicate grouping, leakage audit, target label mapping.
- Fixed ViT, published APT, EP-APT, matched initialization, allocation budget.
- Training protocol, external evaluation and clinical quality considerations.
- Exact definition of latency, diagnostic sensitivity, subgroup and calibration.

## 4 Results
- Table 1: source counts, patient counts, finding prevalence, groups [NOT MEASURED]
- Table 2: baseline AUC/AUPRC/sensitivity/latency/memory and CIs [NOT MEASURED]
- Table 3: utility ablations / matched budget comparisons [NOT MEASURED]
- Figure 1: allocation method illustration [conceptual, not patient X-rays]
- Figure 2: risk-sensitivity-latency frontier [NOT MEASURED]
- Figure 3: localization coverage vs box size [NOT MEASURED]

## 5 Discussion and limitations
- Evidence-preservation trade-offs; failure cases; risk of overspecialization.
- Weak image-level labels, shift, anatomical calibration, quality confounders.
- No clinical validation for deployment in Nigerian health facilities.

## 6 Data availability / code / COI / ethics / authorship
- Link public repo when actually published; no DUA-protected redistribution.
