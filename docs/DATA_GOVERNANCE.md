# Research data and release policy

- Public GitHub: publish **code, synthetic fixtures, aggregate permitted results only**.
- No patient images, DICOM files, annotations with patient identifiers, raw manifests, access tokens, CITI certificates, credentials, personal details, or model weights without license/PHI review.
- `data/`, `manifests/`, `outputs/`, `experiments/`, `artifacts/`, `third_party/` ignored by Git. Keep VinDr separately in a secure authorized storage location, not inside this repository.
- VinDr: restricted-access research use, personal authorization, no shared credentials, no reidentification. Check the official versioned DUA and any cloud-processing restrictions before Kaggle/Colab use.
- NIH: cite original paper, link NIH data download, acknowledge NIH Clinical Center; Google Four Findings reference labels have their own attribution requirements.
- Check research/industry role and associated data-use restrictions. CITI training is not authorization to process identifiable records or claim ethics approval.
- Set repository visibility and dependency license only after team approval; publishing the code is distinct from licensing third-party models.
- Run `git status --short` and inspect every staged file before `git push`; never `git add -f` a dataset.
