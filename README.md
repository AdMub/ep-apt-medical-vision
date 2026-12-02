# Evidence-Preserving Adaptive Patch Transformers (EP-APT)

**Research Proposal 3 | Clinically Informed Adaptive Tokenization for Efficient High-Resolution Visual Recognition**

> **Status: research foundation / exploratory code.** No real medical experiment was trained or evaluated as part of this repository release. The included synthetic examples are NOT radiographs and do not establish clinical performance. EP-APT is a proposed hypothesis, NOT an implemented adaptation of the original ICLR 2026 APT architecture.

## Research question
Can learned *diagnostic evidence utility* guide spatial patch allocation better than texture/entropy, improving chest X-ray sensitivity at **matched measured latency and token budget**?

## Scope and data strategy
- **Proposal 3 only**. The selected Proposal 4 (reader-disagreement forecasting / TabICLv2) is a separate project and will have its own repository and manuscript.
- **NIH ChestXray14:** weak-label training; separately accessed expert-adjudicated Four Findings cohorts for development/test (pneumothorax primary).
- **VinDr-CXR:** prospective external analysis *after* PhysioNet authorization. Its restricted data cannot be pushed to GitHub or shared in public Kaggle datasets.
- **FracAtlas:** optional separate transfer study, not presumed to harmonize with NIH lung pathologies.

## Structure
```text
.
├── .github/workflows/ci.yml       # source checks and deterministic tests
├── configs/                       # frozen study and baseline metadata
├── docs/                          # protocol, roadmap, governance, reproducibility, checkpoint
├── examples/fixtures/             # synthetic metadata ONLY
├── manuscript/                    # outline, tables, figures; no invented results
├── references/                    # original papers, licenses and dataset references
├── scripts/                       # Git Bash example and environment preflight
├── src/ep_apt/data/               # NIH manifest, cohort partition, integrity audit
├── src/ep_apt/allocation/         # experimental quadtree budget allocator (NOT APT)
├── src/ep_apt/training/           # fixed-patch timm ViT smoke baseline
├── tests/                         # leakage, annotation and budget invariants
├── experiments/                   # locally ignored run files
├── artifacts/                     # locally ignored weights
├── third_party/                   # optional local upstream APT clone, ignored
├── pyproject.toml                 # installable src-layout package
└── .gitignore                     # sensitive-data exclusion
```

## Git Bash setup (Windows)
Open **Git Bash** and navigate to your Windows Documents folder:

```bash
cd ~/Documents
mkdir -p ep-apt-work
cd ep-apt-work
# Extract downloaded archive contents here, retaining ep-apt-medical-vision/.
cd ep-apt-medical-vision
python --version
py -3.11 -m venv .venv  # If the Windows py launcher is available
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python scripts/preflight.py
python -m pytest -q
```

If `py` is unavailable, use `python -m venv .venv` instead. On Kaggle, install directly without a Windows venv.

### Run reproducible synthetic-only checks
```bash
bash scripts/run_example.sh
```
The above creates only synthetic allocation images and synthetic CSV manifests in ignored folders. It uses **no restricted dataset**, no GPU, and no pretrained model weights.

### Audit actual NIH data (requires your own downloaded metadata and lists)
The NIH original release includes `Data_Entry_2017.csv`, `train_val_list.txt`, and `test_list.txt`. Get them from the official NIH download site. The following command uses *real local files*, not files supplied with this repository:

```bash
epapt-audit \
  --metadata '/c/Users/USER/Documents/datasets/NIH/Data_Entry_2017.csv' \
  --official-train-list '/c/Users/USER/Documents/datasets/NIH/train_val_list.txt' \
  --official-test-list '/c/Users/USER/Documents/datasets/NIH/test_list.txt' \
  --out-dir manifests/nih
```

For expert cohorts, obtain official **Four Findings Expert Labels** (Google application form). Inspect the exact pneumothorax column header, then run the entire command below, replacing the example paths and label column:

```bash
epapt-audit \
  --metadata '/c/Users/USER/Documents/datasets/NIH/Data_Entry_2017.csv' \
  --official-train-list '/c/Users/USER/Documents/datasets/NIH/train_val_list.txt' \
  --official-test-list '/c/Users/USER/Documents/datasets/NIH/test_list.txt' \
  --expert-val '/c/Users/USER/Documents/datasets/NIH/validation_labels.csv' \
  --expert-test '/c/Users/USER/Documents/datasets/NIH/test_labels.csv' \
  --expert-label-column 'EXACT_PNEUMOTHORAX_COLUMN' \
  --images-root '/c/Users/USER/Documents/datasets/NIH' \
  --out-dir manifests/nih
```
 `--images-root` may point to a directory with nested `images_*/images/` subfolders. The audit **fails closed** if selected images are missing, identifiers overlap, labels are not YES/NO, or patients leak across development/expert partitions.

**Note:** If expert cohorts have not been supplied, the tool still prepares a weak-label grouped development split but the resulting report explicitly says no expert test has been verified. No claims of clinical validation are allowed.

### Full synthetic pipeline and miniature ViT smoke test (runs on CPU)

```bash
python scripts/make_synthetic_images.py
epapt-audit \
  --metadata examples/fixtures/nih_synthetic.csv \
  --official-train-list examples/fixtures/train_val_list.txt \
  --official-test-list examples/fixtures/test_list.txt \
  --expert-val examples/fixtures/expert_validation_synthetic.csv \
  --expert-test examples/fixtures/expert_test_synthetic.csv \
  --expert-label-column Pneumothorax \
  --images-root data/synthetic/images \
  --out-dir manifests/synthetic_training
python -m pip install -e '.[train]'
epapt-train --manifest manifests/synthetic_training/manifest.csv \
  --model local_tiny_vit --image-side 64 --epochs 1 --batch-size 4 \
  --out-dir experiments/synthetic_tiny_vit
```

This runs forward/backpropagation and saves a development checkpoint on deliberately meaningless random patterns. **Any AUROC/AUPRC produced by this synthetic experiment has NO medical significance** and must never appear in the research manuscript as a model result.

### Fixed-ViT smoke training (optional GPU setup)
Install the CUDA-compatible PyTorch/torchvision versions appropriate for your machine from https://pytorch.org/get-started/locally/ , then:

```bash
python -m pip install -e '.[train]'
epapt-train --manifest manifests/nih/manifest.csv --epochs 1 --batch-size 8 \
  --model vit_tiny_patch16_224 --out-dir experiments/fixed_vit_smoke
```

Requires a manifest previously generated **with `--images-root`**. This is **224px untrained-initialization software smoke training**, not the planned high-resolution, pretrained, fair manuscript comparison. Never treat it as final NIH expert test evaluation.

## Faithfully reproduce original APT (planned, separate gate)
After confirming source license and pinning an exact commit, use upstream repository **outside version control**:

```bash
git clone https://github.com/rccchoudhury/apt.git third_party/apt
git -C third_party/apt rev-parse HEAD
```

Record its exact SHA, prerequisites, weight provenance, pretrained initialization, patch heuristic, token count, hardware and actual latency before describing the APT baseline as reproduced. Follow their upstream training/evaluation documentation. Their paper's published operator is not the local synthetic quadtree demonstrator.

## Publishing your manuscript repository to GitHub
After checks and team license decision (see `LICENSE-STATUS.md`), review all staged files:

```bash
git init -b main
git add .
git status --short
git commit -m "research: establish EP-APT reproducible foundation"
# Create an empty repo named ep-apt-medical-vision in your GitHub account,
# then set YOUR actual URL (placeholder below is not a verified remote):
git remote add origin https://github.com/YOUR-USERNAME/ep-apt-medical-vision.git
git push -u origin main
```

Never publish synthetic demo outputs as medical study figures. Never commit actual images, restricted labels, DICOMs, raw manifest identifiers, access keys, or CITI certificates. Verify privacy and license requirements before releasing checkpoints or any patient-derived figures.

## Sources and reporting
Read `references/PRIMARY_SOURCES.md`, `docs/RESEARCH_PROTOCOL.md` and `docs/DATA_GOVERNANCE.md` before training. Report with CLAIM 2024. This is research software only, not a medical diagnostic device.
