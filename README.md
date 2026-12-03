# Cleaver v3.0 — Peptide Proteolytic Half-Life, Cleavage & ADMET Prediction Suite

![Version](https://img.shields.io/badge/version-3.0.0-blue)
![Python](https://img.shields.io/badge/python-3.9%2B-3776AB)
![License](https://img.shields.io/badge/license-MIT-green)
![OECD QSAR](https://img.shields.io/badge/OECD%20QSAR-Principles%203%20%26%204-0D9488)
![Tests](https://img.shields.io/badge/pytest-39%2F39%20passing-brightgreen)

**Cleaver** is an open-source, OECD QSAR-compliant machine-learning platform for predicting **peptide proteolytic half-life ($t_{1/2}$)**, **bond-resolved enzymatic cleavage vulnerability**, **SHAP local feature attributions**, **pharmacokinetic ADMET properties**, and **explicit Applicability Domain (AD)** across physiological media (*Human Plasma*, *Human Serum*, *Mammalian Plasma*, *Mammalian Serum*, *Whole Blood*, and *Simulated Intestinal Fluid [SIF]*).

It ships with a **pre-trained, leak-free `SVR-RBF` default core model** (`data/cleaver_model.joblib`), a **command-line interface (`cleaver`)**, a **Python API**, and an interactive **Flask Web UI + REST API (`cleaver-web`)**.

---

## Visual Overview

### Example Output: Bond-Resolved Cleavage Map, SHAP Attribution & OECD Applicability Domain
![Melittin Cleaver v3.0 Explanation](plots/melittin_cleaver_explanation.png)

---

## Core Capabilities

1. **Leak-Free Core ML Architecture (`SVR-RBF` Default Core + GBDT Suite)**:
   - Trained on **721 curated PEPlife** peptide–compartment half-life records represented by **149 engineered physicochemical, structural, ExPASy PeptideCutter, and MEROPS cleavage descriptors** (275 sequence clusters at 80% identity).
   - Strictly homology-grouped outer train/test split (**574 train / 147 unseen test**, **zero cluster or sequence overlap**).
   - Default **`SVR-RBF` (Full 149-feature kernel pipeline)** — ranked **#1 (`[a]`)** across 15 models in 100× 90% bootstrapped external evaluation on both RMSE (`0.770 [a]`) and $R^2$ (`0.931 [a]`) — with optional `XGBoost`, `LightGBM`, `CatBoost`, and OOF-stacked ensemble strategies, calibrated with out-of-fold **95% conformal prediction intervals**.
2. **Integrated ExPASy PeptideCutter (38 Rules) + MEROPS Protease Profiling (8 Proteases)**:
   - Exact implementation of all **38 ExPASy PeptideCutter** enzymatic and chemical cleavage rules alongside **8 physiological MEROPS protease PWM/SASA-weighted vulnerability models** (*Trypsin, Chymotrypsin, Pepsin, Elastase, DPP-IV, Carboxypeptidase A, Neprilysin, Kallikrein*), including optional 3D PDB solvent-accessible surface area (RSA) weighting.
   - Generates a publication-grade **3-panel visual Cleavage-Site + SHAP + OECD AD diagram** via `--plot` (CLI) or automatically in the Web UI / REST API.
3. **SHAP Local Explainability**:
   - Exact `shap.KernelExplainer` attributions quantifying how physicochemical, cleavage, modification, and compartment descriptors increase or decrease predicted $\log_{10}(t_{1/2})$.
4. **Explicit OECD Principle 3 Domain of Applicability**:
   - Tri-layer quantitative verdict (**INSIDE / OUTSIDE** + exact distance ratios): Williams Leverage ($h / h^*$), PCA Mahalanobis distance ($D / D_{95}$ and $D_{99}$), $k$-NN latent distance, and physicochemical bounding-box checks.
5. **Comprehensive Peptide ADMET & Rational Stabilization Engine**:
   - Computes MW, TPSA, HBD/HBA, bRo5 flags, pH 7.4/6.5 net charge, pI, GRAVY, Eisenberg hydrophobic moment ($\mu_H$), Boman index, Biopython instability, hemolytic risk index, renal clearance class, and simulates rational stabilization strategies (N-acetylation, C-amidation, dual capping, backbone cyclization, D-amino-acid inversion).

---

## Leak-Free OECD Validation & 15-Model Benchmark

### OECD Principle 4 Validation Summary (Zero Sequence/Cluster Leakage)

| Validation Protocol | $N$ | $R^2$ | Lin's CCC | RMSE ($\log_{10}$ s) | MAE ($\log_{10}$ s) | Fold Error | Conformal $\text{PICP}_{95}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **External Hold-Out (All Unseen Clusters)** | 147 | **0.9307** | **0.9616** | **0.7699** | 0.6113 | 4.09× | **99.3%** |
| **External Hold-Out — Inside OECD AD (93.9%)** | 138 | **0.9407** | **0.9674** | **0.7145** | **0.5769** | **3.78×** | — |
| **External Hold-Out — Out-of-Domain (6.1%)** | 9 | 0.4892 | 0.6501 | 1.3612 | 1.1385 | 13.76× | — |
| **Homology-Grouped Nested 5×5 CV (80% CD-HIT)** | 574 | **0.8695** | **0.9249** | 0.9503 | 0.6835 | 4.83× | **95.8%** |
| **Strict 40% Identity GroupKFold Sensitivity** | 721 | **0.9069** | **0.9479** | 0.8227 | 0.5899 | 3.89× | **96.8%** |
| **Non-Grouped Random 5-Fold CV (Ref. Only)** | 721 | 0.9491 | 0.9735 | 0.6115 | 0.4614 | 2.89× | 96.4% |
| **Bootstrapped Grouped Y-Randomization (100× 90%)** | 574 | **0.869 ± 0.003 (`a`)** vs **-0.197 ± 0.050 (`b`)** | — | — | — | — | **$cR^2_p = 0.898$ (PASS, $p = 2.5 \times 10^{-34}$)** |

![Cleaver v3.0 OECD Model Validation](plots/cleaver_model_validation.png)

### 15-Model Head-to-Head Benchmark (100× 90% External Bootstraps + Kruskal–Wallis/Dunn Holm CLD)

| Model | Category | External $R^2$ | Bootstrap $R^2$ CLD | External RMSE | Bootstrap RMSE CLD | Fold Error |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cleaver v3.0 (SVR-RBF)** | **Default Core** | **0.9307** | **`a`** | **0.7699** | **`a`** | 4.09× |
| **Stacked (SVR+GBDT)** | Core Basis | 0.9250 | `ab` | 0.8009 | `ab` | 3.77× |
| **LightGBM (Full)** | Core Basis | 0.9157 | `bc` | 0.8492 | `bc` | 3.97× |
| **XGBoost (Full)** | Core Basis | 0.9134 | `cd` | 0.8608 | `cd` | 3.96× |
| **PlifePred-like SVR** | Webserver Re-impl. | 0.9078 | `cde` | 0.8882 | `cde` | 4.49× |
| **CatBoost (Full)** | Core Basis | 0.8760 | `gh` | 1.0303 | `gh` | 4.50× |
| **HLP-like SVM** | Webserver Re-impl. | 0.8453 | `hi` | 1.1510 | `hi` | 8.83× |
| **ExPASy PeptideCutter** | Webserver Baseline | 0.8223 | `ij` | 1.2337 | `ij` | 6.81× |
| **Biopython ProtParam** | CLI Baseline | 0.8017 | `jk` | 1.3033 | `jk` | 6.34× |
| **PROSPER/MEROPS-PWM** | Tool Baseline | 0.7712 | `kl` | 1.3999 | `kl` | 7.25× |

![Cleaver v3.0 15-Model Bootstrap Benchmark](plots/cleaver_benchmark_comparison.png)

---

## Installation

```bash
git clone git@github.com:omixlab/sample-cleaver.git
cd sample-cleaver
pip install -e .
```

The pre-trained v3.0 `SVR-RBF` model (`data/cleaver_model.joblib`) is bundled directly in the repository and packaged via `pyproject.toml`, so predictions work immediately after installation without retraining.

---

## Quick Start

### 1. Command-Line Interface (`cleaver`)

```bash
# Single peptide prediction with SHAP & 300 DPI Cleavage+SHAP+AD diagram
cleaver predict \
    --sequence "GIGAVLKVLTTGLPALISWIKRKRQQ" \
    --pdb data/structures/melittin.pdb --chain A \
    --environment "Human Plasma" \
    --outdir ./results --plot

# Batch prediction from FASTA
cleaver predict --fasta peptides.fasta --environment "Human Plasma" --outdir ./batch_out

# Standalone ExPASy PeptideCutter digestion (all 38 enzymes/chemicals)
cleaver cut --sequence "GIGAVLKVLTTGLPALISWIKRKRQQ"

# Full reproduction: retrain SVR-RBF core, OECD validation, 100x Y-rand & 15-model benchmark
OMP_NUM_THREADS=4 cleaver train --with-eval --with-benchmark --yrand 100
```

### 2. Interactive Web UI & REST API (`cleaver-web`)

```bash
cleaver-web --host 0.0.0.0 --port 5000
# or: cleaver serve --port 5000
```

- **Web Interface**: Open `http://localhost:5000/` for interactive multi-peptide input, compartmental half-life predictions, explicit OECD Applicability Domain banners, live base64 Cleavage+SHAP+AD diagrams, and CSV/Excel exports.
- **REST API Endpoints**:
  - `GET /api/health` — service & model readiness check
  - `GET /api/model-info` — schema version (`3.0.0`), SVR-RBF deployment metadata, OECD validation & benchmark reports
  - `POST /api/predict` — JSON payload `{"sequence": "GIGAVLKVLTTGLPALISWIKRKRQQ", "environment": "Human Plasma"}` (also supports `text` multi-FASTA or multipart file upload)
  - `POST /api/peptidecutter` — JSON payload `{"sequence": "GIGAVLKVLTTGLPALISWIKRKRQQ"}`

### 3. Python API

```python
from cleaver.deployment.predictor import CleaverPredictor

predictor = CleaverPredictor.from_file()  # loads bundled v3.0 SVR-RBF model
report = predictor.predict(
    seq="GIGAVLKVLTTGLPALISWIKRKRQQ",
    pdb_path="data/structures/melittin.pdb",
    chain_id="A",
    primary_environment="Human Plasma",
    include_shap=True,
    plot_path="melittin_explanation.png",
)
print(report["display_value"], report["applicability_domain"]["decision"])
```

---

## Repository Structure

```text
sample-cleaver/
├── cli.py                   # CLI entry point (`cleaver`)
├── web.py                   # Flask Web UI & REST API (`cleaver-web`)
├── descriptors/             # Sequence, 3D structure/RSA, ExPASy PeptideCutter, MEROPS, ADMET
├── preprocessing/           # PEPlife curation, 149-feature extraction, 80%/40% homology splits
├── training/                # SVR-RBF, XGBoost, LightGBM, CatBoost, conformal calibration, trainer
├── evaluation/              # OECD validation, 100x bootstrap CLD benchmark, SHAP, plotting
├── deployment/              # Versioned bundle loader & production inference engine
├── models/                  # Tri-layer OECD Principle 3 Applicability Domain model
├── templates/index.html     # Interactive Web UI
├── data/                    # Pre-trained cleaver_model.joblib, curated PEPlife, validation & benchmark tables
├── plots/                   # 300 DPI validation, 15-model benchmark, and example explanation figures
├── scripts/                 # End-to-end reproduction (`reproduce_all.sh`) & web launch scripts
└── tests/                   # 39 unit & integration tests (`pytest`)
```

---

## Reproduction & Testing

```bash
# Run full test suite (39 tests)
pytest tests/ -v

# Reproduce training, OECD validation, benchmark, Melittin demo, and tests
bash scripts/reproduce_all.sh
```

---

## License

Released under the [MIT License](LICENSE).
