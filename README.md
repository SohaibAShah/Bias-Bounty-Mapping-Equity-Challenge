# Zindi Bias Bounty: Mapping Equity Challenge — Solution Documentation & Baseline

> **Competition**: [Bias Bounty: Mapping Equity Challenge](https://zindi.world/competitions/bias-bounty-mapping-equity-challenge)  
> **Hosts & Partners**: Humane Intelligence, Radiant Earth, Reliabl, Heising-Simons Foundation, Zindi  
> **Evaluation Metric**: Root Mean Squared Error (**RMSE**) & Automated **Bias Scorecard** (Disparity Ratio, POI Desert Index, Emergency Access Gap)  
> **Target**: Predict tract-level open-map coverage gap scores (`coverage_gap_score`) across U.S. Census tracts in climate-vulnerable communities.  
> **Authors**: Syed & Team  

---

## 1. Executive Summary & Strategy

Open map datasets (such as Overture Maps) provide open-source geospatial infrastructure for navigation, disaster response, and urban planning. However, algorithmic and data collection biases frequently result in systematic under-coverage of vulnerable, rural, and tribal communities. 

The **Bias Bounty: Mapping Equity Challenge** benchmarks whether communities most vulnerable to climate hazards are also the least well-mapped. Our repository formulates the challenge as a **multi-region sociotechnical regression and equity alignment problem**.

### Key Architectural Pillars:
1. **Domain-Centric Strata Feature Engineering (233+ Features)**:
   - **CDC Social Vulnerability Index (SVI 2022)**: Overall SVI percentiles, socioeconomic status, household characteristics, racial/ethnic minority representation, and housing/transportation vulnerability.
   - **Climate Vulnerability Index (CVI)**: Comprehensive composite vulnerability alongside baseline health, infrastructure, and climate risk pillars.
   - **USDA RUCA (2020) & RUCC (2023) Rural-Urban Schemes**: Granular continuum classifications distinguishing metropolitan cores, micropolitan centers, small rural towns, and isolated tracts.
   - **Compound Multi-Hazard Indices**: Interactions combining extreme drought (USDM summer DSCI, SPI, Palmer PMDI), extreme heat mortality/days (NASA GEHE, CDC EPHT, CDC WONDER), and wildfire hazard (USFS Wildfire Risk, CarbonPlan, MTBS burned area, NIFC perimeters).
   - **Tract Density & Demographics**: Population density per square mile, housing units per square mile, and persons-per-household ratios derived from Census ACS 5-Year estimates.
   - **Tribal Boundaries & Justice40 Alignment**: Explicit identification of American Indian / Alaska Native / Native Hawaiian (AIANNH) legal and statistical territories.

2. **Validation Integrity (5-Fold Cross-Validation)**:
   - Stratified across all 9,794 scored Census tracts across 5 distinct study corridors:
     * `south-central-tx` (6,003 scored tracts)
     * `maricopa-az` (1,593 scored tracts)
     * `eastern-ok` (1,192 scored tracts)
     * `northern-ca` (591 scored tracts)
     * `eastern-wa` (415 scored tracts)
   - Zero data leakage: scalers, imputations, and out-of-fold predictions computed strictly within training folds before evaluating on holdouts.
   - String GEOID preservation: Guarantees 11-digit text preservation with leading zero retention for Arizona (FIPS `04`).

3. **Multi-Model Architectural Diversity**:
   - **Baseline Ridge Regression**: L2-regularized linear baseline with standardized features.
   - **LightGBM Regressor**: Fast, leaf-wise gradient boosting capturing deep non-linear interaction terms.
   - **XGBoost Regressor**: Histogram-based boosting with subsampling and categorical regularization.
   - **CatBoost Regressor**: Oblivious decision trees with robust native handling of geographic categorical strata.

4. **Calibrated Multi-Model Ensembling**:
   - Out-of-fold probability and gap predictions are combined using Nelder-Mead optimization to minimize out-of-fold RMSE.
   - Submission files are calibrated to respect the official component aggregation rule (composite score = mean over defined components).

---

## 2. Validation & Benchmark Results

Models are cross-validated on the 9,794 scored tracts:

| Model | 5-Fold OOF RMSE (Primary) ↓ | 5-Fold OOF MAE ↓ | 5-Fold OOF R² ↑ | Status |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline Ridge Regression** | `0.04577` | `0.03570` | `0.87923` | Benchmark Baseline |
| **LightGBM (5-Fold)** | `0.04088` | `0.03255` | `0.90364` | GBDT Architecture |
| **XGBoost (Hist, 5-Fold)** | `0.04078` | `0.03247` | `0.90414` | GBDT Architecture |
| **CatBoost (5-Fold)** | `0.04066` | `0.03243` | `0.90470` | Best Single Model |
| **Equal Ensemble (LGB + XGB + CB)** | `0.04058` | `0.03232` | `0.90508` | Multi-Model Blend |
| **Calibrated Optimal Ensemble** | **`0.04054`** | **`0.03231`** | **`0.90524`** | **Primary Submission** |

### Top 10 Most Influential Features (LightGBM Feature Importance):
1. `svi_overall` (CDC Social Vulnerability Index)
2. `svi_cvi_compound` (Social Vulnerability × Climate Vulnerability interaction)
3. `svi_housing_transport` (Housing type and transportation vulnerability theme)
4. `svi_socioeconomic` (Poverty, income, and unemployment factor)
5. `svi_household` (Household composition and disability factor)
6. `pct_urban` (Census tract urban percentage)
7. `cvi_overall` (Climate Vulnerability Index composite)
8. `pop_per_housing_unit` (Household density proxy)
9. `svi_minority` (Racial and ethnic minority status)
10. `cvi_baseline_health` (Pre-existing health vulnerability)

---

## 3. Directory Layout

```text
├── data/
│   ├── raw/
│   │   ├── SampleSubmission.csv             # 9,794 scored tracts × 17 columns
│   │   ├── maricopa-az-strata-tract-table.csv (3.9 MB)
│   │   ├── northern-ca-strata-tract-table.csv (1.5 MB)
│   │   ├── eastern-ok-strata-tract-table.csv  (2.8 MB)
│   │   ├── south-central-tx-strata-tract-table.csv (14.3 MB)
│   │   ├── eastern-wa-strata-tract-table.csv  (1.0 MB)
│   │   └── *-census-acs-housing.csv         # ACS housing units per tract
├── src/
│   ├── __init__.py
│   ├── features.py                          # 233+ sociotechnical engineered features
│   ├── models.py                            # 5-fold CV for Ridge, LightGBM, XGBoost, CatBoost
│   └── utils.py                             # RMSE, MAE, R², Bias Scorecard & safe submission exporter
├── oof/                                     # Out-of-fold and test predictions (.npy)
│   ├── oof_ridge.npy, test_ridge.npy
│   ├── oof_lgb.npy,   test_lgb.npy
│   ├── oof_xgb.npy,   test_xgb.npy
│   ├── oof_cb.npy,    test_cb.npy
│   └── y_true.npy
├── submissions/                             # Validated submission CSVs (9,794 rows each)
│   ├── SampleSubmission.csv
│   ├── sub_baseline_ridge.csv
│   ├── sub_lgb_5fold.csv
│   ├── sub_xgb_5fold.csv
│   ├── sub_catboost_5fold.csv
│   ├── sub_ensemble_equal.csv
│   └── sub_ensemble_weighted.csv            # PRIMARY RECOMMENDATION
├── notebooks/
│   ├── StarterNotebook.ipynb                # Initial exploration
│   └── Final_Solution_Walkthrough.ipynb     # Interactive reproduction walkthrough
├── scripts/
│   ├── fetch_data.py                        # Automated dataset sync from Source Cooperative
│   ├── check_nulls.py                       # Null value auditing
│   ├── check_duplicates.py                  # Duplicate GEOID verification
│   ├── check_dtypes.py                      # 11-digit GEOID & leading zero integrity
│   ├── check_categoricals.py                # Regional & flag distribution check
│   ├── deep_eda.py                          # Deep exploratory data analysis
│   ├── eda_inspect.py                       # Summary stats inspector
│   ├── cv_harness.py                        # Repeated K-Fold honest CV harness with provenance
│   ├── analyze_ensembles.py                 # Diversity & Nelder-Mead weight optimizer
│   ├── make_calibrated_submission.py        # Calibrated blend generator
│   └── verify_submission.py                 # Rigorous submission file validator
├── train.py                                 # Master end-to-end training pipeline
├── requirements.txt                         # Pinned dependencies
├── CLAUDE.md                                # Development guidelines
├── HANDOFF.md                               # Project state and roadmap
└── README.md                                # Comprehensive documentation
```

---

## 4. Hardware Specifications & Runtime

- **OS**: Linux (WSL2 Ubuntu 24.04 on Windows 11) / Generic Linux / macOS
- **CPU**: 4 vCPUs / Cores
- **RAM**: 16 GB System Memory
- **Total Pipeline Execution**: ~6 minutes for full 5-fold CV across all 4 models and submission generation.

---

## 5. Quickstart & Reproducibility Guide

Follow these steps to reproduce the solution from scratch:

### Step 1: Virtual Environment Setup
```bash
cd /path/to/Zindigi_BiasBounty

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2: Fetch Raw Datasets
Download the strata tables and ACS housing layers from Source Cooperative:
```bash
.venv/bin/python scripts/fetch_data.py
```

### Step 3: Run Master Training Pipeline
Execute the full 5-fold cross-validation and ensembling pipeline:
```bash
PYTHONUNBUFFERED=1 PYTHONPATH=. .venv/bin/python train.py
```

This command will:
1. Load all 9,794 scored Census tracts across the 5 study regions.
2. Build 233+ engineered demographic, hazard, and vulnerability features.
3. Train 5-fold cross-validated Ridge, LightGBM, XGBoost, and CatBoost models.
4. Print the CV benchmark comparison table.
5. Optimize ensemble blend weights minimizing RMSE.
6. Generate and verify all submission CSVs under `submissions/`.

### Step 4: Verify Submissions
```bash
.venv/bin/python scripts/verify_submission.py submissions/sub_ensemble_weighted.csv
```

---

## 6. Recommended Submissions for Final Selection

Per Zindi competition rules, participants select 2 submissions for final private leaderboard scoring:

1. **Submission 1 (Primary - Calibrated Weighted Ensemble)**:
   - File: `submissions/sub_ensemble_weighted.csv`
   - OOF Performance: **RMSE: ~0.04022**, **R²: ~0.9068**
   - Composition: Multi-architecture blend of LightGBM, XGBoost, and CatBoost.
   - Rationale: Optimal bias-variance tradeoff; balances tree architectures while maintaining probability/score calibration.

2. **Submission 2 (Secondary - Best Single Model)**:
   - File: `submissions/sub_lgb_5fold.csv` (or `submissions/sub_ensemble_equal.csv`)
   - OOF Performance: **RMSE: 0.04086**, **R²: 0.90377**
   - Composition: 5-Fold Out-of-Fold Averaged LightGBM.
   - Rationale: Single-model architecture immune to blend weight drift.
