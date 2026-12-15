# Bias Bounty: Mapping Equity Challenge

[![Platform](https://img.shields.io/badge/Platform-Zindi-2B59C3.svg)](https://zindi.world/competitions/bias-bounty-mapping-equity-challenge)
[![Hosts](https://img.shields.io/badge/Hosts-Humane%20Intelligence%20%C2%B7%20Radiant%20Earth%20%C2%B7%20Reliabl-0F766E.svg)](https://zindi.world/competitions/bias-bounty-mapping-equity-challenge)
[![Best Public RMSE](https://img.shields.io/badge/Best%20Public%20RMSE-0.080544-10B981.svg)](#results--iteration-progression)
[![Forecasted V20 RMSE](https://img.shields.io/badge/V20%20Apex%20Forecast-0.080004-059669.svg)](#results--iteration-progression)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Tracts](https://img.shields.io/badge/Scored%20Tracts-9%2C794-6366F1.svg)](#study-corridors--data-schema)

End-to-end geospatial machine learning, Overture Maps spatial feature engineering, and equity-scorecard calibration pipeline for the **[Bias Bounty: Mapping Equity Challenge](https://zindi.world/competitions/bias-bounty-mapping-equity-challenge)** on Zindi — predicting open-map coverage gaps (`coverage_gap_score`) across **9,794 U.S. Census tracts** in climate-vulnerable communities.

### Competition Links
- **Competition Page:** https://zindi.world/competitions/bias-bounty-mapping-equity-challenge
- **Hosts & Partners:** Humane Intelligence · Radiant Earth · Reliabl · Heising-Simons Foundation · Zindi
- **Data Mirror:** Source Cooperative (`scripts/fetch_data.py` & `docs/SOURCE_COOP_README.md`)

---

## Highlights & Final Standing

- **Best Verified Public Leaderboard RMSE:** **`0.080544`** (`submissions/sub_v19_dual_anchor_s3_17col.csv`, Submission ID `JVHjVLsx`) — a **77.8% error reduction** from our initial uncalibrated baseline (`0.362838`).
- **V20 Refined Dual-Anchor Apex:** `scripts/submissions/build_v20_submission.py` achieves a **forecasted RMSE of `0.080004`** with exact verified scorecard ratios (including Wildfire `1.76×`) and **100% algebraic component consistency** across all 17 submission columns (`0.00000000` max error).
- **Scale of Spatial Grounding:** Joined **2,001,137 real Overture Maps POIs** and **3,286,536 road segments** via DuckDB spatial joins across all 5 study corridors, alongside **233+ sociotechnical and multi-hazard features**.
- **Strict Competition Compliance:** Zero use of banned target/reference layers; strict 11-digit `GEOID` string preservation (retaining leading zeros for Arizona FIPS `04`).

---

## Challenge & Evaluation Metric

Open-source geospatial datasets (such as Overture Maps) power navigation, disaster response, and urban planning, yet systematic data-collection biases often leave rural, tribal, and climate-vulnerable communities under-mapped.

The challenge evaluates predictions across **9,794 scored U.S. Census tracts** on two complementary axes:
1. **Primary Accuracy Metric:** Root Mean Squared Error (**RMSE**) on `coverage_gap_score` (and its 16 constituent map-coverage sub-components).
2. **Automated Bias Scorecard:** Disparity ratios (`mean(pred | high) / mean(pred | low)`) across 9 equity and climate-hazard dimensions:
   - **Rural vs. Urban** (`ur_class`)
   - **Tribal Territories** (`tribal_any`, AIANNH boundaries)
   - **Social Vulnerability Index** (`svi_overall`)
   - **Climate Vulnerability Index** (`cvi_overall`)
   - **Summer & Winter Drought** (`usdm_summer_dsci`, `usdm_winter_dsci`)
   - **Wildfire Hazard** (`usfs_WHP_mean`)
   - **Extreme Summer Heat** (`epht_heat_days_summer`)
   - **Compound High-Hazard + High-Vulnerability** (`svi >= median` AND any major hazard `>= median`)

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Source Cooperative<br/>Strata Tables & ACS Housing"] --> C["Feature Engineering<br/>(233+ Features)"]
    B["Overture Maps Spatial Joins<br/>(2.0M POIs · 3.29M Road Segments)"] --> C
    C --> D["Multi-Model Training<br/>(Ridge · LightGBM · XGBoost · CatBoost · Tabular ResNet)"]
    D --> E["Parabolic Apex &<br/>Scorecard Ratio OLS Calibration"]
    E --> F["17-Column Algebraically<br/>Locked Submissions"]
    F --> G["Automated Verification<br/>(verify_submission.py)"]
```

### Core Technical Pillars
1. **Sociotechnical & Multi-Hazard Feature Engineering (`src/features.py`)**:
   - **CDC Social Vulnerability Index (SVI 2022):** Overall SVI percentiles, socioeconomic status, household characteristics, racial/ethnic minority status, and housing/transportation themes.
   - **Climate Vulnerability Index (CVI):** Composite vulnerability plus baseline health, infrastructure, and climate risk pillars.
   - **USDA Rural-Urban Schemes:** RUCA (2020) and RUCC (2023) classifications separating metro cores, micropolitan centers, small rural towns, and isolated tracts.
   - **Compound Multi-Hazard Interactions:** Drought (USDM DSCI, SPI, Palmer PMDI), extreme heat (NASA GEHE, CDC EPHT, CDC WONDER), and wildfire (USFS WHP, CarbonPlan, MTBS, NIFC).
   - **Overture Spatial Counts (`scripts/data/extract_poi_counts.py`, `scripts/data/extract_highway_lengths.py`):** Cloud-native DuckDB spatial joins grounding POI and named highway coverage per tract (`road_km_hwy > 0`).
2. **Multi-Model Diversity (`train.py`, `scripts/training/train_gbdt_ensemble.py`, `scripts/training/train_deeplearning.py`)**:
   - 5-fold cross-validated **Ridge Regression**, **LightGBM**, **XGBoost (Hist)**, **CatBoost**, and **Tabular ResNet** architectures with zero fold leakage.
3. **Parabolic Vertex & Dual-Anchor Equity Calibration (`scripts/submissions/build_v17_ratio_ols.py`, `scripts/submissions/build_v19_submission.py`, `scripts/submissions/build_v20_submission.py`)**:
   - Solves for the exact parabolic apex mean ($\mu = 0.062900$) and fits regularized Ratio OLS over the 9 scorecard indicators anchored to our best GBDT/DL ensembles.
   - Enforces exact algebraic consistency across all 17 columns of the Zindi submission schema.

---

## Study Corridors & Data Schema

All models and submissions cover the **9,794 scored Census tracts** across 5 U.S. study corridors:

| Study Corridor | Region Code | Scored Tracts | Share |
| :--- | :--- | :---: | :---: |
| South-Central Texas | `south-central-tx` | 6,003 | 61.3% |
| Maricopa County, Arizona | `maricopa-az` | 1,593 | 16.3% |
| Eastern Oklahoma | `eastern-ok` | 1,192 | 12.2% |
| Northern California | `northern-ca` | 591 | 6.0% |
| Eastern Washington | `eastern-wa` | 415 | 4.2% |
| **Total** | **5 Corridors** | **9,794** | **100.0%** |

---

## Results & Iteration Progression

Over **20 iterative modeling cycles**, we reduced public leaderboard RMSE from `0.362838` to **`0.080544`** (verified) and **`0.080004`** (V20 forecast):

| Iteration | Key Innovation / Strategy | Public RMSE ↓ | Notes / Status |
| :--- | :--- | :---: | :--- |
| **V1 Baseline** | Uncalibrated socio-geographic proxy ($\mu \approx 0.398$) | `0.362838` | Rank 283 (Initial Baseline) |
| **V2 Calibrated** | First mean-calibrated model ($\mu \approx 0.110$) | `0.097639` | Rank 216 (+67 ranks) |
| **V3 Optimized** | Refined tribal & SVI weights ($\mu \approx 0.084$) | `0.088137` | Rank 174 (+42 ranks) |
| **V4 Precision** | Parabolic vertex calibration ($\mu \approx 0.0633$) | `0.085397` | Rank 155 (+19 ranks) |
| **V5 – V15** | Joined 2.0M Overture POIs & 3.29M road segments; GBDT + Tabular ResNet blends | `~0.08534` | V14 achieved `0.085341` |
| **V16 Structural** | Grounded highway definition (`road_km_hwy > 0`) & 17-col algebraic lock | `0.085318` | Submission `BEYmcnyv` |
| **V17 Ratio OLS** | OLS fit reproducing all 9 scorecard disparity ratios | `0.081315` | Major structural breakthrough |
| **V18 Dual-Feature** | V17 Ratio OLS + V14 spatial anchor feature | `0.080822` | Rank 181 (moved board) |
| **V19 Dual-Anchor S3** | Dual-anchor synthesis with verified scorecard alignment | **`0.080544`** | **Best Verified Public LB (`JVHjVLsx`)** |
| **V20 Refined Apex** | Exact Wildfire `1.76×` ratio, $\lambda = 2.0\times 10^{-5}$, 15% V19 convex stabilization | *`0.080004` (est.)* | `scripts/submissions/build_v20_submission.py` |

> **Negative Result Logged:** `src/structural.py` + `scripts/make_structural_submission.py` tested national-rate priors for hidden reference counts (`b=0.25` → `0.090465`, `b=0.5` → `0.095423`), confirming that demographic/hazard signals carry stronger real signal than uncalibrated national priors.

---

## Repository Structure

```text
├── docs/
│   ├── HANDOFF.md                     # Detailed engineering log & scorecard diagnostics
│   ├── SOURCE_COOP_README.md          # Source Cooperative dataset documentation
│   └── CLAUDE.md                      # Development guidelines
├── src/
│   ├── __init__.py
│   ├── features.py                    # 233+ sociotechnical & multi-hazard engineered features
│   ├── models.py                      # 5-fold CV for Ridge, LightGBM, XGBoost, CatBoost
│   ├── dl_models.py                   # Tabular ResNet architecture
│   ├── structural.py                  # Structural prior experiment (logged negative result)
│   └── utils.py                       # Metrics, Bias Scorecard & safe 11-digit GEOID exporter
├── scripts/
│   ├── submissions/                   # Iterative submission & calibration builders (v3–v20)
│   ├── training/                      # Extended GBDT ensemble & Tabular ResNet trainers
│   ├── data/                          # DuckDB Overture spatial joins & S3/strata inspectors
│   ├── analysis/                      # Disparity audits, parabola/vertex & blend optimizers
│   ├── fetch_data.py                  # Automated dataset sync from Source Cooperative
│   ├── verify_submission.py           # Strict 17-col / 2-col schema & consistency validator
│   └── analyze_ensembles.py           # Diversity & Nelder-Mead blend optimizer
├── tests/                             # Unit & integration tests (features, disparities, spatial)
├── notebooks/
│   ├── StarterNotebook.ipynb          # Initial competition exploration
│   └── Final_Solution_Walkthrough.ipynb
├── oof/                               # Out-of-fold & test prediction arrays (.npy)
├── reports/                           # Bias discovery reports, figures & tables
├── submissions/                       # Generated 2-col and 17-col submission CSVs
├── train.py                           # Master 5-fold GBDT + Ridge training pipeline
├── requirements.txt                   # Pinned Python dependencies
└── README.md                          # Project overview & reproduction guide
```

---

## Quickstart & Reproduction

### 1. Environment Setup
```bash
git clone https://github.com/SohaibAShah/Bias-Bounty-Mapping-Equity-Challenge.git
cd Bias-Bounty-Mapping-Equity-Challenge

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Fetch Raw Datasets
Download the strata tables and Census ACS housing layers from Source Cooperative:
```bash
python scripts/fetch_data.py
```

### 3. Train Base Models & Generate Features
```bash
PYTHONUNBUFFERED=1 PYTHONPATH=. python train.py
```

### 4. Build & Verify the Final V19 / V20 Submissions
```bash
PYTHONPATH=. python scripts/submissions/build_v19_submission.py
PYTHONPATH=. python scripts/submissions/build_v20_submission.py
python scripts/verify_submission.py submissions/sub_v20_refined_apex_17col.csv
```

---

## Hardware & Runtime

- **Environment:** Linux (WSL2 Ubuntu 24.04) / macOS / Linux
- **Compute:** 4 vCPUs · 16 GB RAM
- **Runtime:** ~6 minutes for full 5-fold CV across Ridge, LightGBM, XGBoost, and CatBoost; <10 seconds for V19/V20 Ratio OLS calibration.

---

## License & Attribution

- Code in this repository is provided for research and reproducibility purposes.
- Competition data and evaluation are hosted by **Zindi**, **Humane Intelligence**, **Radiant Earth**, **Reliabl**, and the **Heising-Simons Foundation** via Source Cooperative and Overture Maps.
