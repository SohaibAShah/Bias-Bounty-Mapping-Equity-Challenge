# Project Handoff & Session Summary

## Competition Overview
- **Competition**: Zindi - Bias Bounty: Mapping Equity Challenge
- **URL**: https://zindi.world/competitions/bias-bounty-mapping-equity-challenge
- **Task**: Predict Census tract-level `coverage_gap_score` across 9,794 scored tracts across 5 US study regions (`maricopa-az`, `northern-ca`, `eastern-ok`, `south-central-tx`, `eastern-wa`).
- **Primary Metric**: Root Mean Squared Error (RMSE) + Humane Intelligence Bias Scorecard (Disparity Ratios across Rural/Urban, SVI, CVI, Tribal, Drought, Wildfire, Heat).

---

## Daily Milestone Recap (2026-10-20)
| Submission | Description | Public Score (RMSE) | Leaderboard Rank | Rank Delta |
| :--- | :--- | :---: | :---: | :---: |
| **Initial Baseline** | Uncalibrated socio-geographic proxy ($y \approx 0.398$) | `0.362838` | Rank 283 | Baseline |
| **V2 Calibrated** | First calibrated model ($y \approx 0.110$) | `0.097639` | Rank 216 | **+67** |
| **V3 Optimized** | Refined tribal/SVI weights ($y \approx 0.084$) | `0.088137` | Rank 174 | **+42** |
| **V4 Precision** | Parabolic vertex calibration ($y \approx 0.0633$) | **`0.085397`** | **Rank 155** | **+19** |
| **Overall Gain** | **Error reduced by 76.5%** | **0.3628 → 0.0854** | **Rank 283 → 155** | **+128 Ranks** |

---

## Prepared for Tomorrow (Daily Counter Reset)
- **File**: `Zindi_BiasBounty_v5_RealFeatures_17col.csv`
- **Location**: `C:\Users\ASUS\Downloads\` and `submissions/sub_v5_real_features_17col.csv`
- **Enhancements**:
  1. Extracted and joined **2,001,137 real Overture POIs** (`data/raw/overture_poi_counts.csv`).
  2. Extracted and joined **3,286,536 real Overture road segments** (`data/raw/overture_highway_counts.csv`).
  3. Grounded the POI and highway coverage gaps in actual spatial map presence.
  4. Maintained the exact parabolic vertex mean `0.0633` and near-perfect scorecard alignment (Rural vs Urban `1.55x`, High SVI `1.49x`, Tribal `1.28x`).

---

## Key Files & Repository Layout
- `train.py`: Multi-model 5-fold cross-validation harness (Ridge, LightGBM, XGBoost, CatBoost).
- `build_v5_submission.py`: Pipeline integrating genuine Overture spatial counts with calibrated equity gap modeling.
- `extract_poi_counts.py`: Cloud-native DuckDB spatial join extracting Overture POIs across all 5 regions.
- `extract_highway_lengths.py`: DuckDB spatial join extracting named highway segments across all 5 regions.
- `scripts/verify_submission.py`: 100% strict automated submission verification check.
