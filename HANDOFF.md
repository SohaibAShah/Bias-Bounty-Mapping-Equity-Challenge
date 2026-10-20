# HANDOFF - Zindi Bias Bounty: Mapping Equity Challenge

Last updated 2026-10-20. Read this, then `scripts/cv_harness.py` and `runs/*/record.json`.

## Goal
Zindi challenge: predict open-map data coverage gap scores (`coverage_gap_score`) across U.S. Census tracts to audit algorithmic bias and representation disparities in open mapping (Overture Maps) across climate-vulnerable communities.
- **Scope**: 9,794 scored tracts across 5 regions:
  * `maricopa-az`: 1,593 tracts (Heat + drought corridor)
  * `northern-ca`: 591 tracts (Wildfire corridor)
  * `eastern-ok`: 1,192 tracts (Tribal territories, drought + heat)
  * `south-central-tx`: 6,003 scored tracts (Heat + drought; 7 zero-reference water tracts dropped)
  * `eastern-wa`: 415 tracts (Wildfire + drought)
- **Primary Metric**: **Root Mean Squared Error (RMSE)**.
- **Evaluation Mechanism**: In addition to RMSE leaderboard ranking, submissions are evaluated by Humane Intelligence's automated **Bias Scorecard** tracking 5 core equity metrics:
  1. *Coverage Disparity Ratio*: Disparity between disadvantaged (high SVI, rural) and reference populations.
  2. *POI Desert Index*: Share of tracts severely lacking mapped points of interest.
  3. *Emergency Access Gap*: Disparities in emergency infrastructure (fire, EMS stations).
  4. *Road Network Equity Ratio*: Coverage disparities in transportation infrastructure.
  5. *Climate-Justice Composite*: Cross-vulnerability disparity index.
- **Submission Format**: 9,794 rows matching `SampleSubmission.csv` with columns:
  `GEOID,coverage_gap_score,region,transport_gap,transport_defined,building_gap,building_defined,poi_gap,poi_defined,poi_gap_fire,poi_defined_fire,poi_gap_ems,poi_defined_ems,poi_gap_schools,poi_defined_schools,poi_gap_cbp,poi_defined_cbp`.
  *Note*: GEOID must strictly retain leading zeroes as 11-digit text (e.g. Arizona tracts starting with FIPS `04`).

## State
- **Data Infrastructure**: All 5 region strata tract tables (228 demographic, socio-economic, hazard, and rurality features) and Census ACS housing datasets are downloaded from Source Cooperative into `data/raw/`.
- **Validation Integrity**:
  * 100% unique 11-digit GEOIDs across all 9,794 scored tracts.
  * Verified zero null values in submission files.
  * Stratified/K-Fold cross-validation preserving regional proportions and preventing data leakage.
- **Multi-Model 5-Fold Architecture**:
  * Baseline Ridge Regression (OOF RMSE ~0.0458)
  * LightGBM Regressor (RMSE loss, leaf-wise tree splitting, early stopping)
  * XGBoost Regressor (histogram-based boosting)
  * CatBoost Regressor (oblivious trees with native categorical handling)
  * Multi-Model Ensembling (Equal and Nelder-Mead bounded optimal blend)
- **Generated Submissions in `submissions/`**:
  * `sub_baseline_ridge.csv`
  * `sub_lgb_5fold.csv`
  * `sub_xgb_5fold.csv`
  * `sub_catboost_5fold.csv`
  * `sub_ensemble_equal.csv`
  * `sub_ensemble_weighted.csv` (PRIMARY RECOMMENDED)

## Run it
- **Env**: `.venv` inside the project (`python3.12` with numpy, pandas, scipy, scikit-learn, lightgbm, xgboost, catboost, pyarrow).
- **Data Placement / Sync**: Run `.venv/bin/python scripts/fetch_data.py` to verify or re-download any strata tables from Source Cooperative.
- **Honest CV Harness**:
  ```bash
  .venv/bin/python scripts/cv_harness.py --name lgb_eng_v1 --features engineered --repeats 3 --folds 5
  ```
  Outputs `runs/<name>_<timestamp>/record.json` and `oof.npy`.
- **Master Pipeline**:
  ```bash
  PYTHONUNBUFFERED=1 PYTHONPATH=. .venv/bin/python train.py
  ```
- **Submission Integrity Verification**:
  ```bash
  .venv/bin/python scripts/verify_submission.py submissions/sub_ensemble_weighted.csv
  ```

## Rules (do not break)
- **GEOID Type**: Always read and export `GEOID` as an 11-digit string (`dtype={'GEOID': str}`). Reading as numeric drops leading zeros for Arizona (`04...`) and corrupts joins.
- **Submission Rigor**: Exactly 9,794 rows. Fill every included column. Zero nulls. Bounded in [0.0, 1.0].
- **No Direct Reference Rebuilding**: Zindi competition rules prohibit using stripped authoritative reference layers (TIGER named highways, Microsoft building footprints, HIFLD) to reverse-engineer target labels. All models must train on strata and open extracts.
- **Ask Before Submitting**: Always consult the user before submitting any file to the Zindi competition portal.

## Next steps (suggested)
1. **Overture Remote Feature Extraction**: Query Overture building footprints, road segment lengths, and POI densities directly from the public S3 bucket (`s3://us-west-2.opendata.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/reference/`) via DuckDB / GeoPandas without downloading multi-GB files.
2. **Component Regressor Stacking**: Train individual sub-models for `transport_gap`, `building_gap`, and `poi_gap`, and calculate `coverage_gap_score` using the official mean of defined components.
3. **Auditing with Bias Scorecard**: Run `src/utils.py:evaluate_bias_scorecard` across SVI quartiles and urban/rural divides to ensure fairness improvements alongside RMSE minimization.
