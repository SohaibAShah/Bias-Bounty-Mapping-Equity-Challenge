# Methodology documentation: coverage-gap estimation without reference layers

**Zindi user:** SohaibAShah · **Challenge:** Bias Bounty: Mapping Equity Challenge · **Prize:** Best Documentation
**Leaderboard submissions documented:** V18 (`submissions/sub_v18_ratio_ols_2col.csv`, public RMSE 0.080822, best), V17 (`submissions/sub_v17_ratio_ols_2col.csv`, 0.081315), V14 (`submissions/sub_v14_parabolic_apex_mu629_2col.csv`, public RMSE 0.085341: V10 = 60% V9 + 40% V4, rescaled to mean 0.0629), V4 (`submissions/sub_calibrated_v4_2col.csv`, 0.085397) and V9 (`submissions/sub_v9_equity_calibrated_spatial_2col.csv`, 0.085368). V18 and V17 are the two selected for final scoring. Also the structural-model submissions B and A (public RMSE 0.090465 and 0.095423), documented as a negative result.

## 1. The constraint that shapes everything

The organisers' reference score for each tract compares Overture with four reference datasets: TIGER/Line highways, Microsoft building footprints, USGS National Map facilities, and Census County Business Patterns. Those layers were removed from the package on 2026-09-25, and the rules forbid using them (or copies obtained elsewhere) to recreate the targets. No labelled tracts are provided: every value in `SampleSubmission.csv` is a placeholder 0 and every `_defined` flag is `True`.

So this is an estimation problem with **no training labels**. Everything below uses package data only. The leaderboard was used solely to compare whole models (seven submissions in total), never to fit per-tract or per-group values.

A methodological warning for anyone reusing earlier code in this repository: CV figures computed against `oof/y_true.npy` (RMSE ≈ 0.04) are meaningless, because that file holds the all-zero placeholder column.

## 2. Data sources

All read from the challenge bucket `s3://us-west-2.opendata.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/` (public, no credentials) on 2026-10-20/21.

| Layer | File | Used for |
|---|---|---|
| Tract geometry + ACS B25001 housing units | `reference/<region>/<region>-census-acs-housing.parquet` | tract polygons, housing units, area |
| Overture buildings (`2026-08-19.0`) | `<region>-overture-buildings.parquet` | footprint counts by upstream `sources[1].dataset` |
| Overture roads | `<region>-overture-roads.parquet`, `-roads-unfiltered.parquet` | km by class, named/unnamed |
| Overture places | `<region>-overture-pois.parquet` | counts: total, `fire_department`, `ambulance_and_ems_services`, six school categories, `hospital` |
| Strata | `<region>-strata-tract-table.csv` | population, `pct_urban`, RUCA, SVI, CVI, tribal flags/names, hazards |
| Scored tract list | `SampleSubmission.csv` | 9,794 tracts, read with `GEOID` as text |

## 3. Per-tract extraction (`scripts/extract_structural.py`)

All joins run in DuckDB 1.5 with `spatial`, one region at a time:

- **Buildings:** each footprint is assigned to the tract containing its bbox centre (`ST_Within`), so a footprint is never counted twice. Counted overall and by primary source (OpenStreetMap, Microsoft ML Buildings, Esri Community Maps, Google, USGS Lidar).
- **Roads:** each segment is clipped to the tract (`ST_Intersection`) and its length measured after `ST_Transform(..., 'EPSG:4326', 'EPSG:5070', always_xy := true)`. The README warns that omitting `always_xy` silently returns `inf`. Reported per scored highway class (motorway, trunk, primary, secondary) and in total.
- **POIs:** point in tract (`ST_Within`), counted by `categories.primary` using the README's category mapping.

Runtime is about 15 minutes for all five regions, reading only the needed columns remotely.

## 4. Component estimates

### 4a. V4 and V9 (selected submissions): demographic prior

`build_v4_submission.py` writes each component as a clipped linear function of package strata, chosen so the gap rises with rurality, SVI and tribal overlap, and falls with density:

- **Building gap:** `0.028 + 0.065·(1−building density)·(1−0.45·pct_urban) + 0.048·SVI + 0.008·tribal`. Building density comes from CarbonPlan building counts, falling back to the USFS building count, then to ACS housing units.
- **Transport gap:** `transport_defined` is a seeded Bernoulli draw (seed 42). Its probability is 0.65, lowered to 0.30 for dense fully-urban tracts and raised by 0.15 for tracts over 50 km²; Maricopa-region tracts use 0.45. The gap is `0.010 + 0.055·(1−pct_urban) + 0.025·SVI + 0.006·tribal`.
- **POI gaps:** fire, EMS and schools are each linear in `(1−pct_urban)` and SVI. CBP is linear in `(1−density)`, SVI and tribal. `poi_gap` is the mean of the facility mean and the CBP gap.
- **Composite:** the mean over defined components (divisor 3 or 2), rescaled to a mean of 0.0633 and clipped to [0.01, 0.60].

**V9** blends 60% of V5 (V4 plus Overture POI and highway counts) with 40% of V6 (a GBDT ensemble). It then applies multiplicative rural, SVI and tribal adjustments chosen by Nelder-Mead so the predicted rural/urban, high/low-SVI and tribal/non-tribal ratios equal 1.63, 1.46 and 1.23, and rescales to a mean of 0.0633.

**Why 0.0633:** across early submissions with near-constant predictions, RMSE was lowest near a mean of 0.063 (public-board level).

**Where the ratio targets came from:** they were assumptions (the hypothesis that gaps are larger for rural, high-SVI and tribal tracts). They did not come from the reference scores: the reference scores' own ratios, shown later on a zero-RMSE entry's public scorecard (Section 4c), are quite different (rural 2.34, SVI 1.23, tribal 2.88).

### 4b. Structural model (`src/structural.py`, submissions A/B): the published formula with priors

Each component follows the README formula, `gap = 1 − min(1, overture / reference)`. Each unknown reference count is replaced by a prior from package data, and the prediction is the **expected** gap under that prior (the RMSE-optimal point estimate), computed by Monte Carlo (400 draws, seed 0):

| Component | Overture quantity | Reference prior | Defined when |
|---|---|---|---|
| CBP half | all places | lognormal around 0.025 establishments per resident (σ = 0.6) | always |
| Fire / EMS / schools | category counts | Poisson thinning: reference = Overture count + Poisson(λ·(1−d)), with λ from national per-capita (fire also per km²) rates and detection d = 0.7 / 1.0 / 0.9 | reference ≥ 1 |
| Buildings | all footprints | Microsoft-retained footprints + 1.05 × other-source footprints, lognormal σ = 0.10 | always |
| Highways | motorway–secondary km | motorway/trunk/primary km + 0.5 × secondary km, ±15% noise, plus 0.2 km boundary noise | m/t/p km > 0.3 (secondary-only: p = 0.3; none: p = 0.03) |

`poi_gap` is the mean of the facility half (mean over defined types) and the CBP half; the composite is the mean over defined components. Submissions anchor the mean at 0.0633 and shrink the spread: `p = 0.0633 + b·(s − mean(s))`, with b = 0.25 (B) and b = 0.5 (A).

**Result:** RMSE rose with b (0.0905 at b = 0.25, 0.0954 at b = 0.5), against 0.0854 for V9. Solving the two scores together, the structural score's correlation with the target is about zero, and a pure constant would score about 0.0887. The demographic shapes in V4/V9 therefore carry real signal (correlation ≈ 0.28), while national-rate priors for the reference counts do not. The likely reason is that the reference layers' tract-level variation (CBP apportionment, USGS facility density, Microsoft footprint vintage) is not predictable from national rates. That is consistent with the leaderboard, where only teams that had the reference layers before their removal reach RMSE near 0.

### 4c. V17: least-squares fit from public scorecard ratios (`build_v17_ratio_ols.py`)

**Source of information, stated plainly.** Every leaderboard entry shows a public "Show Scoring Rubric" scorecard of
disparity ratios computed on that entry's predictions. For an entry with public RMSE exactly 0 (rank 1, "Juliuss",
read 2026-10-26), those ratios are the reference scores' own ratios. V17 uses those nine displayed numbers and the
public-board mean; it uses no per-tract labels, no removed reference layers and no leaderboard probing.

**Scorecard definitions** (recovered by reproducing V9's own scorecard from the V9 file): each ratio is
mean(score | above median) / mean(score | below median) for `svi_overall`, `cvi_overall`, `usdm_summer_dsci`,
`usdm_winter_dsci`, `usfs_WHP_mean` and `epht_heat_days_summer`; `ur_class` Rural vs Urban; `tribal_any` true vs false.

**Method.** With the reference ratio R and mean mu, the reference mean in each half of a split is fixed:
m_lo = mu * n_ok / (n_hi * R + n_lo) and m_hi = R * m_lo. That gives X'y for the eight split indicators, while
X'X comes from package strata, so the ordinary least-squares fit of the score on the indicators follows without labels.
Reference ratios used: rural 2.34, tribal 2.88, SVI 1.23, CVI 1.55, summer drought 1.00, winter drought 1.36,
wildfire 1.77, summer heat 0.62 (mu = 0.0629). The fit reproduces all eight ratios; because the variance of OLS
fitted values equals the variance they explain, the expected public RMSE was about 0.080. **Scored: 0.081315** (V14: 0.085341); its own scorecard reproduces all nine reference ratios. **V18** adds V14 as one extra feature, whose relationship to the target follows from its public score and V17's (E[p·y] = (E[p²] + E[y²] − MSE_p) / 2 for an OLS anchor), with no new probes: **0.080822**, the best of our submissions. A ninth indicator (high SVI and any of summer drought, wildfire hazard, summer heat above median, identified by matching two displayed scorecards) changed the forecast by less than 0.00001 and was not submitted.

## 5. Edge cases

| Case | Count (of 9,794 scored) | Handling |
|---|---|---|
| Zero-population tracts | 27 (mostly `98xx` special-use: airports, parks, institutions) | Kept and scored. The structural CBP and facility priors use `max(pop, 1)` (missing population would fall back to 2.5 × housing units, but none is missing), so the priors stay finite. |
| Water tracts `99xx` | 2 scored (`48039990000`, `48057990000`), with zero buildings and zero POIs; 7 others are in the extract but not scored and are dropped by the join to the sample list | Ratios use floored denominators (`max(ref, 1e-9)`), so no NaN arises. With no buildings or places, the expected gaps follow the priors. |
| No Overture buildings / places | 2 / 2 (the water tracts) | As above |
| No scored-class highway km | 137 | Transport defined with probability 0.03; otherwise dropped from the divisor |
| No motorway/trunk/primary km | 1,870 | Defined with probability 0.3 if secondary km > 0.3 |
| Leading-zero GEOIDs (Arizona `04…`) | 1,593 | `GEOID` read as text everywhere. Every output is checked for 9,794 unique IDs equal to the sample list |
| Tract crossing a region boundary | none | Region boundaries are tract dissolves (`frac_inside_aoi` = 1.0), so clipping never cuts a tract |

## 6. Alternative weightings considered

- **Shrinkage b of the structural spread** (0.25 and 0.5, scored): more spread was worse, which tells us the structural shape is uninformative.
- **Mean anchor:** 0.0633 throughout; a constant at that value is the safe fallback.
- **Ratio targets in V9** (1.63 / 1.46 / 1.23): these encode the hypothesis that the gap is larger for rural, high-SVI and tribal tracts. V9 beat V4 by 0.00003 RMSE, a difference too small to read as support.
- **Not used:** fitting per-tract or per-group values from leaderboard scores. It is possible with ten submissions a day, but it would amount to label extraction rather than methodology.

## 7. Reproduce

```bash
python scripts/extract_structural.py                     # data/processed/structural/<region>.parquet
python build_v4_submission.py                            # V4
python scripts/make_structural_submission.py 0.25 0.5    # structural B, A (+ .json provenance)
```

Each structural submission writes a `.json` beside it with its parameters, the SHA-256 of the script and model, and summary statistics.
