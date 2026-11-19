"""Structural coverage-gap model: the published scoring formula applied to package data.

Every component is gap = 1 - min(1, overture / reference). Overture quantities come from the
package extracts (scripts/extract_structural.py). Reference quantities (TIGER highways, Microsoft
footprints, USGS facilities, CBP establishments) are NOT used; each is replaced by a prior built
from package data only (ACS housing, census population/area, Overture's own source mix), and the
prediction is the expected gap under that prior (the RMSE-optimal point estimate).

All priors are national rates or structural assumptions in PARAMS; none is fitted to labels.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REGIONS = ["eastern-wa", "northern-ca", "eastern-ok", "maricopa-az", "south-central-tx"]

PARAMS = dict(
    # CBP: establishments per resident (US: ~8.3M establishments / 331M people), lognormal spread.
    cbp_per_capita=0.025, cbp_sigma=0.6,
    # USGS structures per resident (US: ~52k fire stations, ~130k schools, EMS near 1:1 with Overture).
    fire_per_capita=1 / 6400, fire_per_km2=1 / 400, school_per_capita=1 / 2550,
    # Share of reference facilities Overture also carries (fire stations bind; EMS rarely binds).
    fire_detect=0.7, school_detect=0.9, ems_detect=1.0,
    # Buildings: Microsoft footprints per non-Microsoft Overture footprint (OSM/Esri merge or drop
    # some ML footprints), lognormal spread.
    bldg_rho=1.05, bldg_sigma=0.10,
    # Highways: chance a tract with no Overture highway still has a TIGER S1100/S1200 segment, and
    # length (km) below which boundary/geometry mismatch makes the ratio noisy.
    hwy_missing_p=0.03, hwy_sec_only_p=0.3, hwy_sec_share=0.5, hwy_noise_km=0.2,
    n_mc=400, seed=0,
)


def load(regions=REGIONS):
    st = pd.concat([pd.read_parquet(ROOT / f"data/processed/structural/{r}.parquet") for r in regions])
    strata = pd.concat([pd.read_csv(ROOT / f"data/raw/{r}-strata-tract-table.csv", dtype={"GEOID": str},
                                    usecols=["GEOID", "pop_total", "pct_urban"]) for r in regions])
    sample = pd.read_csv(ROOT / "data/raw/SampleSubmission.csv", dtype={"GEOID": str}, usecols=["GEOID"])
    df = sample.merge(st, on="GEOID", how="left").merge(strata, on="GEOID", how="left")
    return df.reset_index(drop=True)


def _ratio_gap(ov, ref):
    """1 - min(1, ov/ref), with ref > 0."""
    return 1.0 - np.minimum(1.0, ov / ref)


def predict(df, p=PARAMS):
    rng = np.random.default_rng(p["seed"])
    n, m = len(df), p["n_mc"]
    pop = df["pop_total"].fillna(df["housing_units"] * 2.5).clip(lower=1).to_numpy()[:, None]
    area = df["area_km2"].to_numpy()[:, None]

    # CBP half: always defined when the tract has any establishment.
    cbp = np.exp(np.log(p["cbp_per_capita"] * pop) + p["cbp_sigma"] * rng.standard_normal((n, m)))
    g_cbp = _ratio_gap(df["poi_total"].to_numpy()[:, None], np.maximum(cbp, 1e-9))

    # USGS facility half. Poisson thinning: reference ~ Pois(lam), Overture carries each with prob
    # `detect`, so given the Overture count the reference is n_ov + Pois(lam * (1 - detect)).
    # Defined when the reference has at least one facility of the type.
    def facility(n_ov, lam, detect):
        n_ov = n_ov[:, None]
        ref = n_ov + rng.poisson(np.broadcast_to(lam * (1 - detect), (n, m)))
        defined = ref >= 1
        return np.where(defined, _ratio_gap(n_ov, np.maximum(ref, 1)), 0.0), defined

    lam_fire = pop * p["fire_per_capita"] + area * p["fire_per_km2"]
    lam_school = pop * p["school_per_capita"]
    lam_ems = np.maximum(df["poi_ems"].to_numpy()[:, None], 0.05)
    g_fire, d_fire = facility(df["poi_fire"].to_numpy(), lam_fire, p["fire_detect"])
    g_sch, d_sch = facility(df["poi_schools"].to_numpy(), lam_school, p["school_detect"])
    g_ems, d_ems = facility(df["poi_ems"].to_numpy(), lam_ems, p["ems_detect"])
    n_fac = d_fire + d_sch + d_ems
    g_hifld = np.where(n_fac > 0, (g_fire + g_sch + g_ems) / np.maximum(n_fac, 1), 0.0)
    g_poi = np.where(n_fac > 0, (g_hifld + g_cbp) / 2, g_cbp)

    # Buildings: Microsoft reference ~ Overture-retained MS + rho * other-source footprints.
    other = (df["bldg_total"] - df["bldg_ms"]).to_numpy()[:, None]
    ms_ref = (df["bldg_ms"].to_numpy()[:, None] + p["bldg_rho"] * other) * np.exp(
        p["bldg_sigma"] * rng.standard_normal((n, m)))
    g_bld = _ratio_gap(df["bldg_total"].to_numpy()[:, None], np.maximum(ms_ref, 1e-9))

    # Highways. TIGER S1100/S1200 (interstates, US/state routes) maps mostly onto Overture
    # motorway/trunk/primary; Overture secondary is broader (county roads). A tract is defined when
    # it has TIGER highway; TIGER length ~ the motorway/trunk/primary length plus a share of
    # secondary, with noise that dominates short (boundary-running) lengths.
    L = df["road_km_hwy"].to_numpy()[:, None]
    mtp = df[["road_km_motorway", "road_km_trunk", "road_km_primary"]].sum(1).to_numpy()[:, None]
    sec = df["road_km_secondary"].to_numpy()[:, None]
    p_def = np.where(mtp > 0.3, 1.0, np.where(sec > 0.3, p["hwy_sec_only_p"], p["hwy_missing_p"]))
    has_tiger = rng.random((n, m)) < p_def
    tiger = (mtp + p["hwy_sec_share"] * sec) * np.exp(0.15 * rng.standard_normal((n, m))) \
        + p["hwy_noise_km"] * np.abs(rng.standard_normal((n, m)))
    g_hwy = np.where(has_tiger, _ratio_gap(L, tiger), 0.0)

    total = (g_poi + g_bld + np.where(has_tiger, g_hwy, 0)) / (2 + has_tiger)
    out = pd.DataFrame({
        "GEOID": df["GEOID"], "coverage_gap_score": total.mean(1),
        "transport_gap": g_hwy.mean(1), "building_gap": g_bld.mean(1), "poi_gap": g_poi.mean(1),
        "poi_gap_fire": g_fire.mean(1), "poi_gap_ems": g_ems.mean(1), "poi_gap_schools": g_sch.mean(1),
        "poi_gap_cbp": g_cbp.mean(1),
    })
    return out
