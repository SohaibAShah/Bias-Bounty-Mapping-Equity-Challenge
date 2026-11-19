"""Bias Discovery: unnamed residential streets in Overture, by tribal / rural / SVI strata.

Reproduces every table in reports/bias_discovery.md from challenge package data only:
  data/processed/attributes_v2/<region>.parquet   (scripts/extract_attributes.py, Overture roads-unfiltered)
  data/processed/structural/<region>.parquet      (scripts/extract_structural.py, buildings/POIs/housing)
  data/raw/<region>-strata-tract-table.csv        (package strata)

Measure: share of residential/unclassified/tertiary road length, on segments shorter than 500 m,
whose Overture `names.primary` is null. Segment-length cut keeps long rural lease/ranch roads tagged
"residential" from dominating (see the Webb County note in the report). Counts and all-length km are
reported as sensitivity checks.

  .venv/bin/python scripts/bias_discovery.py      -> reports/tables/*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/tables"
REGIONS = ["eastern-wa", "northern-ca", "eastern-ok", "maricopa-az", "south-central-tx"]
LOCAL = ["residential", "unclassified", "tertiary"]
METRICS = {"short_km": ("unnamed_km_short", "km_short"), "count": ("unnamed_n", "n"), "all_km": ("unnamed_km", "km")}


def load():
    a = pd.concat([pd.read_parquet(ROOT / f"data/processed/attributes_v2/{r}.parquet") for r in REGIONS])
    loc = a[a["class"].isin(LOCAL)].groupby("GEOID")[["km", "unnamed_km", "n", "unnamed_n", "km_short",
                                                      "unnamed_km_short"]].sum()
    st = pd.concat([pd.read_parquet(ROOT / f"data/processed/structural/{r}.parquet") for r in REGIONS])
    cols = ["GEOID", "pop_total", "svi_overall", "ruca_primary", "tribal_any", "aiannh_name"]
    sr = pd.concat([pd.read_csv(ROOT / f"data/raw/{r}-strata-tract-table.csv", dtype={"GEOID": str, "aiannh_name": str},
                                usecols=cols) for r in REGIONS])
    d = st.merge(sr, on="GEOID").merge(loc, on="GEOID", how="left")
    d[loc.columns] = d[loc.columns].fillna(0)
    d = d[d["pop_total"] > 0].copy()
    d["rural"] = np.select([d["ruca_primary"] >= 7, d["ruca_primary"] >= 4], ["rural (RUCA 7-10)", "micropolitan (4-6)"],
                           "metro (1-3)")
    d["tribal"] = np.where(d["tribal_any"].astype(str).str.lower() == "true", "tribal", "non-tribal")
    d["svi_q_region"] = d.groupby("region")["svi_overall"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 4, labels=["Q1 (least)", "Q2", "Q3", "Q4 (most)"]))
    return d


def share(g, m="short_km"):
    num, den = METRICS[m]
    return g[num].sum() / g[den].sum() if g[den].sum() > 0 else np.nan


def summarize(d, by):
    return d.groupby(by, observed=True).apply(lambda g: pd.Series(
        {"tracts": len(g), "population": int(g["pop_total"].sum()),
         **{f"unnamed_{m}": share(g, m) for m in METRICS},
         "ml_building_share": g["bldg_ms"].sum() / g["bldg_total"].sum()}))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    tables = {
        "t1_overall": summarize(d.assign(all="all"), "all"),
        "t2_region_tribal": summarize(d, ["region", "tribal"]),
        "t3_region_rural": summarize(d, ["region", "rural"]),
        "t4_region_svi": summarize(d, ["region", "svi_q_region"]),
        "t5_region_rural_tribal": summarize(d, ["region", "rural", "tribal"]),
    }
    named = summarize(d[d["tribal"] == "tribal"], ["region", "aiannh_name"])
    base = tables["t2_region_tribal"].xs("non-tribal", level="tribal")["unnamed_short_km"].rename("region_nontribal")
    named = named.join(base, on="region")
    named["ratio_vs_region_nontribal"] = named["unnamed_short_km"] / named["region_nontribal"]
    tables["t6_named_tribal_areas"] = named[named["tracts"] >= 2].sort_values("ratio_vs_region_nontribal", ascending=False)
    tracts = d[d["km_short"] > 5].assign(unnamed_short_km=lambda x: x["unnamed_km_short"] / x["km_short"])
    tables["t7_top_tracts"] = tracts.sort_values("unnamed_km_short", ascending=False)[
        ["GEOID", "region", "aiannh_name", "pop_total", "svi_overall", "ruca_primary", "km_short", "unnamed_km_short",
         "unnamed_short_km"]].head(40)
    for k, t in tables.items():
        t.round(4).to_csv(OUT / f"{k}.csv")
        print(f"\n== {k}\n{t.round(3).to_string()}")


if __name__ == "__main__":
    main()
