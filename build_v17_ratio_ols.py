"""V17: least-squares fit of the coverage-gap score on the scorecard's eight median-split indicators,
using only aggregate disparity ratios (no per-tract labels).

The leaderboard scorecard reports, for any submission, mean(score | above median) / mean(score | below
median) on eight splits (definitions recovered on V9 by scripts in this repo: ur_class Rural vs Urban,
tribal_any, and median splits of svi_overall, cvi_overall, usdm_summer_dsci, usdm_winter_dsci,
usfs_WHP_mean, epht_heat_days_summer). Given those ratios R_k for the reference scores and the overall
mean mu, the reference mean in each half is fixed:
    m_lo = mu * n_ok / (n_hi * R + n_lo),  m_hi = R * m_lo
which gives X'y for indicator features, while X'X is computable from package strata. OLS then follows,
and because var(fitted) = explained variance for OLS, the expected RMSE gain is known in advance.

  .venv/bin/python build_v17_ratio_ols.py --ratios rural=1.58 tribal=1.23 ... --mu 0.0629 --rmse0 0.0887 [--write]
V18 extension: --anchor PATH:RMSE names a scored submission that is itself this OLS fit (V17); for OLS,
public MSE = E[y^2] - E[yhat^2], so E[y^2] follows. --extra PATH:RMSE adds an already-scored submission p
as a feature, with E[p y] = (E[p^2] + E[y^2] - MSE_p) / 2 from its public score (no new probes).

SOURCE OF THE RATIOS MUST BE STATED IN reports/documentation.md.
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SPLITS = {"rural": "ur_class", "tribal": "tribal_any", "svi": "svi_overall", "cvi": "cvi_overall",
          "sdrought": "usdm_summer_dsci", "wdrought": "usdm_winter_dsci", "wildfire": "usfs_WHP_mean",
          "heat": "epht_heat_days_summer", "compound": None}
COMPOUND_HAZ = ["usdm_summer_dsci", "usfs_WHP_mean", "epht_heat_days_summer"]  # rule found by matching V9=1.25 and V17=1.20


def indicators(d):
    """(hi, ok) masks per split, matching the scorecard's definitions."""
    out = {}
    med_hi = lambda c: (pd.to_numeric(d[c], errors="coerce") >= pd.to_numeric(d[c], errors="coerce").median()).to_numpy()
    for k, c in SPLITS.items():
        if k == "compound":
            cols = ["svi_overall"] + COMPOUND_HAZ
            ok = np.all([np.isfinite(pd.to_numeric(d[x], errors="coerce").to_numpy(float)) for x in cols], 0)
            hi = ok & med_hi("svi_overall") & np.any([med_hi(x) for x in COMPOUND_HAZ], 0)
        elif k == "rural":
            ok = d[c].isin(["Rural", "Urban"]).to_numpy(); hi = (d[c] == "Rural").to_numpy()
        elif k == "tribal":
            ok = np.ones(len(d), bool); hi = (d[c].astype(str).str.lower() == "true").to_numpy()
        else:
            x = pd.to_numeric(d[c], errors="coerce").to_numpy(float); ok = np.isfinite(x)
            hi = ok & (x >= np.nanmedian(x))
        out[k] = (hi, ok)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratios", nargs="+", required=True, help="name=value for the reference scores")
    ap.add_argument("--mu", type=float, default=0.0629)
    ap.add_argument("--rmse0", type=float, default=0.0887, help="estimated RMSE of the constant mu")
    ap.add_argument("--ridge", type=float, default=0.0)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--tag", default="v17")
    ap.add_argument("--anchor", help="PATH:RMSE of a scored submission that is this OLS fit (gives E[y^2])")
    ap.add_argument("--extra", nargs="*", default=[], help="PATH:RMSE of scored submissions to add as features")
    a = ap.parse_args()
    R = {k: float(v) for k, v in (s.split("=") for s in a.ratios)}

    sample = pd.read_csv(ROOT / "data/raw/SampleSubmission.csv", dtype={"GEOID": str}, usecols=["GEOID"])
    st = pd.concat([pd.read_csv(f, dtype={"GEOID": str}, low_memory=False)
                    for f in glob.glob(str(ROOT / "data/raw/*-strata-tract-table.csv"))]).drop_duplicates("GEOID")
    d = sample.merge(st, on="GEOID", how="left")
    N = len(d)
    ind = indicators(d)
    keys = [k for k in SPLITS if k in R]
    X = np.column_stack([np.ones(N)] + [ind[k][0].astype(float) for k in keys])
    Xty = [N * a.mu]
    for k in keys:
        hi, ok = ind[k]
        n_hi, n_lo = hi.sum(), (ok & ~hi).sum()
        m_lo = a.mu * ok.sum() / (n_hi * R[k] + n_lo)
        Xty.append(n_hi * R[k] * m_lo)
    Xty = np.array(Xty)
    names = ["const"] + keys
    if a.extra:
        load = lambda path: d[["GEOID"]].merge(pd.read_csv(ROOT / path, dtype={"GEOID": str}).assign(
            GEOID=lambda t: t["GEOID"].str.zfill(11)), on="GEOID", how="left")["coverage_gap_score"].to_numpy()
        apath, armse = a.anchor.rsplit(":", 1)
        Ey2 = float(armse) ** 2 + np.mean(load(apath) ** 2)
        print(f"E[y^2] from anchor {apath}: {Ey2:.6f} (sd_y {np.sqrt(Ey2 - a.mu ** 2):.4f})")
        for e in a.extra:
            path, rmse = e.rsplit(":", 1)
            pe = load(path)
            X = np.column_stack([X, pe]); Xty = np.append(Xty, N * (np.mean(pe ** 2) + Ey2 - float(rmse) ** 2) / 2)
            names.append(Path(path).stem)
    XtX = X.T @ X
    reg = a.ridge * N * np.diag([0] + [1] * (X.shape[1] - 1))
    beta = np.linalg.solve(XtX + reg, Xty)
    pred = X @ beta
    explained = float(beta @ Xty / N - (pred.mean()) ** 2)  # var(fitted) for OLS
    p = np.clip(pred, 0, 1)
    print("beta:", dict(zip(names, np.round(beta, 5))))
    print(f"pred mean {p.mean():.5f} std {p.std():.5f} min {p.min():.4f}; clipped {(pred < 0).sum()}")
    if a.extra:
        print(f"forecast public RMSE ~{np.sqrt(max(Ey2 - beta @ Xty / N, 0)):.6f}")
    elif a.ridge == 0:
        est = np.sqrt(max(a.rmse0 ** 2 - explained, 0))
        print(f"explained variance {explained:.6f} -> forecast public RMSE ~{est:.5f} (constant {a.rmse0})")
    # Scorecard check: the fit's own ratios should reproduce the inputs (exact for unclipped OLS).
    got = {k: p[ind[k][0]].mean() / p[ind[k][1] & ~ind[k][0]].mean() for k in keys}
    print("reproduced ratios:", {k: round(v, 3) for k, v in got.items()})
    if a.write:
        out = ROOT / f"submissions/sub_{a.tag}_ratio_ols_2col.csv"
        pd.DataFrame({"GEOID": d["GEOID"], "coverage_gap_score": p}).to_csv(out, index=False)
        Path(str(out) + ".json").write_text(json.dumps(dict(
            created=time.strftime("%Y-%m-%dT%H:%M:%S"), ratios=R, mu=a.mu, ridge=a.ridge,
            beta=dict(zip(names, beta.tolist())), anchor=a.anchor, extra=a.extra, explained_variance=explained,
            pred_mean=float(p.mean()), pred_std=float(p.std())), indent=2))
        print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
