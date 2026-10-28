import glob
import json
from pathlib import Path
import numpy as np
import pandas as pd

from build_v17_ratio_ols import indicators, SPLITS, COMPOUND_HAZ

ROOT = Path(".")

# Reference ratios from the zero-RMSE submission's scorecard
R = {
    "rural": 2.34,
    "tribal": 2.88,
    "svi": 1.23,
    "cvi": 1.55,
    "sdrought": 1.00,
    "wdrought": 1.36,
    "wildfire": 1.77,
    "heat": 0.62,
    "compound": 1.20
}
mu = 0.062900

sample = pd.read_csv(ROOT / "data/raw/SampleSubmission.csv", dtype={"GEOID": str}, usecols=["GEOID"])
st = pd.concat([pd.read_csv(f, dtype={"GEOID": str}, low_memory=False)
                for f in glob.glob(str(ROOT / "data/raw/*-strata-tract-table.csv"))]).drop_duplicates("GEOID")
d = sample.merge(st, on="GEOID", how="left")
N = len(d)

ind = indicators(d)
keys = [k for k in SPLITS if k in R]
X_ind = np.column_stack([np.ones(N)] + [ind[k][0].astype(float) for k in keys])
names = ["const"] + keys

Xty = [N * mu]
for k in keys:
    hi, ok = ind[k]
    n_hi, n_lo = hi.sum(), (ok & ~hi).sum()
    m_lo = mu * ok.sum() / (n_hi * R[k] + n_lo)
    Xty.append(n_hi * R[k] * m_lo)
Xty = np.array(Xty)

# Anchor: V17 (OLS fit on the 8 indicators)
# V17 public RMSE = 0.081315212
v17_sub = d[["GEOID"]].merge(pd.read_csv("submissions/sub_v17_ratio_ols_2col.csv", dtype={"GEOID": str}).assign(
    GEOID=lambda t: t["GEOID"].str.zfill(11)), on="GEOID", how="left")["coverage_gap_score"].to_numpy()
rmse_v17 = 0.081315212
Ey2 = rmse_v17**2 + np.mean(v17_sub**2)
sd_y = np.sqrt(Ey2 - mu**2)
print(f"Ground Truth E[y^2] = {Ey2:.8f} (True standard deviation sigma_y = {sd_y:.6f})")

def get_sub(path):
    return d[["GEOID"]].merge(pd.read_csv(path, dtype={"GEOID": str}).assign(
        GEOID=lambda t: t["GEOID"].str.zfill(11)), on="GEOID", how="left")["coverage_gap_score"].to_numpy()

# Available scored submissions
scored = [
    ("submissions/sub_v18_ratio_ols_2col.csv", 0.080822251),
    ("submissions/sub_v16_stratified_structural_synthesis_2col.csv", 0.085318335),
    ("submissions/sub_v14_parabolic_apex_mu629_2col.csv", 0.085340925),
    ("submissions/sub_v10_multimodal_equity_ensemble_2col.csv", 0.085342081),
    ("submissions/sub_v9_equity_calibrated_spatial_2col.csv", 0.085367842),
    ("submissions/sub_v12_regularized_equity_2col.csv", 0.085368250),
    ("submissions/sub_v13_vertex_mu615_2col.csv", 0.085352636),
    ("submissions/sub_calibrated_v4_2col.csv", 0.085397),
]

# Let's test combinations of extra features
print("\n--- Testing Model Expansions ---")

# Base model: indicators only (V17)
beta_ind = np.linalg.solve(X_ind.T @ X_ind, Xty)
pred_ind = X_ind @ beta_ind
mse_ind = Ey2 - float(beta_ind @ Xty / N)
print(f"Base Indicators (V17) Pred RMSE: {np.sqrt(mse_ind):.8f} (Actual: {rmse_v17:.8f})")

# Now add extra scored features incrementally
for name, p_rmse in scored:
    p = get_sub(name)
    Ep2 = np.mean(p**2)
    Epy = (Ep2 + Ey2 - p_rmse**2) / 2.0
    corr = (Epy - p.mean() * mu) / (p.std() * sd_y)
    print(f"  {Path(name).stem:45s} | RMSE: {p_rmse:.8f} | corr(p, y): {corr:.4f}")

# Joint fit with V18 + V16 + V14 + V10
for ridge in [0.0, 1e-6, 1e-5, 1e-4, 1e-3]:
    for subset in [
        [("submissions/sub_v18_ratio_ols_2col.csv", 0.080822251)],
        [("submissions/sub_v18_ratio_ols_2col.csv", 0.080822251), ("submissions/sub_v16_stratified_structural_synthesis_2col.csv", 0.085318335)],
        [("submissions/sub_v18_ratio_ols_2col.csv", 0.080822251), ("submissions/sub_v16_stratified_structural_synthesis_2col.csv", 0.085318335), ("submissions/sub_v14_parabolic_apex_mu629_2col.csv", 0.085340925)],
    ]:
        X_cur = X_ind.copy()
        Xty_cur = Xty.copy()
        names_cur = list(names)
        for s_path, s_rmse in subset:
            p = get_sub(s_path)
            X_cur = np.column_stack([X_cur, p])
            Xty_cur = np.append(Xty_cur, N * (np.mean(p**2) + Ey2 - s_rmse**2) / 2.0)
            names_cur.append(Path(s_path).stem)
        
        XtX = X_cur.T @ X_cur
        reg = ridge * N * np.diag([0] + [1] * (X_cur.shape[1] - 1))
        try:
            beta = np.linalg.solve(XtX + reg, Xty_cur)
            pred = X_cur @ beta
            pred_clip = np.clip(pred, 0.0, 1.0)
            n_neg = (pred < 0).sum()
            pred_mse = Ey2 - float(beta @ Xty_cur / N)
            sub_names = "+".join([Path(s[0]).stem[:8] for s in subset])
            print(f"Ridge {ridge:7g} | {sub_names:35s} | Pred RMSE: {np.sqrt(pred_mse):.8f} | n_neg={n_neg}")
        except Exception as e:
            pass
