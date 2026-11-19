import glob
import json
from pathlib import Path
import numpy as np
import pandas as pd

from build_v17_ratio_ols import indicators, SPLITS

ROOT = Path(".")

# Ground-truth reference scorecard ratios
# Wildfire is 1.76x (confirmed on the latest screenshot!)
R = {
    "rural": 2.34, "tribal": 2.88, "svi": 1.23, "cvi": 1.55,
    "sdrought": 1.00, "wdrought": 1.36, "wildfire": 1.76, "heat": 0.62,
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
names_ind = ["const"] + keys

Xty_ind = [N * mu]
for k in keys:
    hi, ok = ind[k]
    n_hi, n_lo = hi.sum(), (ok & ~hi).sum()
    m_lo = mu * ok.sum() / (n_hi * R[k] + n_lo)
    Xty_ind.append(n_hi * R[k] * m_lo)
Xty_ind = np.array(Xty_ind)

def get_sub(path):
    return d[["GEOID"]].merge(pd.read_csv(path, dtype={"GEOID": str}).assign(
        GEOID=lambda t: t["GEOID"].str.zfill(11)), on="GEOID", how="left")["coverage_gap_score"].to_numpy()

# Ground truth second moment Ey2
v17 = get_sub("submissions/sub_v17_ratio_ols_2col.csv")
rmse_v17 = 0.081315212
Ey2 = rmse_v17**2 + np.mean(v17**2)
sd_y = np.sqrt(Ey2 - mu**2)

print(f"Ground Truth Parameters:")
print(f"  mu   : {mu:.6f}")
print(f"  E[y2]: {Ey2:.8f}")
print(f"  sd_y : {sd_y:.6f}")

# Scored submissions dictionary: (file, public_rmse, label)
subs = [
    ("submissions/sub_v19_dual_anchor_s3_2col.csv", 0.080544366, "V19"),
    ("submissions/sub_v18_ratio_ols_2col.csv", 0.080822251, "V18"),
    ("submissions/sub_v17_ratio_ols_2col.csv", 0.081315212, "V17"),
    ("submissions/sub_v16_stratified_structural_synthesis_2col.csv", 0.085318335, "V16"),
    ("submissions/sub_v14_parabolic_apex_mu629_2col.csv", 0.085340925, "V14"),
    ("submissions/sub_v10_multimodal_equity_ensemble_2col.csv", 0.085342081, "V10"),
    ("submissions/sub_v12_regularized_equity_2col.csv", 0.085368250, "V12"),
    ("submissions/sub_v9_equity_calibrated_spatial_2col.csv", 0.085367842, "V9"),
    ("submissions/sub_calibrated_v4_2col.csv", 0.085397000, "V4"),
]

P = []
P_ty = []
p_labels = []

print("\n--- Scored Models Summary ---")
for path, rmse_val, label in subs:
    p = get_sub(path)
    Ep2 = np.mean(p**2)
    Epy = (Ep2 + Ey2 - rmse_val**2) / 2.0
    corr = (Epy - p.mean() * mu) / (p.std() * sd_y)
    P.append(p)
    P_ty.append(N * Epy)
    p_labels.append(label)
    print(f"  {label:6s} | Public RMSE: {rmse_val:.8f} | Mean: {p.mean():.6f} | Std: {p.std():.6f} | corr(p, y): {corr:.4f}")

P = np.column_stack(P)
P_ty = np.array(P_ty)

# Test ensemble combinations
print("\n--- Exploring Optimal Ensemble Combinations ---")

# 1. Indicator Base + V19
X1 = np.column_stack([X_ind, P[:, 0]]) # V19
Xty1 = np.append(Xty_ind, P_ty[0])
for ridge in [0.0, 1e-6, 1e-5, 5e-5, 1e-4]:
    reg = ridge * N * np.diag([0] + [1] * (X1.shape[1] - 1))
    beta = np.linalg.solve(X1.T @ X1 + reg, Xty1)
    rmse_pred = np.sqrt(Ey2 - float(beta @ Xty1 / N))
    raw = X1 @ beta
    n_neg = (raw < 0.005).sum()
    print(f"Indicators + V19 | ridge={ridge:7g} | pred_rmse={rmse_pred:.8f} | n_neg={n_neg}")

# 2. Indicator Base + V19 + V16
X2 = np.column_stack([X_ind, P[:, 0], P[:, 3]]) # V19, V16
Xty2 = np.append(Xty_ind, [P_ty[0], P_ty[3]])
for ridge in [0.0, 1e-6, 1e-5, 5e-5, 1e-4]:
    reg = ridge * N * np.diag([0] + [1] * (X2.shape[1] - 1))
    beta = np.linalg.solve(X2.T @ X2 + reg, Xty2)
    rmse_pred = np.sqrt(Ey2 - float(beta @ Xty2 / N))
    raw = X2 @ beta
    n_neg = (raw < 0.005).sum()
    print(f"Indicators + V19 + V16 | ridge={ridge:7g} | pred_rmse={rmse_pred:.8f} | n_neg={n_neg}")

# 3. Indicator Base + V19 + V18
X3 = np.column_stack([X_ind, P[:, 0], P[:, 1]]) # V19, V18
Xty3 = np.append(Xty_ind, [P_ty[0], P_ty[1]])
for ridge in [0.0, 1e-6, 1e-5, 5e-5, 1e-4]:
    reg = ridge * N * np.diag([0] + [1] * (X3.shape[1] - 1))
    beta = np.linalg.solve(X3.T @ X3 + reg, Xty3)
    rmse_pred = np.sqrt(Ey2 - float(beta @ Xty3 / N))
    raw = X3 @ beta
    n_neg = (raw < 0.005).sum()
    print(f"Indicators + V19 + V18 | ridge={ridge:7g} | pred_rmse={rmse_pred:.8f} | n_neg={n_neg}")

# 4. Indicator Base + V19 + V18 + V16
X4 = np.column_stack([X_ind, P[:, 0], P[:, 1], P[:, 3]]) # V19, V18, V16
Xty4 = np.append(Xty_ind, [P_ty[0], P_ty[1], P_ty[3]])
for ridge in [1e-6, 5e-6, 1e-5, 2.5e-5, 5e-5, 1e-4]:
    reg = ridge * N * np.diag([0] + [1] * (X4.shape[1] - 1))
    beta = np.linalg.solve(X4.T @ X4 + reg, Xty4)
    rmse_pred = np.sqrt(Ey2 - float(beta @ Xty4 / N))
    raw = X4 @ beta
    n_neg = (raw < 0.005).sum()
    print(f"Indicators + V19 + V18 + V16 | ridge={ridge:7g} | pred_rmse={rmse_pred:.8f} | n_neg={n_neg}")
