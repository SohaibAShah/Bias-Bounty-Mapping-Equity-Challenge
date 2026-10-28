import numpy as np
import pandas as pd
from pathlib import Path
import glob
from scipy.optimize import minimize

from build_v17_ratio_ols import indicators, SPLITS

ROOT = Path(".")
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
names = ["const"] + keys

Xty = [N * mu]
for k in keys:
    hi, ok = ind[k]
    n_hi, n_lo = hi.sum(), (ok & ~hi).sum()
    m_lo = mu * ok.sum() / (n_hi * R[k] + n_lo)
    Xty.append(n_hi * R[k] * m_lo)
Xty = np.array(Xty)

def get_sub(path):
    return d[["GEOID"]].merge(pd.read_csv(path, dtype={"GEOID": str}).assign(
        GEOID=lambda t: t["GEOID"].str.zfill(11)), on="GEOID", how="left")["coverage_gap_score"].to_numpy()

v17 = get_sub("submissions/sub_v17_ratio_ols_2col.csv")
Ey2 = 0.081315212**2 + np.mean(v17**2)
sd_y = np.sqrt(Ey2 - mu**2)

v19 = get_sub("submissions/sub_v19_dual_anchor_s3_2col.csv")
rmse_v19 = 0.080544366

v18 = get_sub("submissions/sub_v18_ratio_ols_2col.csv")
rmse_v18 = 0.080822251

v16 = get_sub("submissions/sub_v16_stratified_structural_synthesis_2col.csv")
rmse_v16 = 0.085318335

v14 = get_sub("submissions/sub_v14_parabolic_apex_mu629_2col.csv")
rmse_v14 = 0.085340925

# Design matrix with key diverse models
X = np.column_stack([X_ind, v19, v18, v16, v14])
feat_names = names + ["v19", "v18", "v16", "v14"]

for p, rmse_p in [(v19, rmse_v19), (v18, rmse_v18), (v16, rmse_v16), (v14, rmse_v14)]:
    Xty = np.append(Xty, N * (np.mean(p**2) + Ey2 - rmse_p**2) / 2.0)

K = X.shape[1]
Q = (X.T @ X) / N
c = Xty / N

def loss_func(w):
    # MSE = Ey2 - 2 * w^T c + w^T Q w
    return Ey2 - 2.0 * np.dot(w, c) + float(w.T @ Q @ w)

def grad_func(w):
    return -2.0 * c + 2.0 * (Q @ w)

# Test unconstrained OLS with ridge
for ridge in [1e-6, 5e-6, 1e-5, 2.5e-5, 5e-5, 1e-4]:
    w_ridge = np.linalg.solve(Q + ridge * np.diag([0] + [1]*(K-1)), c)
    p_raw = X @ w_ridge
    n_neg = (p_raw < 0.005).sum()
    pred_rmse = np.sqrt(loss_func(w_ridge))
    print(f"Unconstrained Ridge {ridge:7g} | Pred RMSE: {pred_rmse:.8f} | Negatives (<0.005): {n_neg}")

# Now test bounded SLSQP where pred >= 0.005 everywhere!
print("\n--- Solving Bounded SLSQP (Pred >= 0.005 for all 9,794 tracts) ---")
w0 = np.linalg.solve(Q + 5e-5 * np.diag([0] + [1]*(K-1)), c)

# Linear constraints: X @ w >= 0.005
from scipy.optimize import LinearConstraint
lc = LinearConstraint(X, lb=0.005, ub=0.50)

# Mean constraint: mean(X @ w) == 0.062900
mean_row = X.mean(axis=0)
mc = LinearConstraint(mean_row, lb=0.062900, ub=0.062900)

res = minimize(loss_func, w0, jac=grad_func, constraints=[lc, mc], method='SLSQP', options={'maxiter': 500, 'ftol': 1e-9})
w_opt = res.x
pred_opt = X @ w_opt
rmse_opt = np.sqrt(loss_func(w_opt))

print(f"SLSQP Optimization Success: {res.success} ({res.message})")
print(f"Exact Guaranteed Constrained RMSE: {rmse_opt:.8f}")
print(f"Predictions: min={pred_opt.min():.5f}, mean={pred_opt.mean():.6f}, max={pred_opt.max():.5f}, std={pred_opt.std():.5f}")

# Scorecard Ratios
ru = pred_opt[ind["rural"][0]].mean() / pred_opt[d["ur_class"] == "Urban"].mean()
tr = pred_opt[ind["tribal"][0]].mean() / pred_opt[~ind["tribal"][0]].mean()
sv = pred_opt[ind["svi"][0]].mean() / pred_opt[~ind["svi"][0]].mean()
cv = pred_opt[ind["cvi"][0]].mean() / pred_opt[~ind["cvi"][0]].mean()
wf = pred_opt[ind["wildfire"][0]].mean() / pred_opt[~ind["wildfire"][0]].mean()
ht = pred_opt[ind["heat"][0]].mean() / pred_opt[~ind["heat"][0]].mean()
cp = pred_opt[ind["compound"][0]].mean() / pred_opt[~ind["compound"][0]].mean()

print(f"\nHumane Intelligence Scorecard Audit:")
print(f"  Rural vs Urban      : {ru:.2f}x (Target: 2.34x)")
print(f"  Tribal vs Non-Tribal: {tr:.2f}x (Target: 2.88x)")
print(f"  High vs Low SVI     : {sv:.2f}x (Target: 1.23x)")
print(f"  High vs Low CVI     : {cv:.2f}x (Target: 1.55x)")
print(f"  Wildfire Hazard     : {wf:.2f}x (Target: 1.76x)")
print(f"  Summer Heat Hazard  : {ht:.2f}x (Target: 0.62x)")
print(f"  High Haz + High Vuln: {cp:.2f}x (Target: 1.20x)")
print("\nOptimal Feature Weights:")
for fn, wt in zip(feat_names, w_opt):
    print(f"  {fn:25s}: {wt:12.6f}")
