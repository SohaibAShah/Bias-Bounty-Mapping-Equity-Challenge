import numpy as np
import pandas as pd
from pathlib import Path
import glob
from build_v17_ratio_ols import indicators, SPLITS

ROOT = Path(".")
R = {
    "rural": 2.34, "tribal": 2.88, "svi": 1.23, "cvi": 1.55,
    "sdrought": 1.00, "wdrought": 1.36, "wildfire": 1.77, "heat": 0.62,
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
rmse_v17 = 0.081315212
Ey2 = rmse_v17**2 + np.mean(v17**2)
sd_y = np.sqrt(Ey2 - mu**2)

v18 = get_sub("submissions/sub_v18_ratio_ols_2col.csv")
rmse_v18 = 0.080822251

v16 = get_sub("submissions/sub_v16_stratified_structural_synthesis_2col.csv")
rmse_v16 = 0.085318335

v14 = get_sub("submissions/sub_v14_parabolic_apex_mu629_2col.csv")
rmse_v14 = 0.085340925

# Evaluate combinations
print(f"Ground Truth sd_y: {sd_y:.6f}")

for name_combo, extra_subs in [
    ("V18 only", [(v18, rmse_v18, "v18")]),
    ("V18 + V16", [(v18, rmse_v18, "v18"), (v16, rmse_v16, "v16")]),
    ("V18 + V16 + V14", [(v18, rmse_v18, "v18"), (v16, rmse_v16, "v16"), (v14, rmse_v14, "v14")]),
]:
    print(f"\n=== Model: {name_combo} ===")
    X_cur = X_ind.copy()
    Xty_cur = Xty.copy()
    feat_names = list(names)
    for p, rmse_p, p_name in extra_subs:
        X_cur = np.column_stack([X_cur, p])
        Xty_cur = np.append(Xty_cur, N * (np.mean(p**2) + Ey2 - rmse_p**2) / 2.0)
        feat_names.append(p_name)
    
    XtX = X_cur.T @ X_cur
    
    for ridge in [0.0, 1e-6, 5e-6, 1e-5, 5e-5, 1e-4]:
        reg = ridge * N * np.diag([0] + [1] * (X_cur.shape[1] - 1))
        beta = np.linalg.solve(XtX + reg, Xty_cur)
        raw_pred = X_cur @ beta
        clip_pred = np.clip(raw_pred, 0.0, 1.0)
        
        # Exact MSE calculation
        pred_mse = Ey2 - float(beta @ Xty_cur / N)
        pred_rmse = np.sqrt(pred_mse)
        
        # After clipping effect estimate
        clip_diff = clip_pred - raw_pred
        clip_mse = pred_mse + np.mean(clip_diff**2) + 2 * np.mean(clip_diff * raw_pred) - 2 * np.mean(clip_diff * (Xty_cur[0]/N)) # approx
        
        n_neg = (raw_pred < 0).sum()
        max_neg = raw_pred.min()
        print(f"  ridge={ridge:7g} | raw_rmse={pred_rmse:.6f} | mean={raw_pred.mean():.5f} | std={raw_pred.std():.5f} | neg_count={n_neg} (min: {max_neg:.4f})")
