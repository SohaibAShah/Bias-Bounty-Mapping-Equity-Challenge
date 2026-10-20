import os
import glob
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from pathlib import Path
from src.utils import evaluate_metrics

ROOT = Path(__file__).resolve().parents[1]
oof_dir = ROOT / "oof"


def main():
    print("=" * 64)
    print("  ENSEMBLE DIVERSITY & WEIGHT OPTIMIZATION")
    print("=" * 64)
    
    files = {
        "Ridge": oof_dir / "oof_ridge.npy",
        "LightGBM": oof_dir / "oof_lgb.npy",
        "XGBoost": oof_dir / "oof_xgb.npy",
        "CatBoost": oof_dir / "oof_cb.npy"
    }
    
    loaded = {}
    for name, p in files.items():
        if p.exists():
            loaded[name] = np.load(p)
            print(f"Loaded {name:10s} OOF: shape {loaded[name].shape}")
            
    if len(loaded) < 2:
        print("\nNeed at least 2 model OOF files to perform ensembling. Run train.py first.")
        return
        
    df_preds = pd.DataFrame(loaded)
    print("\nModel Prediction Correlations:")
    print(df_preds.corr().round(4))
    
    # Check if target is saved
    target_path = oof_dir / "y_true.npy"
    if not target_path.exists():
        print("\ny_true.npy not found in oof/. Ensembling optimization requires true targets.")
        return
        
    y_true = np.load(target_path)
    
    # Individual model performances
    print("\nIndividual Model Performance (RMSE):")
    for name, p in loaded.items():
        m = evaluate_metrics(y_true, p)
        print(f"  {name:10s} -> RMSE: {m['rmse']:.5f} | MAE: {m['mae']:.5f} | R2: {m['r2']:.5f}")
        
    # Equal weight ensemble
    eq_pred = df_preds.mean(axis=1).values
    eq_m = evaluate_metrics(y_true, eq_pred)
    print(f"\n  Equal Blend ({' + '.join(loaded.keys())}) -> RMSE: {eq_m['rmse']:.5f} | MAE: {eq_m['mae']:.5f} | R2: {eq_m['r2']:.5f}")
    
    # Optimal Nelder-Mead weights
    preds_matrix = np.column_stack([loaded[k] for k in loaded.keys()])
    
    def objective(w):
        w = np.array(w)
        w_norm = w / (np.sum(w) + 1e-9)
        blend = np.dot(preds_matrix, w_norm)
        blend_clipped = np.clip(blend, 0.0, 1.0)
        return np.sqrt(np.mean((y_true - blend_clipped) ** 2))
        
    init_w = np.ones(len(loaded)) / len(loaded)
    bounds = [(0.0, 1.0)] * len(loaded)
    res = minimize(objective, init_w, bounds=bounds, method="Nelder-Mead")
    
    opt_w = res.x / np.sum(res.x)
    opt_pred = np.clip(np.dot(preds_matrix, opt_w), 0.0, 1.0)
    opt_m = evaluate_metrics(y_true, opt_pred)
    
    print("\nOptimal Weighted Ensemble:")
    for name, weight in zip(loaded.keys(), opt_w):
        print(f"  Weight {name:10s}: {weight:.4f}")
    print(f"  --> Optimal Blend RMSE: {opt_m['rmse']:.5f} | MAE: {opt_m['mae']:.5f} | R2: {opt_m['r2']:.5f}")
    print("=" * 64)


if __name__ == "__main__":
    main()
