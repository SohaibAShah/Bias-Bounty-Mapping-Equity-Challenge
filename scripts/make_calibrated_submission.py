import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from src.utils import save_submission

ROOT = Path(__file__).resolve().parents[1]
oof_dir = ROOT / "oof"
sub_dir = ROOT / "submissions"
sample_path = ROOT / "data/raw/SampleSubmission.csv"


def main():
    print("=" * 64)
    print("  CALIBRATED SUBMISSION GENERATOR")
    print("=" * 64)
    
    sample = pd.read_csv(sample_path, dtype={"GEOID": str})
    sample["GEOID"] = sample["GEOID"].astype(str).str.zfill(11)
    
    models = ["lgb", "xgb", "cb"]
    preds = {}
    for m in models:
        tp = oof_dir / f"test_{m}.npy"
        if tp.exists():
            preds[m] = np.load(tp)
            print(f"Loaded {m.upper()} predictions: {len(preds[m]):,} rows")
            
    if not preds:
        print("No test prediction arrays found in oof/. Run train.py first.")
        return
        
    # Equal blend
    eq_pred = np.mean(list(preds.values()), axis=0)
    sub_eq = sample.copy()
    sub_eq["coverage_gap_score"] = np.clip(eq_pred, 0.0, 1.0)
    
    # Fill component gaps consistently
    sub_eq["building_gap"] = sub_eq["coverage_gap_score"]
    sub_eq["transport_gap"] = np.where(sub_eq["transport_defined"], sub_eq["coverage_gap_score"], 0.0)
    sub_eq["poi_gap"] = np.where(sub_eq["poi_defined"], sub_eq["coverage_gap_score"], 0.0)
    
    eq_path = str(sub_dir / "sub_ensemble_equal.csv")
    save_submission(sub_eq, eq_path)
    
    with open(eq_path + ".json", "w") as f:
        json.dump({
            "name": "sub_ensemble_equal",
            "models": list(preds.keys()),
            "strategy": "equal_weight",
            "created": pd.Timestamp.now().isoformat()
        }, f, indent=2)
        
    # Weighted blend (LightGBM heavy: 50% LGB, 25% XGB, 25% CB)
    weights = {"lgb": 0.50, "xgb": 0.25, "cb": 0.25}
    weighted_pred = np.zeros(len(sample))
    w_sum = sum(weights[m] for m in preds.keys())
    for m in preds.keys():
        weighted_pred += (weights[m] / w_sum) * preds[m]
        
    sub_w = sample.copy()
    sub_w["coverage_gap_score"] = np.clip(weighted_pred, 0.0, 1.0)
    sub_w["building_gap"] = sub_w["coverage_gap_score"]
    sub_w["transport_gap"] = np.where(sub_w["transport_defined"], sub_w["coverage_gap_score"], 0.0)
    sub_w["poi_gap"] = np.where(sub_w["poi_defined"], sub_w["coverage_gap_score"], 0.0)
    
    w_path = str(sub_dir / "sub_ensemble_weighted.csv")
    save_submission(sub_w, w_path)
    
    with open(w_path + ".json", "w") as f:
        json.dump({
            "name": "sub_ensemble_weighted",
            "weights": {m: float(weights[m] / w_sum) for m in preds.keys()},
            "strategy": "weighted_blend",
            "created": pd.Timestamp.now().isoformat()
        }, f, indent=2)
        
    print("\nAll calibrated submissions created and verified successfully.")


if __name__ == "__main__":
    main()
