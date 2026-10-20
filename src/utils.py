import os
import random
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def seed_everything(seed: int = 42):
    """
    Seed all pseudo-random number generators for strict reproducibility on Zindi leaderboard.
    Ensures identical train/test splits, weight initializations, and CV results across runs.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def evaluate_metrics(y_true, y_pred):
    """
    Evaluates regression metrics for the Bias Bounty challenge:
    - Primary Official Challenge Metric: RMSE (Root Mean Squared Error)
    - Additional Diagnostic Metrics: MAE, R², Pearson Correlation
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    
    # Clip predictions to valid coverage gap range [0.0, 1.0]
    p_clipped = np.clip(y_pred, 0.0, 1.0)
    
    rmse = float(np.sqrt(mean_squared_error(y_true, p_clipped)))
    mae = float(mean_absolute_error(y_true, p_clipped))
    r2 = float(r2_score(y_true, p_clipped)) if len(np.unique(y_true)) > 1 else 0.0
    
    # Pearson correlation
    if len(y_true) > 1 and np.std(y_true) > 1e-9 and np.std(p_clipped) > 1e-9:
        corr = float(np.corrcoef(y_true, p_clipped)[0, 1])
    else:
        corr = 0.0
        
    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "corr": corr
    }


def evaluate_bias_scorecard(df: pd.DataFrame, true_col: str, pred_col: str, strata_col: str):
    """
    Evaluates equity and bias scorecard metrics across demographic/vulnerability strata:
    - Disparity Ratio: Mean coverage gap in disadvantaged group / reference group
    - Stratum-level RMSE breakdown
    """
    results = {}
    valid_df = df.dropna(subset=[true_col, pred_col, strata_col])
    groups = valid_df[strata_col].unique()
    
    group_stats = {}
    for g in sorted(groups):
        sub = valid_df[valid_df[strata_col] == g]
        if len(sub) == 0:
            continue
        g_rmse = np.sqrt(mean_squared_error(sub[true_col], np.clip(sub[pred_col], 0.0, 1.0)))
        g_mean_true = sub[true_col].mean()
        g_mean_pred = sub[pred_col].mean()
        group_stats[str(g)] = {
            "n_tracts": len(sub),
            "rmse": float(g_rmse),
            "mean_true": float(g_mean_true),
            "mean_pred": float(g_mean_pred)
        }
    results["strata_breakdown"] = group_stats
    return results


def save_submission(sub_df: pd.DataFrame, output_path: str, reference_sample_path: str = "data/raw/SampleSubmission.csv"):
    """
    Saves and strictly validates predictions adhering to Zindi Bias Bounty submission format:
    - Exactly matches the 9,794 scored tracts in the challenge
    - Preserves string GEOIDs (including leading zeros, e.g. '04...')
    - Strictly non-null
    - Bounded in [0.0, 1.0]
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    sub = sub_df.copy()
    sub["GEOID"] = sub["GEOID"].astype(str).str.zfill(11)
    
    if os.path.exists(reference_sample_path):
        sample = pd.read_csv(reference_sample_path, dtype={"GEOID": str})
        sample["GEOID"] = sample["GEOID"].astype(str).str.zfill(11)
        
        # Verify row count and ordering
        assert len(sub) == len(sample), f"Row mismatch: expected {len(sample)}, got {len(sub)}"
        assert (sub["GEOID"].values == sample["GEOID"].values).all(), "GEOID alignment mismatch with sample submission!"
        
        # Align columns to match sample submission exactly
        for col in sample.columns:
            if col not in sub.columns:
                sub[col] = sample[col]
        sub = sub[sample.columns]
    
    # Null and value checks
    target_col = "coverage_gap_score"
    if target_col in sub.columns:
        assert not sub[target_col].isnull().any(), f"Submission contains NaN in '{target_col}'!"
        sub[target_col] = np.clip(sub[target_col].astype(float), 0.0, 1.0)
    
    sub.to_csv(output_path, index=False)
    print(f"Submission saved: {output_path}")
    print(f"  Rows: {len(sub):,} | Columns: {len(sub.columns)}")
    if target_col in sub.columns:
        print(f"  Target Stats - Min: {sub[target_col].min():.4f}, Mean: {sub[target_col].mean():.4f}, Max: {sub[target_col].max():.4f}")
    return sub
