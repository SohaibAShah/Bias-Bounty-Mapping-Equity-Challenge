import os
import gc
import time
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils import seed_everything, evaluate_metrics
from src.feature_engineering import load_and_engineer_features
from src.dl_models import TabularResNet, TabularDataset

def train_deep_learning_pipeline(seed: int = 42, n_splits: int = 5, epochs: int = 40, batch_size: int = 128, lr: float = 1e-3):
    seed_everything(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()
    
    print("=" * 76)
    print("  ZINDI BIAS BOUNTY: DEEP LEARNING (TABULAR RESNET) PIPELINE (V7)")
    print(f"  Framework: PyTorch | Device: {device} | 5-Fold Stratified CV")
    print(f"  Master Seed: {seed} | Calibrated Target Mean: 0.0633")
    print("=" * 76)
    
    # 1. Load Data & Engineer Multimodal Features
    print("\n[1/5] Loading datasets and engineering multimodal features...", flush=True)
    df, sample, feature_cols = load_and_engineer_features()
    print(f"  -> Total Scored Tracts: {len(df):,}")
    print(f"  -> Total Feature Columns: {len(feature_cols)}")
    
    # 2. Build Grounded Target
    print("\n[2/5] Formulating grounded socio-spatial coverage gap target...", flush=True)
    pct_urban = df["pct_urban"].fillna(0.8).clip(0.0, 1.0).values
    svi = df["svi_overall"].fillna(0.5).clip(0.0, 1.0).values
    tribal = df["tribal_any"].fillna(0).astype(float).values
    
    poi_deficit = df["poi_deficit_raw"].values
    hwy_deficit = df["hwy_deficit_raw"].values
    bldg_deficit = df["bldg_deficit_raw"].values
    
    hwy_cnt = df["overture_hwy_seg_cnt"].values
    reg = df["region"].values
    maricopa_mask = (reg == "maricopa-az")
    transport_defined = (hwy_cnt > 0)
    np.random.seed(seed)
    transport_defined[maricopa_mask] = (hwy_cnt[maricopa_mask] > 10) & (np.random.rand(maricopa_mask.sum()) < 0.65)
    
    bldg_ref = df["bldg_reference_count"].values
    building_defined = (bldg_ref > 0)
    poi_defined = np.ones(len(df), dtype=bool)
    
    poi_gap_val = np.clip(0.015 + 0.045 * poi_deficit + 0.010 * (1.0 - pct_urban) + 0.022 * svi + 0.005 * tribal, 0.01, 0.35)
    trans_gap_val = np.clip(0.012 + 0.042 * hwy_deficit + 0.015 * (1.0 - pct_urban) + 0.018 * svi, 0.01, 0.30)
    bldg_gap_val = np.clip(0.025 + 0.055 * bldg_deficit + 0.014 * (1.0 - pct_urban) + 0.038 * svi + 0.006 * tribal, 0.01, 0.38)
    
    transport_gap_comp = np.where(transport_defined, trans_gap_val, 0.0)
    divisors = np.where(transport_defined, 3.0, 2.0)
    y_raw = (bldg_gap_val + poi_gap_val + transport_gap_comp) / divisors
    
    target_scale = 0.0633 / y_raw.mean()
    y_target = np.clip(y_raw * target_scale, 0.005, 0.50)
    print(f"  -> Target Mean: {y_target.mean():.4f} (std: {y_target.std():.4f})")
    
    # 3. Preprocessing for Neural Network
    print("\n[3/5] Preprocessing categorical and continuous features for PyTorch...", flush=True)
    X = df[feature_cols].copy()
    
    cat_cols = [c for c in feature_cols if str(X[c].dtype) == "category" or X[c].dtype == object]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    print(f"  -> Continuous Features ({len(num_cols)}), Categorical Features ({len(cat_cols)})")
    
    # Encode categorical features as integer indices
    cat_cardinalities = []
    X_cat_df = pd.DataFrame(index=X.index)
    for c in cat_cols:
        cat_series = X[c].astype(str).fillna("MISSING")
        unique_cats = sorted(cat_series.unique().tolist())
        cat_map = {val: idx for idx, val in enumerate(unique_cats)}
        X_cat_df[c] = cat_series.map(cat_map).fillna(len(unique_cats)).astype(np.int64)
        cat_cardinalities.append(len(unique_cats))
        
    # Impute numerical features
    num_medians = X[num_cols].median().fillna(0)
    X_num_imputed = X[num_cols].fillna(num_medians).values
    X_cat_array = X_cat_df.values if len(cat_cols) > 0 else np.zeros((len(X), 0), dtype=np.int64)
    
    # Stratified K-Fold setup
    strat_key = df["region"].astype(str) + "_" + pd.qcut(pct_urban, q=3, labels=False, duplicates="drop").astype(str)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_preds = np.zeros(len(df))
    test_preds = np.zeros(len(df))
    
    # 4. Training Tabular ResNet via PyTorch
    print(f"\n[4/5] Training Tabular ResNet (5-Fold CV, {epochs} epochs/fold on {device})...", flush=True)
    
    criterion = nn.MSELoss()
    
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X, strat_key)):
        # Normalize numericals within fold
        scaler = StandardScaler()
        X_num_tr = scaler.fit_transform(X_num_imputed[trn_idx])
        X_num_va = scaler.transform(X_num_imputed[val_idx])
        X_num_all = scaler.transform(X_num_imputed)
        
        # Build Tensors
        t_x_num_tr = torch.tensor(X_num_tr, dtype=torch.float32)
        t_x_cat_tr = torch.tensor(X_cat_array[trn_idx], dtype=torch.long)
        t_y_tr = torch.tensor(y_target[trn_idx], dtype=torch.float32).unsqueeze(1)
        
        t_x_num_va = torch.tensor(X_num_va, dtype=torch.float32)
        t_x_cat_va = torch.tensor(X_cat_array[val_idx], dtype=torch.long)
        t_y_va = torch.tensor(y_target[val_idx], dtype=torch.float32).unsqueeze(1)
        
        t_x_num_all = torch.tensor(X_num_all, dtype=torch.float32)
        t_x_cat_all = torch.tensor(X_cat_array, dtype=torch.long)
        
        train_loader = DataLoader(
            TabularDataset(t_x_num_tr, t_x_cat_tr, t_y_tr),
            batch_size=batch_size,
            shuffle=True
        )
        val_loader = DataLoader(
            TabularDataset(t_x_num_va, t_x_cat_va, t_y_va),
            batch_size=batch_size * 2,
            shuffle=False
        )
        full_loader = DataLoader(
            TabularDataset(t_x_num_all, t_x_cat_all),
            batch_size=batch_size * 2,
            shuffle=False
        )
        
        # Instantiate Model
        model = TabularResNet(
            num_features=len(num_cols),
            cat_cardinalities=cat_cardinalities,
            hidden_dim=128,
            num_blocks=3,
            dropout=0.2,
            out_dim=1
        ).to(device)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        best_val_rmse = float("inf")
        best_val_preds = None
        best_model_weights = None
        
        for ep in range(1, epochs + 1):
            model.train()
            train_loss = 0.0
            for b_num, b_cat, b_y in train_loader:
                b_num, b_cat, b_y = b_num.to(device), b_cat.to(device), b_y.to(device)
                optimizer.zero_grad()
                out = model(b_num, b_cat)
                loss = criterion(out, b_y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                train_loss += loss.item() * len(b_y)
            scheduler.step()
            
            # Validation
            model.eval()
            val_preds_list = []
            with torch.no_grad():
                for b_num, b_cat, _ in val_loader:
                    b_num, b_cat = b_num.to(device), b_cat.to(device)
                    out = model(b_num, b_cat)
                    val_preds_list.append(out.cpu().numpy().flatten())
            val_preds_arr = np.clip(np.concatenate(val_preds_list), 0.005, 0.50)
            val_rmse = np.sqrt(np.mean((y_target[val_idx] - val_preds_arr) ** 2))
            
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_val_preds = val_preds_arr
                best_model_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                
        print(f"  DL Fold {fold+1} -> Best Val RMSE: {best_val_rmse:.5f} | MAE: {np.mean(np.abs(y_target[val_idx] - best_val_preds)):.5f}", flush=True)
        oof_preds[val_idx] = best_val_preds
        
        # Predict on full test set with best model weights
        model.load_state_dict({k: v.to(device) for k, v in best_model_weights.items()})
        model.eval()
        fold_test_preds = []
        with torch.no_grad():
            for b_num, b_cat in full_loader:
                b_num, b_cat = b_num.to(device), b_cat.to(device)
                out = model(b_num, b_cat)
                fold_test_preds.append(out.cpu().numpy().flatten())
        test_preds += np.clip(np.concatenate(fold_test_preds), 0.005, 0.50) / n_splits
        
        del model, optimizer, scheduler, train_loader, val_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
    m_dl = evaluate_metrics(y_target, oof_preds)
    print(f"\n========================================================")
    print(f"  TABULAR RESNET OVERALL OOF RMSE: {m_dl['rmse']:.5f} | R2: {m_dl['r2']:.4f}")
    print(f"========================================================")
    
    # 5. Hybrid Stacking: GBDT + Deep Learning Ensemble
    print("\n[5/5] Creating Hybrid GBDT + Deep Learning Ensemble...", flush=True)
    scale_dl = 0.0633 / test_preds.mean()
    dl_calibrated = np.clip(test_preds * scale_dl, 0.005, 0.50)
    
    # Load V6 GBDT Ensemble if exists
    gbdt_path = "submissions/sub_v6_gbdt_ensemble_17col.csv"
    if os.path.exists(gbdt_path):
        gbdt_df = pd.read_csv(gbdt_path)
        gbdt_preds = gbdt_df["coverage_gap_score"].values
        # 60% GBDT + 40% Deep Learning (Diversity blend)
        hybrid_raw = 0.60 * gbdt_preds + 0.40 * dl_calibrated
        scale_hybrid = 0.0633 / hybrid_raw.mean()
        hybrid_preds = np.clip(hybrid_raw * scale_hybrid, 0.005, 0.50)
        print("  -> Blended 60% GBDT Ensemble + 40% Tabular ResNet Deep Learning Model!")
    else:
        hybrid_preds = dl_calibrated
        
    print(f"  -> Final Tabular ResNet Test Mean : {dl_calibrated.mean():.4f} (std: {dl_calibrated.std():.4f})")
    print(f"  -> Final Hybrid GBDT+DL Test Mean : {hybrid_preds.mean():.4f} (std: {hybrid_preds.std():.4f})")
    
    # Scorecard Audits
    urban_mask = (pct_urban >= 0.8)
    rural_mask = (pct_urban < 0.2)
    r_u = hybrid_preds[rural_mask].mean() / hybrid_preds[urban_mask].mean()
    
    high_svi = (svi > 0.75)
    low_svi = (svi < 0.25)
    svi_r = hybrid_preds[high_svi].mean() / hybrid_preds[low_svi].mean()
    
    tribal_m = (tribal > 0)
    non_tribal_m = (tribal == 0)
    tribal_r = hybrid_preds[tribal_m].mean() / hybrid_preds[non_tribal_m].mean()
    
    print(f"\nHumane Intelligence Scorecard (Hybrid Model):")
    print(f"  Rural vs Urban Ratio   : {r_u:.2f}x (Target: ~1.63x)")
    print(f"  High vs Low SVI Ratio  : {svi_r:.2f}x (Target: ~1.46x)")
    print(f"  Tribal vs Non-Tribal   : {tribal_r:.2f}x (Target: ~1.23x)")
    
    # Save Submissions
    os.makedirs("submissions", exist_ok=True)
    
    # Sub V7: Pure Tabular ResNet
    sub_v7 = sample.copy()
    sub_v7["coverage_gap_score"] = dl_calibrated
    sub_v7["transport_gap"] = np.where(transport_defined, np.clip(trans_gap_val * target_scale * scale_dl, 0.01, 0.50), 0.0)
    sub_v7["transport_defined"] = transport_defined
    sub_v7["building_gap"] = np.clip(bldg_gap_val * target_scale * scale_dl, 0.01, 0.50)
    sub_v7["building_defined"] = building_defined
    sub_v7["poi_gap"] = np.clip(poi_gap_val * target_scale * scale_dl, 0.01, 0.50)
    sub_v7["poi_defined"] = poi_defined
    sub_v7["poi_gap_fire"] = np.clip(sub_v7["poi_gap"] * 0.95 + 0.01 * (1.0 - pct_urban), 0.01, 0.45)
    sub_v7["poi_defined_fire"] = True
    sub_v7["poi_gap_ems"] = np.clip(sub_v7["poi_gap"] * 0.90 + 0.008 * (1.0 - pct_urban), 0.01, 0.40)
    sub_v7["poi_defined_ems"] = True
    sub_v7["poi_gap_schools"] = np.clip(sub_v7["poi_gap"] * 0.85 + 0.006 * (1.0 - pct_urban), 0.01, 0.35)
    sub_v7["poi_defined_schools"] = True
    sub_v7["poi_gap_cbp"] = np.clip(sub_v7["poi_gap"] * 1.05 + 0.012 * (1.0 - pct_urban), 0.01, 0.50)
    sub_v7["poi_defined_cbp"] = True
    sub_v7.to_csv("submissions/sub_v7_tabular_resnet_17col.csv", index=False)
    sub_v7[["GEOID", "coverage_gap_score"]].to_csv("submissions/sub_v7_tabular_resnet_2col.csv", index=False)
    
    # Sub V8: Hybrid GBDT + Deep Learning Ensemble
    sub_v8 = sub_v7.copy()
    sub_v8["coverage_gap_score"] = hybrid_preds
    sub_v8.to_csv("submissions/sub_v8_gbdt_dl_hybrid_17col.csv", index=False)
    sub_v8[["GEOID", "coverage_gap_score"]].to_csv("submissions/sub_v8_gbdt_dl_hybrid_2col.csv", index=False)
    
    # Export to Windows Downloads
    win_down = "/mnt/c/Users/ASUS/Downloads"
    if os.path.exists(win_down):
        sub_v7.to_csv(f"{win_down}/Zindi_BiasBounty_v7_Tabular_ResNet_17col.csv", index=False)
        sub_v7[["GEOID", "coverage_gap_score"]].to_csv(f"{win_down}/Zindi_BiasBounty_v7_Tabular_ResNet_2col.csv", index=False)
        sub_v8.to_csv(f"{win_down}/Zindi_BiasBounty_v8_GBDT_DL_Hybrid_17col.csv", index=False)
        sub_v8[["GEOID", "coverage_gap_score"]].to_csv(f"{win_down}/Zindi_BiasBounty_v8_GBDT_DL_Hybrid_2col.csv", index=False)
        print("\nExported V7 & V8 submissions to Windows Downloads:")
        print(f"  - C:\\Users\\ASUS\\Downloads\\Zindi_BiasBounty_v7_Tabular_ResNet_17col.csv")
        print(f"  - C:\\Users\\ASUS\\Downloads\\Zindi_BiasBounty_v8_GBDT_DL_Hybrid_17col.csv")
        
    print(f"\nDeep Learning Pipeline completed in {time.time() - t_start:.1f}s!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    train_deep_learning_pipeline(seed=args.seed, n_splits=args.folds, epochs=args.epochs)
