import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
import gc
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from src.utils import evaluate_metrics


def train_baseline_ridge_cv(X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, 
                            cat_cols: list, n_splits: int = 5, seed: int = 42):
    """
    Baseline Ridge Linear Regressor using 5-Fold Cross Validation.
    """
    print("\n========== Training Baseline Ridge Regression (5-Fold CV) ==========", flush=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    med = X[num_cols].median().fillna(0)
    X_num = X[num_cols].fillna(med).fillna(0)
    X_test_num = X_test[num_cols].fillna(med).fillna(0)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    
    for fold, (trn_idx, val_idx) in enumerate(kf.split(X_num, y)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_num.iloc[trn_idx])
        X_va = scaler.transform(X_num.iloc[val_idx])
        X_te = scaler.transform(X_test_num)
        
        model = Ridge(alpha=10.0, random_state=seed)
        model.fit(X_tr, y.iloc[trn_idx])
        
        val_pred = np.clip(model.predict(X_va), 0.0, 1.0)
        oof_preds[val_idx] = val_pred
        test_preds += np.clip(model.predict(X_te), 0.0, 1.0) / n_splits
        
    metrics = evaluate_metrics(y, oof_preds)
    print(f"--> Baseline Ridge OOF -> RMSE: {metrics['rmse']:.5f} | MAE: {metrics['mae']:.5f} | R2: {metrics['r2']:.5f}", flush=True)
    gc.collect()
    return oof_preds, test_preds, metrics


def train_lgb_cv(X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, 
                 cat_cols: list, n_splits: int = 5, seed: int = 42):
    """
    LightGBM Gradient Boosted Regressor with 5-Fold Cross Validation.
    """
    print("\n========== Training LightGBM Regressor (5-Fold CV) ==========", flush=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'learning_rate': 0.06,
        'num_leaves': 31,
        'max_depth': 6,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'min_child_samples': 20,
        'n_estimators': 300,
        'random_state': seed,
        'verbose': -1,
        'n_jobs': 1
    }
    
    feature_importances = pd.DataFrame(index=X.columns)
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
        
        fold_params = params.copy()
        fold_params['random_state'] = seed + fold
        model = lgb.LGBMRegressor(**fold_params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)]
        )
        
        val_pred = np.clip(model.predict(X_val), 0.0, 1.0)
        oof_preds[val_idx] = val_pred
        
        fold_metrics = evaluate_metrics(y_val, val_pred)
        print(f"LGB Fold {fold+1} -> RMSE: {fold_metrics['rmse']:.5f} | MAE: {fold_metrics['mae']:.5f} (Best Iter: {getattr(model, 'best_iteration_', 'N/A')})", flush=True)
        
        test_preds += np.clip(model.predict(X_test), 0.0, 1.0) / n_splits
        feature_importances[f'fold_{fold+1}'] = model.feature_importances_
        gc.collect()
        
    metrics = evaluate_metrics(y, oof_preds)
    print(f"==> LightGBM Overall OOF -> RMSE: {metrics['rmse']:.5f} | MAE: {metrics['mae']:.5f} | R2: {metrics['r2']:.5f}", flush=True)
    
    feature_importances['mean_importance'] = feature_importances.mean(axis=1)
    gc.collect()
    return oof_preds, test_preds, metrics, feature_importances


def train_xgb_cv(X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, 
                 cat_cols: list, n_splits: int = 5, seed: int = 42):
    """
    XGBoost Regressor (histogram-based) with 5-Fold Cross Validation.
    """
    print("\n========== Training XGBoost Regressor (Hist, 5-Fold CV) ==========", flush=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    
    X_xgb = X.copy()
    X_test_xgb = X_test.copy()
    for col in cat_cols:
        X_xgb[col] = X_xgb[col].cat.codes.astype(int)
        X_test_xgb[col] = X_test_xgb[col].cat.codes.astype(int)
        
    params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'tree_method': 'hist',
        'device': 'cpu',
        'n_jobs': 1,
        'learning_rate': 0.06,
        'max_depth': 5,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': seed,
        'n_estimators': 300,
        'early_stopping_rounds': 40
    }
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_xgb, y)):
        X_tr, y_tr = X_xgb.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X_xgb.iloc[val_idx], y.iloc[val_idx]
        
        fold_params = params.copy()
        fold_params['random_state'] = seed + fold
        model = xgb.XGBRegressor(**fold_params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            verbose=False
        )
        
        val_pred = np.clip(model.predict(X_va), 0.0, 1.0)
        oof_preds[val_idx] = val_pred
        
        fold_metrics = evaluate_metrics(y_va, val_pred)
        print(f"XGB Fold {fold+1} -> RMSE: {fold_metrics['rmse']:.5f} | MAE: {fold_metrics['mae']:.5f} (Best Iter: {getattr(model, 'best_iteration', 'N/A')})", flush=True)
        
        test_preds += np.clip(model.predict(X_test_xgb), 0.0, 1.0) / n_splits
        gc.collect()
        
    metrics = evaluate_metrics(y, oof_preds)
    print(f"==> XGBoost Overall OOF -> RMSE: {metrics['rmse']:.5f} | MAE: {metrics['mae']:.5f} | R2: {metrics['r2']:.5f}", flush=True)
    gc.collect()
    return oof_preds, test_preds, metrics


def train_catboost_cv(X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, 
                      cat_cols: list, n_splits: int = 5, seed: int = 42):
    """
    CatBoost Regressor with native categorical feature support, strict reproducible seed, and 5-Fold CV.
    """
    print("\n========== Training CatBoost Regressor (5-Fold CV) ==========", flush=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    
    X_cb = X.copy()
    X_test_cb = X_test.copy()
    for col in cat_cols:
        X_cb[col] = X_cb[col].fillna("MISSING").astype(str)
        X_test_cb[col] = X_test_cb[col].fillna("MISSING").astype(str)
        
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_cb, y)):
        X_tr, y_tr = X_cb.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X_cb.iloc[val_idx], y.iloc[val_idx]
        
        model = CatBoostRegressor(
            loss_function='RMSE',
            eval_metric='RMSE',
            iterations=250,
            learning_rate=0.06,
            depth=5,
            random_seed=seed + fold,
            verbose=False,
            thread_count=1,
            early_stopping_rounds=40
        )
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            cat_features=cat_cols,
            verbose=False
        )
        
        val_pred = np.clip(model.predict(X_va), 0.0, 1.0)
        oof_preds[val_idx] = val_pred
        
        fold_metrics = evaluate_metrics(y_va, val_pred)
        print(f"CatBoost Fold {fold+1} -> RMSE: {fold_metrics['rmse']:.5f} | MAE: {fold_metrics['mae']:.5f} (Best Iter: {getattr(model, 'get_best_iteration', lambda: 'N/A')()})", flush=True)
        
        test_preds += np.clip(model.predict(X_test_cb), 0.0, 1.0) / n_splits
        del model
        gc.collect()
        
    metrics = evaluate_metrics(y, oof_preds)
    print(f"==> CatBoost Overall OOF -> RMSE: {metrics['rmse']:.5f} | MAE: {metrics['mae']:.5f} | R2: {metrics['r2']:.5f}", flush=True)
    gc.collect()
    return oof_preds, test_preds, metrics

