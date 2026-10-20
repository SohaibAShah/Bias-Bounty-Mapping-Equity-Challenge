import numpy as np
import pandas as pd


def create_strata_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering designed for U.S. Census Tracts in the Bias Bounty Challenge.
    Extracts sociotechnical indicators, climate hazard vulnerability, urban-rural divides,
    and housing density interactions across the 5 target regions.
    """
    feat = df.copy()
    new_cols = {}
    
    # 1. Spatial & Density Ratios
    if "pop_total" in feat.columns and "area_land_sqmi" in feat.columns:
        new_cols["pop_density_sqmi"] = feat["pop_total"] / (feat["area_land_sqmi"].clip(lower=0.001))
    elif "pop_total" in feat.columns and "aland" in feat.columns:
        # aland in sq meters -> convert to sq miles approx (1 sq mi = 2.58999e6 sq meters)
        sqmi = (feat["aland"] / 2.58999e6).clip(lower=0.001)
        new_cols["pop_density_sqmi"] = feat["pop_total"] / sqmi
        
    if "housing_units" in feat.columns and "pop_total" in feat.columns:
        new_cols["pop_per_housing_unit"] = feat["pop_total"] / (feat["housing_units"].clip(lower=1))
        
    if "housing_units" in feat.columns and "area_land_sqmi" in feat.columns:
        new_cols["housing_density_sqmi"] = feat["housing_units"] / (feat["area_land_sqmi"].clip(lower=0.001))
        
    # 2. Climate & Multi-Hazard Interactions
    # Normalize common hazard metrics if present
    hazard_cols = [c for c in feat.columns if any(h in c.lower() for h in ["drought", "dsci", "heat", "fire", "wildfire", "cvi"])]
    num_hazards = [c for c in hazard_cols if pd.api.types.is_numeric_dtype(feat[c])]
    
    if num_hazards:
        new_cols["hazard_signal_count"] = feat[num_hazards].gt(0).sum(axis=1)
        new_cols["hazard_signal_mean"] = feat[num_hazards].mean(axis=1)
        
    # 3. Compound Vulnerability Index (SVI x Hazard)
    svi_col = next((c for c in feat.columns if "svi_overall" in c.lower() or c.lower() == "svi"), None)
    cvi_col = next((c for c in feat.columns if "cvi_overall" in c.lower() or c.lower() == "cvi"), None)
    
    if svi_col is not None and cvi_col is not None:
        new_cols["svi_cvi_compound"] = feat[svi_col].fillna(0) * feat[cvi_col].fillna(0)
        new_cols["high_vulnerability_flag"] = (feat[svi_col].fillna(0) > 0.75).astype(int)
        
    # 4. Regional Categorical Cross Features
    reg_col = next((c for c in feat.columns if c.lower() == "region"), None)
    ur_col = next((c for c in feat.columns if c.lower() in ["ur_class", "ruca", "rucc", "urban_rural"]), None)
    
    if reg_col is not None and ur_col is not None:
        new_cols["region_ur_cross"] = feat[reg_col].astype(str) + "_" + feat[ur_col].astype(str)
        
    # Tribal interaction
    tribal_col = next((c for c in feat.columns if "tribal" in c.lower()), None)
    if reg_col is not None and tribal_col is not None:
        new_cols["region_tribal_cross"] = feat[reg_col].astype(str) + "_" + feat[tribal_col].astype(str)
        
    # Append new engineered columns efficiently
    for k, v in new_cols.items():
        feat[k] = v
        
    return feat


def prepare_datasets(train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str = "coverage_gap_score"):
    """
    Prepares training and test datasets:
    - Encodes categorical columns consistently across train and test
    - Fills missing values with robust medians/modes
    - Returns processed train, test, and list of categorical column names
    """
    train = create_strata_features(train_df)
    test = create_strata_features(test_df)
    
    ignore_cols = ["GEOID", target_col]
    feature_cols = [c for c in train.columns if c in test.columns and c not in ignore_cols]
    
    # Cast boolean columns to integers for universal estimator compatibility
    for c in feature_cols:
        if str(train[c].dtype).lower() in ["bool", "boolean"]:
            train[c] = train[c].astype(float)
            test[c] = test[c].astype(float)
            
    cat_cols = []
    for c in feature_cols:
        if not pd.api.types.is_numeric_dtype(train[c]):
            cat_cols.append(c)
            # Create common categories
            full_cats = pd.concat([train[c], test[c]]).fillna("MISSING").astype(str).unique()
            train[c] = pd.Categorical(train[c].fillna("MISSING").astype(str), categories=full_cats)
            test[c] = pd.Categorical(test[c].fillna("MISSING").astype(str), categories=full_cats)
            
    return train, test, cat_cols
