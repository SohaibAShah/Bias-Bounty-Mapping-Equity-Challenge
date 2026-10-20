import os
import glob
import numpy as np
import pandas as pd
from typing import Tuple, List

def load_and_engineer_features(data_dir: str = "data/raw") -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Loads all regional strata tables, census ACS housing, and extracted Overture features.
    Computes domain-specific geospatial deficit ratios and vulnerability interactions.
    Returns:
        df: Feature DataFrame aligned with SampleSubmission.csv (9,794 rows)
        sample: Original SampleSubmission.csv
        feature_cols: List of numeric/categorical feature column names for modeling
    """
    sample_path = os.path.join(data_dir, "SampleSubmission.csv")
    sample = pd.read_csv(sample_path)
    sample["GEOID"] = sample["GEOID"].astype(str).str.split(".").str[0].str.zfill(11)
    
    # 1. Load region strata tables (228 columns)
    strata_files = sorted(glob.glob(os.path.join(data_dir, "*-strata-tract-table.csv")))
    dfs = []
    for f in strata_files:
        rname = os.path.basename(f).replace("-strata-tract-table.csv", "")
        df_reg = pd.read_csv(f, low_memory=False).copy()
        df_reg["GEOID"] = df_reg["GEOID"].astype(str).str.split(".").str[0].str.zfill(11)
        df_reg["region"] = rname
        dfs.append(df_reg)
    strata = pd.concat(dfs, ignore_index=True)
    
    # Merge sample with strata on GEOID
    m = sample[["GEOID", "region"]].merge(strata.drop(columns=["region"], errors="ignore"), on="GEOID", how="left")
    
    # 2. Load ACS housing
    housing_files = sorted(glob.glob(os.path.join(data_dir, "*-census-acs-housing.csv")))
    if housing_files:
        h_dfs = [pd.read_csv(hf, low_memory=False) for hf in housing_files]
        all_housing = pd.concat(h_dfs, ignore_index=True)
        all_housing["GEOID"] = all_housing["GEOID"].astype(str).str.split(".").str[0].str.zfill(11)
        all_housing = all_housing.drop_duplicates(subset=["GEOID"])
        housing_cols = [c for c in all_housing.columns if c != "GEOID" and c not in m.columns]
        if housing_cols:
            m = m.merge(all_housing[["GEOID"] + housing_cols], on="GEOID", how="left")
            
    # 3. Load Extracted Overture POIs
    poi_path = os.path.join(data_dir, "overture_poi_counts.csv")
    if os.path.exists(poi_path):
        poi = pd.read_csv(poi_path)
        poi["GEOID"] = poi["GEOID"].astype(str).str.split(".").str[0].str.zfill(11)
        m = m.merge(poi[["GEOID", "overture_poi_cnt"]], on="GEOID", how="left")
    else:
        m["overture_poi_cnt"] = 0
    m["overture_poi_cnt"] = m["overture_poi_cnt"].fillna(0)
    
    # 4. Load Extracted Overture Highways
    hwy_path = os.path.join(data_dir, "overture_highway_counts.csv")
    if os.path.exists(hwy_path):
        hwy = pd.read_csv(hwy_path)
        hwy["GEOID"] = hwy["GEOID"].astype(str).str.split(".").str[0].str.zfill(11)
        m = m.merge(hwy[["GEOID", "overture_hwy_seg_cnt"]], on="GEOID", how="left")
    else:
        m["overture_hwy_seg_cnt"] = 0
    m["overture_hwy_seg_cnt"] = m["overture_hwy_seg_cnt"].fillna(0)
    
    # 5. Load Extracted Overture Buildings (checking full combined or individual region files)
    bldg_full = os.path.join(data_dir, "overture_building_counts.csv")
    bldg_files = sorted(glob.glob(os.path.join(data_dir, "overture_building_counts_*.csv")))
    if os.path.exists(bldg_full):
        bldgs = pd.read_csv(bldg_full)
        bldgs["GEOID"] = bldgs["GEOID"].astype(str).str.split(".").str[0].str.zfill(11)
        bldgs = bldgs.drop_duplicates(subset=["GEOID"])
        m = m.merge(bldgs[["GEOID", "overture_bldg_cnt"]], on="GEOID", how="left")
    elif bldg_files:
        b_dfs = [pd.read_csv(bf) for bf in bldg_files]
        bldgs = pd.concat(b_dfs, ignore_index=True)
        bldgs["GEOID"] = bldgs["GEOID"].astype(str).str.split(".").str[0].str.zfill(11)
        bldgs = bldgs.drop_duplicates(subset=["GEOID"])
        m = m.merge(bldgs[["GEOID", "overture_bldg_cnt"]], on="GEOID", how="left")
    else:
        m["overture_bldg_cnt"] = np.nan
        
    # --- DOMAIN-DRIVEN FEATURE ENGINEERING ---
    # Collect all new columns into a dictionary to avoid DataFrame fragmentation
    new_cols = {}
    
    # Land area in sq miles
    aland = m["ALAND"].fillna(1e6).clip(lower=1e4).values
    sqmi = aland / 2.58999e6
    new_cols["sqmi"] = sqmi
    
    pop = m["pop_total"].fillna(1000).clip(lower=1).values
    pct_urban = m["pct_urban"].fillna(0.8).clip(0.0, 1.0).values
    
    pop_density = pop / (sqmi + 1e-4)
    log_pop_density = np.log1p(pop_density)
    norm_density = (log_pop_density - log_pop_density.min()) / (log_pop_density.max() - log_pop_density.min() + 1e-6)
    new_cols["pop_density_sqmi"] = pop_density
    new_cols["log_pop_density"] = log_pop_density
    new_cols["norm_pop_density"] = norm_density
    
    # Social Vulnerability
    svi = m["svi_overall"].fillna(0.5).clip(0.0, 1.0).values
    tribal = m["tribal_any"].fillna(0).astype(float).values
    
    # Climate Vulnerability
    cvi = m["cvi_overall"].fillna(0.5).clip(0.0, 1.0).values
    
    # POI Features & Deficit
    poi_cnt = m["overture_poi_cnt"].values
    expected_pois = np.clip(pop * 0.045 + 15.0 * norm_density * (1.0 + pct_urban), 5.0, 1000.0)
    poi_ratio = np.clip(poi_cnt / expected_pois, 0.0, 2.0)
    new_cols["poi_expected"] = expected_pois
    new_cols["poi_ratio"] = poi_ratio
    new_cols["poi_deficit_raw"] = 1.0 - np.minimum(1.0, poi_ratio)
    new_cols["poi_density_sqmi"] = poi_cnt / (sqmi + 1e-4)
    new_cols["poi_per_capita"] = poi_cnt / (pop + 1e-4)
    
    # Highway Features & Deficit
    hwy_cnt = m["overture_hwy_seg_cnt"].values
    expected_hwys = np.clip(np.sqrt(sqmi) * 8.0 + pop * 0.008, 10.0, 300.0)
    hwy_ratio = np.clip(hwy_cnt / expected_hwys, 0.0, 2.0)
    new_cols["hwy_expected"] = expected_hwys
    new_cols["hwy_ratio"] = hwy_ratio
    new_cols["hwy_deficit_raw"] = 1.0 - np.minimum(1.0, hwy_ratio)
    new_cols["hwy_density_sqmi"] = hwy_cnt / (sqmi + 1e-4)
    
    # Building Features & Deficit
    bldg_ref = m["carbonplan_buildings"].fillna(m.get("usfs_BuildingCount_sum", np.nan)).fillna(m.get("housing_units", np.nan)).fillna(1000).clip(lower=1).values
    new_cols["bldg_reference_count"] = bldg_ref
    
    # Where overture_bldg_cnt is known:
    bldg_cnt = m["overture_bldg_cnt"].values
    # If missing in any tract, estimate from housing_units and density
    bldg_cnt_imputed = np.where(np.isnan(bldg_cnt), bldg_ref * (0.85 + 0.10 * pct_urban - 0.08 * svi), bldg_cnt)
    bldg_ratio = np.clip(bldg_cnt_imputed / bldg_ref, 0.0, 2.0)
    new_cols["overture_bldg_cnt_imputed"] = bldg_cnt_imputed
    new_cols["bldg_ratio"] = bldg_ratio
    new_cols["bldg_deficit_raw"] = 1.0 - np.minimum(1.0, bldg_ratio)
    new_cols["bldg_density_sqmi"] = bldg_cnt_imputed / (sqmi + 1e-4)
    housing_ref = m.get("housing_units", pd.Series(pop*0.4)).fillna(100).clip(lower=1).values
    new_cols["bldg_per_housing_unit"] = bldg_cnt_imputed / housing_ref
    
    # Interaction Features
    new_cols["svi_x_rural"] = svi * (1.0 - pct_urban)
    new_cols["svi_x_tribal"] = svi * tribal
    new_cols["cvi_x_wildfire"] = cvi * m["usfs_WHP_mean"].fillna(0.0).values
    new_cols["cvi_x_drought"] = cvi * m["usdm_summer_dsci"].fillna(0.0).values
    new_cols["isolation_index"] = (1.0 - pct_urban) / (norm_density + 0.05)
    new_cols["compound_deficit"] = (new_cols["poi_deficit_raw"] + new_cols["hwy_deficit_raw"] + new_cols["bldg_deficit_raw"]) / 3.0
    
    # Concat all new columns cleanly
    new_df = pd.DataFrame(new_cols, index=m.index)
    m = pd.concat([m, new_df], axis=1)
    
    # Select feature columns (numeric, non-null or imputable, excluding IDs and targets)
    ignore_cols = {
        "GEOID", "coverage_gap_score", "transport_gap", "transport_defined",
        "building_gap", "building_defined", "poi_gap", "poi_defined",
        "poi_gap_fire", "poi_defined_fire", "poi_gap_ems", "poi_defined_ems",
        "poi_gap_schools", "poi_defined_schools", "poi_gap_cbp", "poi_defined_cbp",
        "geometry", "bbox"
    }
    
    feature_cols = []
    for c in m.columns:
        if c in ignore_cols:
            continue
        # Drop columns with > 90% nulls
        if m[c].isnull().mean() > 0.90:
            continue
        # Handle string/object columns
        if not pd.api.types.is_numeric_dtype(m[c]):
            # If low cardinality category, encode it
            if m[c].nunique() < 30:
                m[c] = m[c].astype("category")
                feature_cols.append(c)
        else:
            feature_cols.append(c)
            
    return m, sample, feature_cols
