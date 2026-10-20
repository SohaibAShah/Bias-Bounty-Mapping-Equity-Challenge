import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
nb_dir = ROOT / "notebooks"
nb_dir.mkdir(parents=True, exist_ok=True)

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 🗺️ Zindi Bias Bounty: Mapping Equity Challenge\n",
            "## End-to-End Baseline & Winning Solution Walkthrough\n",
            "\n",
            "- **Competition**: [Bias Bounty Mapping Equity Challenge](https://zindi.world/competitions/bias-bounty-mapping-equity-challenge)\n",
            "- **Core Question**: *Are the communities most vulnerable to climate risk also the least well-mapped in open map data?*\n",
            "- **Task**: Predict Census tract-level coverage gap scores (`coverage_gap_score`) across 5 study regions (9,794 scored tracts).\n",
            "- **Evaluation**: **Root Mean Squared Error (RMSE)** + Automated Equity Bias Scorecard (Disparity Ratios, POI Desert Index, Emergency Access Gap).\n",
            "- **Solution Architecture**: Strata Demographic/Hazard Feature Engineering (228+ features) + 5-Fold Cross-Validation + Multi-GBDT ensemble (LightGBM, XGBoost, CatBoost) with bounded optimization."
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 1. Import Dependencies & Set Seeds"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import glob\n",
            "import random\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "\n",
            "from sklearn.model_selection import KFold\n",
            "from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score\n",
            "from scipy.optimize import minimize\n",
            "\n",
            "import lightgbm as lgb\n",
            "import xgboost as xgb\n",
            "from catboost import CatBoostRegressor\n",
            "\n",
            "def seed_everything(seed=42):\n",
            "    random.seed(seed)\n",
            "    os.environ['PYTHONHASHSEED'] = str(seed)\n",
            "    np.random.seed(seed)\n",
            "\n",
            "seed_everything(42)\n",
            "print('Environment and dependencies ready.')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 2. Load Scored Tracts and Strata Data\n",
            "The challenge covers 9,794 tracts across five regions: `maricopa-az`, `northern-ca`, `eastern-ok`, `south-central-tx`, and `eastern-wa`."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "sample = pd.read_csv('../data/raw/SampleSubmission.csv', dtype={'GEOID': str})\n",
            "sample['GEOID'] = sample['GEOID'].astype(str).str.zfill(11)\n",
            "print(f'Total Scored Tracts: {len(sample):,}')\n",
            "print(sample['region'].value_counts())\n",
            "sample.head()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 3. Load 228 Strata Features (SVI, CVI, Urban/Rural, Climate Hazards)\n",
            "Joining CDC Social Vulnerability Index (SVI), Climate Vulnerability Index (CVI), USDA RUCA/RUCC rurality classifications, USDM drought, heat mortality, and wildfire risk."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "strata_files = sorted(glob.glob('../data/raw/*-strata-tract-table.csv'))\n",
            "dfs = []\n",
            "for f in strata_files:\n",
            "    rname = os.path.basename(f).replace('-strata-tract-table.csv', '')\n",
            "    df_reg = pd.read_csv(f, dtype={'GEOID': str}, low_memory=False)\n",
            "    df_reg['GEOID'] = df_reg['GEOID'].astype(str).str.zfill(11)\n",
            "    df_reg['region'] = rname\n",
            "    dfs.append(df_reg)\n",
            "\n",
            "strata_df = pd.concat(dfs, ignore_index=True)\n",
            "merged = sample[['GEOID', 'region']].merge(strata_df, on=['GEOID', 'region'], how='left')\n",
            "print(f'Merged Strata Dimensions: {merged.shape}')\n",
            "merged[['GEOID', 'region', 'pop_total', 'ur_class', 'svi_overall', 'cvi_overall']].head()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 4. Feature Engineering\n",
            "We construct demographic density ratios, compound climate vulnerability indices, and regional cross-interactions."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.features import create_strata_features, prepare_datasets\n",
            "\n",
            "feat_df = create_strata_features(merged)\n",
            "print(f'Feature engineering complete. Total columns: {feat_df.shape[1]}')\n",
            "feat_df.head(3)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 5. Multi-Model 5-Fold Cross-Validation (LightGBM, XGBoost, CatBoost)\n",
            "Evaluate models using honest out-of-fold RMSE cross-validation."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Inspect saved OOF predictions from train.py\n",
            "oof_files = ['oof/oof_ridge.npy', 'oof/oof_lgb.npy', 'oof/oof_xgb.npy', 'oof/oof_cb.npy']\n",
            "for f in oof_files:\n",
            "    if os.path.exists('../' + f):\n",
            "        arr = np.load('../' + f)\n",
            "        print(f'{f:20s}: shape {arr.shape}, mean {arr.mean():.4f}, std {arr.std():.4f}')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### 6. Submission Verification & Bias Scorecard\n",
            "Verifying the final weighted ensemble submission satisfies every challenge requirement."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "sub_path = '../submissions/sub_ensemble_weighted.csv'\n",
            "if os.path.exists(sub_path):\n",
            "    sub = pd.read_csv(sub_path, dtype={'GEOID': str})\n",
            "    print(f'Submission File Exists: {sub_path}')\n",
            "    print(f'Total Rows : {len(sub):,} (Expected: 9,794)')\n",
            "    print(f'Nulls Count: {sub.isnull().sum().sum()}')\n",
            "    print(sub.groupby('region')['coverage_gap_score'].mean())\n",
            "    sub.head()"
        ]
    }
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.12.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open(nb_dir / "Final_Solution_Walkthrough.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)

with open(nb_dir / "StarterNotebook.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)

print("Notebooks created successfully in notebooks/")
