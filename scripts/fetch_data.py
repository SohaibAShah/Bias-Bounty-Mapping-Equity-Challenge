"""
Automated downloader for Bias Bounty Challenge datasets from Source Cooperative:
Downloads region-level strata tract tables, ACS housing data, and boundaries.
Source: https://data.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge/
"""
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://data.source.coop/humane-intelligence/bias-bounty-mapping-equity-challenge"
REGIONS = ["maricopa-az", "northern-ca", "eastern-ok", "south-central-tx", "eastern-wa"]


def download_file(url: str, dest_path: Path):
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"  [Exists] {dest_path.name} ({dest_path.stat().st_size:,} bytes)")
        return True
    print(f"  [Downloading] {url} -> {dest_path.name} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(dest_path, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        print(f"  [Success] {dest_path.name} ({dest_path.stat().st_size:,} bytes)")
        return True
    except Exception as e:
        print(f"  [Failed] {url}: {e}")
        if dest_path.exists():
            dest_path.unlink()
        return False


def main():
    print("=" * 70)
    print("  DOWNLOADING STRATA DATASETS FROM SOURCE COOPERATIVE")
    print("=" * 70)
    
    # 1. Download region strata tables (CSV)
    for r in REGIONS:
        print(f"\nProcessing region: {r}")
        # Strata tract table (contains 232 demographic/SVI/CVI/hazard columns)
        strata_url = f"{BASE_URL}/strata/{r}/{r}-strata-tract-table.csv"
        strata_dest = RAW_DIR / f"{r}-strata-tract-table.csv"
        download_file(strata_url, strata_dest)
        
        # Housing units
        housing_url = f"{BASE_URL}/reference/{r}/{r}-census-acs-housing.csv"
        housing_dest = RAW_DIR / f"{r}-census-acs-housing.csv"
        download_file(housing_url, housing_dest)
        
    print("\n" + "=" * 70)
    print("  DATA DOWNLOAD CHECK COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
