"""Figure 1 of reports/bias_discovery.md: unnamed residential-street share by named tribal area,
against the same region's non-tribal tracts. Reads reports/tables/t6_named_tribal_areas.csv
(written by scripts/bias_discovery.py), so the figure always matches the tables.

  .venv/bin/python scripts/make_discovery_figure.py   -> reports/fig_unnamed_streets.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BASE, TRIBAL = "#2a78d6", "#eb6834"  # reference palette slots 1-2 (validated pair)
REGION = {"maricopa-az": "AZ", "eastern-wa": "WA", "eastern-ok": "OK", "northern-ca": "CA", "south-central-tx": "TX"}

t = pd.read_csv(ROOT / "reports/tables/t6_named_tribal_areas.csv")
t = t[t["tracts"] >= 2].sort_values("ratio_vs_region_nontribal").reset_index(drop=True)  # largest gap on top
label = t["aiannh_name"].str.replace(" Reservation", "").str.replace(" Nation", "") + " (" + t["region"].map(REGION) + ")"

fig, ax = plt.subplots(figsize=(8, 0.32 * len(t) + 1.6), dpi=200)
fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
yy = range(len(t))
ax.hlines(yy, t["region_nontribal"] * 100, t["unnamed_short_km"] * 100, color=GRID, lw=2, zorder=1)
ax.scatter(t["region_nontribal"] * 100, yy, s=36, color=BASE, edgecolor=SURFACE, lw=1.5, zorder=2,
           label="Same region, non-tribal tracts")
ax.scatter(t["unnamed_short_km"] * 100, yy, s=36, color=TRIBAL, edgecolor=SURFACE, lw=1.5, zorder=3,
           label="Tribal area")
for i, r in t.iterrows():
    if r["ratio_vs_region_nontribal"] >= 2:  # selective direct labels: the large gaps only
        ax.text(r["unnamed_short_km"] * 100 + 1, i, f"{r['ratio_vs_region_nontribal']:.1f}×", va="center",
                fontsize=7, color=INK2)
ax.set_yticks(list(yy)); ax.set_yticklabels(label, fontsize=7, color=INK)
ax.set_xlabel("Residential street length with no name (%, segments < 500 m)", fontsize=8, color=INK2)
ax.tick_params(axis="x", labelsize=7, colors=INK2); ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlim(0, max(t["unnamed_short_km"]) * 100 + 10)
ax.set_title("Unnamed residential streets: tribal areas vs their region (sorted by ratio)", fontsize=10, color=INK, loc="left", pad=22)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=7, labelcolor=INK2,
          handletextpad=0.3, borderaxespad=0.2)
fig.text(0.01, 0.005, "Source: challenge package (Overture 2026-08-19.0 roads-unfiltered; package strata). "
         "Tribal areas with >= 2 tracts.", fontsize=6, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 1))
out = ROOT / "reports/fig_unnamed_streets.png"
fig.savefig(out, facecolor=SURFACE)
print(f"wrote {out}")
