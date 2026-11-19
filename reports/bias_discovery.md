# Mapped but unaddressable: unnamed residential streets on tribal lands

**Zindi user:** SohaibAShah · **Challenge:** Bias Bounty: Mapping Equity Challenge · **Prize:** Best Bias Discovery (also submitted for Best Documentation)
**Data:** challenge package only (Overture `2026-08-19.0` extracts, ACS housing, strata tables), read from Source Cooperative on 2026-10-21. No additional datasets.

## Finding

On remote tribal lands, Overture often has the road but not its name. Across the 37 tribal tracts in the Maricopa-and-surrounding region, **26.7% of residential street length has no name, against 5.4% in the region's non-tribal tracts (4.9×)**. On the Tohono O'odham Nation the share is **51.5% (9.5×)**. On the Navajo Nation it is **42.6% (7.9×)**. The gap holds when tribal tracts are compared only with non-tribal tracts of the same rurality.

![Unnamed residential street share, each tribal area (orange) against its own region's non-tribal tracts (blue)](fig_unnamed_streets.png)

*Figure 1. Share of residential street length (segments under 500 m) with no name, for every tribal area with at least two tracts, against the same region's non-tribal tracts. Rows are sorted by the ratio; labels mark ratios of 2× or more. Data: `reports/tables/t6_named_tribal_areas.csv`.*

The automated scorecard cannot see this. Its road component compares the *length* of Overture's highway classes with TIGER, so a tract whose streets are fully drawn but unnamed scores as well covered. For context, the scorecard does find tribal tracts worse off on its own terms: on the public scorecard of a zero-RMSE leaderboard entry (read 2026-10-26), the reference coverage gap is 2.88× larger for tribal tracts and 2.34× larger for rural ones. That figure measures whether features are *present*; street naming is not among its components, and the naming gap reaches 9.5× on the Tohono O'odham Nation.

## Why it matters

A street name is what turns map geometry into an address. With no name on the street:

- **Emergency dispatch:** a 911 address cannot be geocoded to the right segment. Dispatch falls back to landmarks or the caller's description.
- **Evacuation routing:** turn-by-turn instructions and evacuation notices that reference streets ("north on X Rd") cannot be generated or followed.
- **Disaster relief:** damage reports and aid requests keyed to street addresses cannot be placed on the map.

These are the same consequences the scorecard's coverage gap aims to capture. They arise here even where coverage looks complete.

## Measure

- **Roads:** Overture `roads-unfiltered`, classes `residential`, `unclassified` and `tertiary` (the streets homes sit on), clipped to each tract and measured in EPSG:5070.
- **Unnamed:** `names.primary` is null.
- **Headline metric:** unnamed share of length on segments **shorter than 500 m**. Long rural segments tagged `residential` are often ranch, oil-lease or agricultural roads rather than streets. Without the cut they dominate length totals (see *Robustness*).
- **Sensitivity checks:** unnamed share by segment count, and by all-length km.
- **Strata:** `tribal_any` and `aiannh_name` (package strata), RUCA primary code (metro 1–3, micropolitan 4–6, rural 7–10), and SVI quartiles computed within each region. Tracts with zero population are excluded.

## Evidence

**1. Tribal vs non-tribal tracts, within each region** (`reports/tables/t2_region_tribal.csv`)

| Region | Non-tribal unnamed | Tribal unnamed | Ratio | Tribal tracts (pop.) |
|---|---|---|---|---|
| Maricopa & surrounding, AZ | 5.4% | 26.7% | 4.9× | 37 (128,271) |
| Eastern WA | 4.6% | 21.8% | 4.7× | 16 (63,233) |
| Northern CA | 11.7% | 19.4% | 1.7× | 15 (63,502) |
| Eastern OK | 18.2% | 30.4% | 1.7× | 805 (2,673,442) |

South-central TX has one tribal tract and is excluded from this comparison.

**2. Named tribal areas** (`t6_named_tribal_areas.csv`; areas with at least 2 tracts; ratio against the same region's non-tribal tracts)

| Tribal area | Region | Tracts | Population | Unnamed | Ratio |
|---|---|---|---|---|---|
| Tohono O'odham Nation Reservation | AZ | 6 | 13,333 | 51.5% | 9.5× |
| Navajo Nation Reservation | AZ | 8 | 27,779 | 42.6% | 7.9× |
| San Carlos Reservation | AZ | 3 | 11,671 | 38.0% | 7.0× |
| Colville Reservation | WA | 3 | 7,804 | 29.6% | 6.4× |
| Fort Apache Reservation | AZ | 5 | 18,587 | 24.5% | 4.5× |
| Yakama Nation Reservation | WA | 8 | 32,508 | 19.1% | 4.1× |
| Otoe-Missouria OTSA | OK | 2 | 5,925 | 68.0% | 3.7× |
| Caddo-Wichita-Delaware OTSA | OK | 7 | 18,898 | 52.2% | 2.9× |
| Gila River Indian Reservation | AZ | 4 | 14,081 | 15.8% | 2.9× |
| Cheyenne and Arapaho OTSA | OK | 57 | 214,569 | 46.1% | 2.5× |

Not every tribal area shows the gap. Six of the 33 sit *below* their region's non-tribal rate (Figure 1, bottom rows): **Salt River Reservation** (AZ, 3.4%), which adjoins Scottsdale; Mechoopda TDSA (CA), around Chico; and four Oklahoma statistical areas (Citizen Potawatomi-Absentee Shawnee, Tonkawa, Kaw/Ponca joint-use, Miami/Peoria joint-use). Several of these sit in or beside towns or metro areas. The gap tracks the remoteness of the tribal land, not tribal status as such, which is why it concentrates on large rural reservations (Tohono O'odham, Navajo, San Carlos, Colville, Fort Apache, Yakama). Tract-level detail, with the 40 tracts carrying the most unnamed street length, is in `t7_top_tracts.csv`.

**3. Is it just rurality?** (`t5_region_rural_tribal.csv`) Rural tracts have more unnamed streets everywhere: 2.5–4.3× the metro share in every region (`t3_region_rural.csv`). Comparing tribal with non-tribal tracts *in the same RUCA band* still shows a gap where tribal tracts are numerous enough:

| Region, band | Non-tribal | Tribal |
|---|---|---|
| AZ, rural (RUCA 7–10) | 13.5% | 34.1% |
| AZ, metro | 4.0% | 11.1% |
| WA, rural | 7.7% | 23.2% |
| CA, rural | 20.7% | 29.7% |
| OK, metro | 11.4% | 19.8% |
| OK, micropolitan | 17.0% | 27.5% |
| OK, rural | 45.0% | 41.6% |

Rural eastern Oklahoma is the exception: rural streets there are poorly named regardless of tribal status.

**4. The pattern does not follow SVI.** Within regions, the unnamed share does not rise steadily with social vulnerability (`t4_region_svi.csv`): it peaks in the middle quartiles in OK and TX and rises only modestly in AZ and WA. A scorecard view built on SVI strata would therefore miss this gap. It sits on the tribal and rural axes.

**Co-pattern: buildings are machine-detected, not mapped.** In tribal tracts, 79% of Overture building footprints come from Microsoft ML Buildings, against 39% elsewhere (`t2`, `ml_building_share`): 82% vs 35% in eastern Oklahoma, 45% vs 14% in AZ. ML footprints carry no name, building class or address. Where the street has no name and the house is an unattributed footprint, the map shows *that* something is there but not *what* or *where* to send help.

## Robustness

- **Three metrics agree in direction.** By segment count, the tribal ratios are AZ 3.8×, WA 3.5×, CA 1.6× and OK 1.5×.
- **Long-segment artifact.** By all-length km, Webb County TX (Laredo) shows 70% unnamed local road. That figure comes mainly from a few large ranch and oil-lease tracts: tract 48479001710 alone has 3,829 km of "residential" road for 1,258 residents, with unnamed segments a median 699 m long against 101 m for named ones. The 500 m cut removes this artifact, which is why it is the headline metric.
- **One upstream source.** In every region, 99.92–99.95% of residential, unclassified and tertiary segments come from OpenStreetMap (the remainder from TomTom). The gap is a naming gap in that source as carried into Overture, not a conflation artifact. Fixes made in OpenStreetMap would therefore flow through to Overture.

## Limitations

- Overture names come from upstream sources. A street can be named locally, in tribal addressing systems or E911 databases, and still be unnamed here. The finding is about the open map, not about whether names exist.
- Tribal geography uses the package's `tribal_any` flag (any overlap with a legal or statistical tribal area). Oklahoma OTSAs cover large mixed-population areas, which dilutes the contrast there.
- Some small tribal groups (fewer than 10 tracts) carry wide uncertainty. The four regional comparisons do not depend on any single area.

## Reproduce

```bash
python scripts/extract_attributes.py   # per-tract road length by class, named/unnamed, short segments
python scripts/extract_structural.py   # per-tract buildings by source dataset, POIs, housing
python scripts/bias_discovery.py       # writes reports/tables/t1..t7 *.csv cited above
python scripts/make_discovery_figure.py # Figure 1, from t6
```

The scripts read the challenge's public Source Cooperative bucket directly (no credentials). They need DuckDB with the `httpfs` and `spatial` extensions, and use the `always_xy := true` and `ST_FlipCoordinates` conventions from the challenge README.
