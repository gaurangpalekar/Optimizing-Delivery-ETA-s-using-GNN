"""
step5_ftl_vs_carting.py

FTL vs Carting decision framework (brief deliverable #4).

WHY THIS ISN'T A NAIVE AVERAGE COMPARISON:
    route_type is not randomly assigned. Carting is used almost exclusively
    for short, urban legs (median 12.6km, 89.9% same-state); FTL for long
    intercity haul (median 27.3km, 77.0% same-state). Comparing their raw
    average delay ratios confounds "which mode is faster" with "what kind of
    shipment gets which mode" -- see docs/INSIGHTS_AND_FINDINGS.md section 9.

METHOD:
    1. Identify the "overlap zone" -- the distance range where BOTH modes
       are genuinely used in volume. Outside this zone (e.g. <15km, where
       zero FTL legs exist in the entire dataset), there is no data-driven
       basis for a mode-switch recommendation; the existing default is kept.
    2. Within the overlap zone, two comparisons are made:
         a) TRUE same-corridor comparison: corridors that have historically
            used BOTH modes. Strongest control (same source, same
            destination) but very small sample.
         b) Distance-stratified comparison across different corridors: much
            larger sample, controlled for distance band instead of exact
            corridor.
    3. "Wrong-mode" shipments are counted per distance band as: legs on the
       slower mode running >20% over the faster mode's median wall-clock
       time for that band (consistent with the >20% threshold used
       throughout this project). This is reported as a TIME OPPORTUNITY,
       not a mode-switch mandate -- see the caveat below.

IMPORTANT CAVEAT (state this in any report using these numbers):
    FTL = Full Truck Load. Its higher dwell is largely BY DESIGN (a truck
    waits to consolidate a full load before departing) -- it is a batching
    strategy for cost efficiency, not a processing failure. This dataset has
    NO cost column, so a pure time-based "switch FTL to Carting" conclusion
    ignores the cost side entirely and would be an incomplete recommendation.
    The honest framing is: tighten FTL's consolidation/dwell logic (smaller
    batch thresholds, time-boxed windows), not a blanket mode switch.

Run:
    python step5_ftl_vs_carting.py --input ../data/processed/od_legs.csv --outdir ../outputs
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

OVERLAP_ZONE = (15, 150)          # km, both modes viable
DIST_BINS = [15, 30, 60, 150]
DIST_LABELS = ["15-30km", "30-60km", "60-150km"]
WRONG_MODE_THRESHOLD = 1.20        # consistent with the brief's >20% chronic-delay definition


def zone_overview(od: pd.DataFrame) -> dict:
    zone = od[(od["leg_osrm_distance"] >= OVERLAP_ZONE[0]) & (od["leg_osrm_distance"] < OVERLAP_ZONE[1])]
    rt_per_corridor = zone.groupby(["source_center", "destination_center"])["route_type"].nunique()
    both_ids = rt_per_corridor[rt_per_corridor == 2].index
    on_both = zone.set_index(["source_center", "destination_center"]).index.isin(both_ids)

    return {
        "total_legs": int(len(od)),
        "overlap_zone_km": list(OVERLAP_ZONE),
        "overlap_zone_legs": int(len(zone)),
        "overlap_zone_pct_of_all_legs": round(len(zone) / len(od), 4),
        "overlap_zone_unique_corridors": int(zone.groupby(["source_center", "destination_center"]).ngroups),
        "overlap_zone_legs_by_mode": zone["route_type"].value_counts().to_dict(),
        "true_both_mode_corridors": int((rt_per_corridor == 2).sum()),
        "legs_on_true_both_mode_corridors": int(on_both.sum()),
    }, zone, both_ids


def same_corridor_comparison(zone: pd.DataFrame, both_ids) -> pd.DataFrame:
    mask = zone.set_index(["source_center", "destination_center"]).index.isin(both_ids)
    same_corr = zone[mask]
    g = same_corr.groupby("route_type").agg(
        n=("leg_actual_time", "size"),
        mean_transit_min=("leg_actual_time", "mean"),
        mean_wallclock_min=("start_scan_to_end_scan", "mean"),
        mean_dwell_min=("dwell_minutes_estimate", "mean"),
        mean_distance_km=("leg_osrm_distance", "mean"),
    ).round(1)
    return g


def distance_stratified_comparison(zone: pd.DataFrame) -> pd.DataFrame:
    z = zone.copy()
    z["dist_bin"] = pd.cut(z["leg_osrm_distance"], bins=DIST_BINS, labels=DIST_LABELS, right=False)
    g = z.groupby(["dist_bin", "route_type"], observed=True).agg(
        n=("leg_actual_time", "size"),
        mean_transit_min=("leg_actual_time", "mean"),
        median_wallclock_min=("start_scan_to_end_scan", "median"),
        mean_dwell_min=("dwell_minutes_estimate", "mean"),
    ).round(1)
    return g


def wrong_mode_analysis(zone: pd.DataFrame) -> pd.DataFrame:
    """For each distance band, benchmark FTL legs against Carting's median
    wall-clock time (Carting is faster end-to-end in every band per the
    stratified comparison) and quantify the time opportunity."""
    z = zone.copy()
    z["dist_bin"] = pd.cut(z["leg_osrm_distance"], bins=DIST_BINS, labels=DIST_LABELS, right=False)
    med = z.groupby(["dist_bin", "route_type"], observed=True)["start_scan_to_end_scan"].median().unstack()

    rows = []
    for b in DIST_LABELS:
        if "Carting" not in med.columns or b not in med.index or pd.isna(med.loc[b, "Carting"]):
            continue
        carting_med = med.loc[b, "Carting"]
        ftl_legs = z[(z["dist_bin"] == b) & (z["route_type"] == "FTL")]
        if len(ftl_legs) == 0:
            continue
        slower = ftl_legs[ftl_legs["start_scan_to_end_scan"] > carting_med * WRONG_MODE_THRESHOLD]
        excess_min = (ftl_legs["start_scan_to_end_scan"] - carting_med).clip(lower=0).sum()
        rows.append({
            "dist_bin": b,
            "carting_median_wallclock_min": round(carting_med, 1),
            "ftl_legs": int(len(ftl_legs)),
            "ftl_legs_over_20pct_slower_than_carting_median": int(len(slower)),
            "pct_of_ftl_legs": round(len(slower) / len(ftl_legs), 3),
            "total_excess_hours_if_matched_to_carting_median": round(excess_min / 60, 1),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="../data/processed/od_legs.csv")
    ap.add_argument("--outdir", default="../outputs")
    args = ap.parse_args()

    outdir = f"{args.outdir}/ftl_vs_carting"
    os.makedirs(outdir, exist_ok=True)

    print("Loading od_legs.csv...")
    od = pd.read_csv(args.input, parse_dates=["od_start_time"])
    od = od[(od["leg_actual_time"] > 0) & (od["leg_osrm_time"] > 0)].copy()

    print("\n=== 1) Overlap zone size ===")
    overview, zone, both_ids = zone_overview(od)
    print(json.dumps(overview, indent=2))

    print("\n=== 2a) TRUE same-corridor comparison (strongest control, small n) ===")
    same_corr = same_corridor_comparison(zone, both_ids)
    print(same_corr)

    print("\n=== 2b) Distance-stratified comparison (larger n) ===")
    strat = distance_stratified_comparison(zone)
    print(strat)

    print("\n=== 3) Wrong-mode / time-opportunity analysis ===")
    wrong_mode = wrong_mode_analysis(zone)
    print(wrong_mode.to_string(index=False))
    total_hours = wrong_mode["total_excess_hours_if_matched_to_carting_median"].sum()
    print(f"\nTOTAL time opportunity across overlap zone: {total_hours:.0f} hours "
          f"(over the {od['od_start_date'].nunique() if 'od_start_date' in od.columns else '~18'}-day window)")

    # --- save everything ---
    with open(f"{outdir}/zone_overview.json", "w") as f:
        json.dump(overview, f, indent=2)
    same_corr.to_csv(f"{outdir}/same_corridor_comparison.csv")
    strat.to_csv(f"{outdir}/distance_stratified_comparison.csv")
    wrong_mode.to_csv(f"{outdir}/wrong_mode_time_opportunity.csv", index=False)

    print(f"\nSaved outputs to {outdir}/")
    print("\nCAVEAT (see docstring): FTL's high dwell is largely BY DESIGN (batch "
          "consolidation for cost efficiency). These numbers quantify a TIME "
          "opportunity, not a validated mode-switch recommendation -- no cost "
          "data exists in this dataset to complete that trade-off.")


if __name__ == "__main__":
    main()
