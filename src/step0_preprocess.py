"""
preprocess_delivery_data.py

Loads the raw Delhivery scan-level delivery dataset and reshapes it into
two clean, analysis-ready tables:

    1. od_legs.csv    - one row per hub-to-hub corridor hop (this is your
                         GRAPH EDGE table: source_center -> destination_center)
    2. trips.csv      - one row per end-to-end trip (source -> final destination),
                         aggregated across all its hops

Why this reshaping is necessary:
    The raw file has multiple scan rows per OD leg (intermediate scan events),
    and multiple OD legs per trip (hub hops). Cumulative columns
    (actual_time, osrm_time, actual_distance_to_destination, osrm_distance)
    reset at the start of every new OD leg. Feeding raw rows into a model
    as if independent double-counts distance/time and corrupts any
    delay-ratio computed at the corridor level.

Run:
    python preprocess_delivery_data.py --input /path/to/delivery_data.csv --outdir ./output
"""

import argparse
import re
import numpy as np
import pandas as pd


DATETIME_COLS = [
    "trip_creation_time",
    "od_start_time",
    "od_end_time",
    "cutoff_timestamp",
]

# Columns that are CUMULATIVE within an OD leg (reset at each new leg).
# For leg-level aggregation we take the value from the LAST scan row of the leg.
CUMULATIVE_COLS = [
    "actual_distance_to_destination",
    "actual_time",
    "osrm_time",
    "osrm_distance",
]

# Columns that are INCREMENTAL per scan-to-scan hop.
# For leg-level aggregation we sum them as a cross-check against the
# cumulative columns' last value.
SEGMENT_COLS = [
    "segment_actual_time",
    "segment_osrm_time",
    "segment_osrm_distance",
]


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in DATETIME_COLS:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def extract_state(name_series: pd.Series) -> pd.Series:
    """Pull the state out of 'Anand_VUNagar_DC (Gujarat)' -> 'Gujarat'."""
    return name_series.str.extract(r"\((.*?)\)")[0]


def flag_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add boolean flag columns for known data-quality issues rather than
    silently dropping rows, so downstream steps can decide how to handle
    them and the decision is documented/traceable.
    """
    df = df.copy()
    df["flag_missing_source_name"] = df["source_name"].isna()
    df["flag_missing_dest_name"] = df["destination_name"].isna()
    df["flag_negative_segment_time"] = df["segment_actual_time"] < 0
    df["flag_zero_segment_time"] = df["segment_actual_time"] == 0
    return df


def clean_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    source_name / destination_name are missing for a small number of rows
    and are NOT recoverable from other rows sharing the same center id
    (verified: those center ids never appear with a name anywhere in the
    file). Fall back to the center id itself so no row has to be dropped
    just for a missing display name; the flag columns preserve the fact
    that this happened.
    """
    df = df.copy()
    df["source_name"] = df["source_name"].fillna(df["source_center"])
    df["destination_name"] = df["destination_name"].fillna(df["destination_center"])
    df["source_state"] = extract_state(df["source_name"])
    df["destination_state"] = extract_state(df["destination_name"])
    return df


def build_od_legs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse scan-level rows into one row per OD leg (= one graph edge:
    source_center -> destination_center for a given trip).

    Grouping key: (trip_uuid, source_center, destination_center, od_start_time)
    od_start_time is included because, in principle, the same OD pair could
    repeat within a trip (e.g. a loop), and od_start_time disambiguates
    separate occurrences.

    - Cumulative columns: take the value from the LAST scan row (chronological
      order), since that represents the full leg's actual/OSRM time & distance.
    - Segment columns: summed, kept as a cross-check (leg_segment_time_sum)
      against the cumulative "last row" value (leg_actual_time). They should
      be close; large gaps flag a leg worth inspecting.
    - Anomaly flags: aggregated with `any`/`sum` so leg-level rows keep a
      record of whether any of their underlying scans were flagged.
    """
    df = df.sort_values(["trip_uuid", "od_start_time", "cutoff_timestamp"])

    group_keys = ["trip_uuid", "source_center", "destination_center", "od_start_time"]

    # last row per group by scan order gives the leg-level cumulative totals
    last_rows = df.groupby(group_keys, as_index=False).tail(1)
    last_rows = last_rows.set_index(group_keys)

    agg = df.groupby(group_keys).agg(
        route_type=("route_type", "first"),
        route_schedule_uuid=("route_schedule_uuid", "first"),
        data_split=("data", "first"),
        trip_creation_time=("trip_creation_time", "first"),
        source_name=("source_name", "first"),
        destination_name=("destination_name", "first"),
        source_state=("source_state", "first"),
        destination_state=("destination_state", "first"),
        od_end_time=("od_end_time", "first"),
        start_scan_to_end_scan=("start_scan_to_end_scan", "first"),
        num_scans=("segment_actual_time", "size"),
        leg_segment_time_sum=("segment_actual_time", "sum"),
        leg_segment_osrm_time_sum=("segment_osrm_time", "sum"),
        leg_segment_osrm_distance_sum=("segment_osrm_distance", "sum"),
        n_negative_segment_time=("flag_negative_segment_time", "sum"),
        n_zero_segment_time=("flag_zero_segment_time", "sum"),
        any_missing_name=("flag_missing_source_name", "max"),
    )

    agg["leg_actual_time"] = last_rows["actual_time"]
    agg["leg_osrm_time"] = last_rows["osrm_time"]
    agg["leg_actual_distance"] = last_rows["actual_distance_to_destination"]
    agg["leg_osrm_distance"] = last_rows["osrm_distance"]

    agg = agg.reset_index()

    # sanity cross-check: cumulative-last-row time vs sum of segment times
    agg["segment_sum_vs_cumulative_gap"] = (
        agg["leg_actual_time"] - agg["leg_segment_time_sum"]
    )

    # --- The metric the whole project hinges on: there are TWO defensible
    # versions of "actual time", and they disagree substantially. Both are
    # kept, clearly labeled, so the choice is a documented decision rather
    # than an accident.
    #
    # (1) delay_ratio_transit: uses `actual_time` (last cumulative scan row).
    #     This tracks distance actually covered / implied speed -- i.e.
    #     motion time. It is ALWAYS <= start_scan_to_end_scan in this data
    #     (verified: max gap across all legs is 0), meaning it excludes time
    #     the shipment spent sitting at a hub (sorting, loading, dwell).
    #
    # (2) delay_ratio_wallclock: uses `start_scan_to_end_scan` (od_end_time -
    #     od_start_time) as the numerator instead, compared against the same
    #     OSRM time estimate. This is the delay a CUSTOMER actually
    #     experiences end-to-end, dwell time included.
    #
    # For an ETA / SLA project, (2) is almost certainly the right primary
    # target -- customers don't care whether a shipment was "moving" or
    # "waiting at a hub", they care how long it took. (1) is still useful
    # as a diagnostic to separate transit delay from dwell delay.
    agg["delay_ratio_transit"] = agg["leg_actual_time"] / agg["leg_osrm_time"].replace(0, np.nan)
    agg["delay_ratio_wallclock"] = agg["start_scan_to_end_scan"] / agg["leg_osrm_time"].replace(0, np.nan)
    agg["dwell_minutes_estimate"] = agg["start_scan_to_end_scan"] - agg["leg_actual_time"]

    # delay_ratio_wallclock averages ~15x and is dominated by hub dwell time
    # (median dwell alone is ~105 min, vs median OSRM leg estimate of a few
    # tens of minutes) -- OSRM only ever models road transit, so comparing
    # it to a wall-clock number that includes warehouse dwell isn't an
    # apples-to-apples "routing engine was wrong" signal. It IS a real and
    # useful signal, just a different one: hub processing delay.
    #
    # -> delay_ratio_transit (EDGE / corridor feature: road & traffic delay,
    #    what OSRM is actually trying to predict) is used as the primary
    #    corridor delay metric here, matching the scope of what OSRM models.
    # -> dwell_minutes_estimate (NODE / facility feature: time lost at the
    #    hub before/after transit) should be aggregated per facility
    #    separately for the bottleneck-hub audit -- a hub with high dwell
    #    but low transit delay is a *processing* bottleneck, not a *routing*
    #    one, and the fix (staffing/capacity) is different from the fix for
    #    a chronically congested corridor (reroute).
    agg["delay_ratio"] = agg["delay_ratio_transit"]  # primary corridor/edge metric
    agg["delay_minutes"] = agg["leg_actual_time"] - agg["leg_osrm_time"]
    agg["breaches_20pct_threshold"] = agg["delay_ratio"] > 1.20

    # time-of-day / calendar features, available at prediction time
    agg["od_start_hour"] = agg["od_start_time"].dt.hour
    agg["od_start_dow"] = agg["od_start_time"].dt.dayofweek
    agg["od_start_date"] = agg["od_start_time"].dt.date

    return agg


def build_trips(od_legs: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate OD legs up to one row per full trip (source -> final
    destination), for trip-level ETA baselines.
    """
    od_legs_sorted = od_legs.sort_values(["trip_uuid", "od_start_time"])

    first = od_legs_sorted.groupby("trip_uuid", as_index=False).first()[
        ["trip_uuid", "source_center", "source_name", "source_state",
         "route_type", "data_split", "trip_creation_time", "od_start_time"]
    ].rename(columns={"od_start_time": "trip_start_time"})

    last = od_legs_sorted.groupby("trip_uuid", as_index=False).last()[
        ["trip_uuid", "destination_center", "destination_name",
         "destination_state", "od_end_time"]
    ].rename(columns={"od_end_time": "trip_end_time"})

    totals = od_legs_sorted.groupby("trip_uuid", as_index=False).agg(
        num_hops=("source_center", "size"),
        total_actual_time=("leg_actual_time", "sum"),
        total_osrm_time=("leg_osrm_time", "sum"),
        total_actual_distance=("leg_actual_distance", "sum"),
        total_osrm_distance=("leg_osrm_distance", "sum"),
        any_leg_breaches_20pct=("breaches_20pct_threshold", "max"),
        n_legs_breaching=("breaches_20pct_threshold", "sum"),
    )

    trips = first.merge(last, on="trip_uuid").merge(totals, on="trip_uuid")
    trips["trip_delay_ratio"] = (
        trips["total_actual_time"] / trips["total_osrm_time"].replace(0, np.nan)
    )
    return trips


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="../data/raw/delivery_data.csv")
    parser.add_argument("--outdir", default="../data/processed")
    args = parser.parse_args()

    import os
    os.makedirs(args.outdir, exist_ok=True)

    print("Loading raw data...")
    raw = load_raw(args.input)
    print(f"  raw shape: {raw.shape}")

    print("Flagging anomalies and cleaning names...")
    raw = flag_anomalies(raw)
    raw = clean_names(raw)

    print("Building OD-leg (graph edge) table...")
    od_legs = build_od_legs(raw)
    print(f"  od_legs shape: {od_legs.shape}")
    print(f"  unique corridors (source->dest center pairs): "
          f"{od_legs.groupby(['source_center','destination_center']).ngroups}")

    print("Building trip-level table...")
    trips = build_trips(od_legs)
    print(f"  trips shape: {trips.shape}")

    od_path = f"{args.outdir}/od_legs.csv"
    trips_path = f"{args.outdir}/trips.csv"
    od_legs.to_csv(od_path, index=False)
    trips.to_csv(trips_path, index=False)
    print(f"Saved: {od_path}")
    print(f"Saved: {trips_path}")

    print("\n--- Quick data quality summary ---")
    print(f"OD legs with any missing source/dest name: {od_legs['any_missing_name'].sum()}")
    print(f"OD legs with negative segment scans: {(od_legs['n_negative_segment_time']>0).sum()}")
    print(f"OD legs with cumulative-vs-segment-sum gap > 5 min: "
          f"{(od_legs['segment_sum_vs_cumulative_gap'].abs()>5).sum()}")
    print(f"OD legs breaching >20% OSRM underestimate: "
          f"{od_legs['breaches_20pct_threshold'].sum()} "
          f"({od_legs['breaches_20pct_threshold'].mean():.1%})")
    print(f"Mean leg-level delay_ratio: {od_legs['delay_ratio'].mean():.2f}")


if __name__ == "__main__":
    main()
