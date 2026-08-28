"""
step6_trip_level_evaluation.py

The brief's success metric is stated at TRIP level: "% of trips with
predicted ETA within 15% of actual" (and MAE, implicitly trip-level too,
since it says "baseline regression (trip-level features)"). Every model
built in Steps 1-4 was evaluated at LEG level instead -- a deliberate and
reasonable starting point (it avoids the cumulative-reset trap described in
docs/INSIGHTS_AND_FINDINGS.md section 1), but it is not what the brief asks
you to report as the headline number. This script closes that gap.

METHOD:
    predicted trip ETA = sum of predicted LEG TRANSIT times (from the Step 1
                          baseline predictions)
                        + sum of each leg's HISTORICAL AVERAGE DWELL for its
                          source facility (from step2_node_features.csv;
                          dwell itself is not modeled, just historically
                          averaged, consistent with the transit/dwell split
                          decided during preprocessing)

    actual trip ETA     = sum of each leg's real wall-clock duration
                          (start_scan_to_end_scan, i.e. transit + real dwell)

SCOPING DECISION (read before trusting these numbers):
    step1_baseline_predictions.csv only contains predictions for the TEST
    period's legs (predictions were never generated for train-period legs,
    since there was no need to -- the model is evaluated on held-out data).
    A multi-hop trip that straddles the train/test boundary would have some
    legs with a real model prediction and some without. Rather than
    fabricate a prediction for the missing legs, this script evaluates ONLY
    trips where EVERY leg falls in the test period. This is a legitimate,
    stated scoping decision -- it shrinks the evaluation set but keeps every
    number honest. The dropped-trip count is reported so the shrinkage is
    visible, not hidden.

Run:
    python step6_trip_level_evaluation.py \
        --od-legs ../data/processed/od_legs.csv \
        --predictions ../outputs/predictions/step1_baseline_predictions.csv \
        --nodes ../outputs/graph_tables/step2_node_features.csv \
        --outdir ../outputs
"""

import argparse
import json
import os

import numpy as np
import pandas as pd


def within_pct(y_true, y_pred, pct=0.15) -> float:
    return float((np.abs(y_pred - y_true) / np.abs(y_true) <= pct).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--od-legs", default="../data/processed/od_legs.csv")
    ap.add_argument("--predictions", default="../outputs/predictions/step1_baseline_predictions.csv")
    ap.add_argument("--nodes", default="../outputs/graph_tables/step2_node_features.csv")
    ap.add_argument("--outdir", default="../outputs")
    args = ap.parse_args()

    outdir = f"{args.outdir}/trip_level_evaluation"
    os.makedirs(outdir, exist_ok=True)

    print("Loading leg predictions and real leg-level ground truth...")
    preds = pd.read_csv(args.predictions, parse_dates=["od_start_time"])
    od = pd.read_csv(args.od_legs, parse_dates=["od_start_time"])
    nodes = pd.read_csv(args.nodes)

    # attach the real wall-clock duration (transit + actual dwell) and the
    # source facility's HISTORICAL AVERAGE dwell (the only dwell info
    # available before a leg happens) to each predicted leg
    merged = preds.merge(
        od[["trip_uuid", "source_center", "destination_center", "od_start_time",
            "start_scan_to_end_scan"]],
        on=["trip_uuid", "source_center", "destination_center", "od_start_time"],
        how="left",
    )
    dwell_lookup = nodes.set_index("facility_id")["avg_outbound_dwell"]
    global_median_dwell = nodes["avg_outbound_dwell"].median()
    merged["predicted_dwell"] = merged["source_center"].map(dwell_lookup).fillna(global_median_dwell)
    merged["predicted_leg_eta"] = merged["predicted_transit_time"] + merged["predicted_dwell"]

    print("\nIdentifying trips fully covered by test-period predictions...")
    legs_per_trip_total = od.groupby("trip_uuid").size()
    legs_per_trip_predicted = merged.groupby("trip_uuid").size()
    fully_covered = legs_per_trip_predicted[
        legs_per_trip_predicted.index.map(lambda t: legs_per_trip_predicted.get(t, 0)
                                           == legs_per_trip_total.get(t, -1))
    ].index

    n_test_trips_total = merged["trip_uuid"].nunique()
    n_fully_covered = len(fully_covered)
    print(f"  trips touching the test period: {n_test_trips_total}")
    print(f"  trips FULLY covered by test predictions (all legs in test): {n_fully_covered}")
    print(f"  trips dropped (straddle train/test boundary): {n_test_trips_total - n_fully_covered}")

    eval_legs = merged[merged["trip_uuid"].isin(fully_covered)]

    trip_level = eval_legs.groupby("trip_uuid").agg(
        num_legs=("leg_actual_time", "size"),
        predicted_eta_min=("predicted_leg_eta", "sum"),
        actual_eta_min=("start_scan_to_end_scan", "sum"),
    ).reset_index()

    y_true = trip_level["actual_eta_min"].values
    y_pred = trip_level["predicted_eta_min"].values

    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    acc15 = within_pct(y_true, y_pred, 0.15)

    metrics = {
        "n_trips_evaluated": int(len(trip_level)),
        "n_trips_dropped_straddling_boundary": int(n_test_trips_total - n_fully_covered),
        "method": "predicted ETA = sum(predicted leg transit time) + sum(source hub's "
                  "historical average dwell); actual ETA = sum(real wall-clock leg duration)",
        "trip_level_mae_minutes": round(mae, 2),
        "trip_level_rmse_minutes": round(rmse, 2),
        "trip_level_pct_within_15pct": round(acc15, 4),
    }

    # for reference: what leg-level accuracy looked like on this same test set
    leg_mae = float(np.mean(np.abs(preds["leg_actual_time"] - preds["predicted_transit_time"])))
    leg_acc15 = within_pct(preds["leg_actual_time"].values, preds["predicted_transit_time"].values, 0.15)
    metrics["for_reference_leg_level_transit_only"] = {
        "mae_minutes": round(leg_mae, 2),
        "pct_within_15pct": round(leg_acc15, 4),
        "note": "leg-level, transit-only metric from Step 1 -- shown for comparison; "
                "NOT the metric the brief asks for.",
    }

    print("\n=== TRIP-LEVEL RESULTS (the brief's actual stated metric) ===")
    print(json.dumps(metrics, indent=2))

    with open(f"{outdir}/trip_level_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    trip_level.to_csv(f"{outdir}/trip_level_predictions.csv", index=False)
    print(f"\nSaved outputs to {outdir}/")


if __name__ == "__main__":
    main()
