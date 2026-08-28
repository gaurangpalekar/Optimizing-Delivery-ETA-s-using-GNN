"""
step1_baseline.py

Baseline (non-graph) ETA model. This is the yardstick every later graph
model (node2vec+GBM, GraphSAGE) must beat -- the brief requires the
graph advantage to be measured against this, not claimed.

Target: leg_actual_time (transit/motion time for one hub-to-hub corridor
        hop -- see the transit-vs-dwell split decided in preprocessing).

Features are restricted to what is known BEFORE the leg starts:
    - OSRM's own time/distance estimate
    - route_type (FTL vs Carting)
    - time-of-day / day-of-week
    - source/destination state
Explicitly excluded: num_scans, dwell_minutes_estimate, leg_segment_time_sum,
and anything else only known after the leg completes -- including these
would leak the outcome into the features.

Split: temporal (via common.add_temporal_split), not random -- corridors
repeat across many rows, so a random split would let the model see a
corridor's "future" behavior during training.

Run:
    python step1_baseline.py --input ./output/od_legs.csv --outdir ./output
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from common import (
    add_temporal_split,
    LEAKAGE_SAFE_NUMERIC_FEATURES,
    LEAKAGE_SAFE_CATEGORICAL_FEATURES,
    TARGET,
)


def load_and_prepare(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["od_start_time", "od_end_time"])

    # Drop rows with a non-positive or missing target -- can't evaluate
    # against a target that doesn't represent real elapsed time.
    before = len(df)
    df = df[df[TARGET] > 0].copy()
    df = df[df["leg_osrm_time"] > 0].copy()  # also needed as a feature/denominator later
    dropped = before - len(df)
    print(f"Dropped {dropped} rows ({dropped/before:.1%}) with non-positive target or osrm_time")

    return df


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    X = df[LEAKAGE_SAFE_NUMERIC_FEATURES + LEAKAGE_SAFE_CATEGORICAL_FEATURES].copy()
    for c in LEAKAGE_SAFE_CATEGORICAL_FEATURES:
        X[c] = X[c].fillna("UNKNOWN").astype("category")
    return X


def within_pct(y_true, y_pred, pct=0.15) -> float:
    """Fraction of predictions within `pct` of the true value."""
    rel_err = np.abs(y_pred - y_true) / np.abs(y_true)
    return float((rel_err <= pct).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="../data/processed/od_legs.csv")
    parser.add_argument("--outdir", default="../outputs")
    args = parser.parse_args()
    os.makedirs(f"{args.outdir}/metrics", exist_ok=True)
    os.makedirs(f"{args.outdir}/predictions", exist_ok=True)

    print("Loading od_legs.csv...")
    df = load_and_prepare(args.input)

    print("Applying temporal train/test split...")
    df, cutoff = add_temporal_split(df, date_col="od_start_date")
    print(f"  split cutoff date: {cutoff.date()}")
    print(f"  train rows: {(~df['is_test']).sum()} | test rows: {df['is_test'].sum()}")

    X = build_feature_frame(df)
    y = df[TARGET].values
    is_test = df["is_test"].values

    X_train, X_test = X[~is_test], X[is_test]
    y_train, y_test = y[~is_test], y[is_test]

    print("\nTraining HistGradientBoostingRegressor baseline...")
    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_depth=6,
        early_stopping=True,
        random_state=42,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    preds = np.clip(preds, a_min=0, a_max=None)  # time can't be negative

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    acc15 = within_pct(y_test, preds, 0.15)

    # Reference: how good is OSRM's own raw estimate, unmodified?
    # This tells you how much the model is actually adding over "just trust OSRM".
    osrm_preds = df.loc[is_test, "leg_osrm_time"].values
    osrm_mae = mean_absolute_error(y_test, osrm_preds)
    osrm_acc15 = within_pct(y_test, osrm_preds, 0.15)

    metrics = {
        "cutoff_date": str(cutoff.date()),
        "n_train": int((~is_test).sum()),
        "n_test": int(is_test.sum()),
        "baseline_model": {
            "mae_minutes": round(mae, 2),
            "rmse_minutes": round(rmse, 2),
            "pct_within_15pct": round(acc15, 4),
        },
        "raw_osrm_reference": {
            "mae_minutes": round(osrm_mae, 2),
            "pct_within_15pct": round(osrm_acc15, 4),
        },
    }

    print("\n=== RESULTS ===")
    print(json.dumps(metrics, indent=2))

    # Save everything Step 3/4 will need to reproduce this exact comparison
    metrics_path = f"{args.outdir}/metrics/step1_baseline_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved metrics: {metrics_path}")

    preds_df = df.loc[is_test, ["trip_uuid", "source_center", "destination_center",
                                  "od_start_time", TARGET]].copy()
    preds_df["predicted_transit_time"] = preds
    preds_path = f"{args.outdir}/predictions/step1_baseline_predictions.csv"
    preds_df.to_csv(preds_path, index=False)
    print(f"Saved test-set predictions: {preds_path}")

    # Feature importance via permutation would be slower; HGB gives us a
    # quick built-in view through partial dependence isn't trivial to dump
    # here, so we report simple split-based importance is not exposed by
    # HGB directly -- instead print train/test target distribution sanity
    # check, useful for the report's "cleaning decisions" section.
    print("\nTarget distribution (train) vs (test):")
    print(pd.Series(y_train).describe())
    print(pd.Series(y_test).describe())


if __name__ == "__main__":
    main()
