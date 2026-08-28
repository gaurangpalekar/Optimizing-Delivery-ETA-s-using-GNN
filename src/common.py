"""
common.py

Shared helpers so every modeling step (baseline, node2vec+GBM, GraphSAGE)
uses the EXACT same train/test split. If each script computed its own split
independently, a subtle date-boundary mismatch between steps would make the
final baseline-vs-graph-model comparison invalid.
"""

import pandas as pd

# All corridor observations fall between 2018-09-12 and 2018-10-03 (verified
# earlier). We split by date, not by row, since corridors and trips repeat
# across rows -- a random row split would leak the same corridor's future
# behavior into training.
TEST_FRACTION = 0.2


def add_temporal_split(df: pd.DataFrame, date_col: str = "od_start_date") -> pd.DataFrame:
    """
    Adds a boolean `is_test` column. The split point is the
    (1 - TEST_FRACTION) quantile of `date_col`, so ~80% of rows (by date,
    not by count) fall in train and ~20% in test, with test always being
    the more recent period.
    """
    df = df.copy()
    dates = pd.to_datetime(df[date_col])
    cutoff = dates.quantile(1 - TEST_FRACTION, interpolation="nearest")
    df["is_test"] = dates > cutoff
    return df, cutoff


LEAKAGE_SAFE_NUMERIC_FEATURES = [
    "leg_osrm_time",
    "leg_osrm_distance",
    "od_start_hour",
    "od_start_dow",
]

LEAKAGE_SAFE_CATEGORICAL_FEATURES = [
    "route_type",
    "source_state",
    "destination_state",
]

TARGET = "leg_actual_time"  # transit-time component (see Step 0 decision)
