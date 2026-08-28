"""
step2_graph.py

Builds the directed logistics graph (facilities = nodes, corridors = edges)
and runs the bottleneck & corridor audit deliverable.

Leakage discipline: edge weights (delay ratios, breach rates) are computed
using ONLY the train-period rows from the exact same temporal split used in
Step 1 (via common.add_temporal_split). If test-period rows leaked into edge
weight computation, both the graph metrics AND any model trained on top of
them (node2vec/GraphSAGE in Steps 3-4) would be evaluated on information
they implicitly saw already.

Two separate signals are produced, matching the transit-vs-dwell split
decided during preprocessing:
    - EDGE metrics: corridor-level transit delay (a road/routing problem)
    - NODE metrics: facility-level dwell time (a hub processing problem)
      alongside standard graph structure metrics (betweenness, degree,
      clustering) that indicate a facility's structural importance
      regardless of whether it's currently slow.

A hub that is structurally critical (high betweenness) AND slow (high
dwell or sits on high-breach corridors) is a genuine bottleneck worth
fixing. A hub that is just structurally critical but fast is not -- this
distinction is the core of the "elegant" audit the brief asks for.

Run:
    python step2_graph.py --input ./output/od_legs.csv --outdir ./output
"""

import argparse
import os

import networkx as nx
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import add_temporal_split

MIN_LEGS_FOR_RELIABLE_EDGE = 3  # corridors with fewer observations are kept but flagged low-confidence
CHRONIC_DELAY_THRESHOLD = 1.20  # >20% over OSRM, per the brief


def build_corridor_edges(train_df: pd.DataFrame) -> pd.DataFrame:
    """One row per corridor (source_center -> destination_center), aggregated
    over the train period only."""
    g = train_df.groupby(["source_center", "destination_center"]).agg(
        source_name=("source_name", "first"),
        destination_name=("destination_name", "first"),
        num_legs_train=("delay_ratio_transit", "size"),
        mean_delay_ratio=("delay_ratio_transit", "mean"),
        median_delay_ratio=("delay_ratio_transit", "median"),
        breach_rate=("breaches_20pct_threshold", "mean"),
        total_delay_minutes=("delay_minutes", "sum"),
        mean_osrm_time=("leg_osrm_time", "mean"),
        route_type_mode=("route_type", lambda s: s.mode().iloc[0]),
    ).reset_index()

    g["low_confidence"] = g["num_legs_train"] < MIN_LEGS_FOR_RELIABLE_EDGE
    g["chronically_delayed"] = g["mean_delay_ratio"] > CHRONIC_DELAY_THRESHOLD

    # SLA breach contribution: not just "is this corridor slow" but "how much
    # total delay has it generated" -- a corridor with a mild breach rate but
    # huge volume can matter more than a rare, severely delayed one.
    g["sla_breach_contribution"] = g["total_delay_minutes"].clip(lower=0)

    return g


def build_node_features(train_df: pd.DataFrame, corridor_edges: pd.DataFrame) -> pd.DataFrame:
    """Facility-level (hub) features: dwell time as source vs. as destination,
    plus graph structure metrics computed below and merged in main()."""
    outbound = train_df.groupby("source_center").agg(
        avg_outbound_dwell=("dwell_minutes_estimate", "mean"),
        n_outbound_legs=("dwell_minutes_estimate", "size"),
    )
    inbound = train_df.groupby("destination_center").agg(
        avg_inbound_dwell=("dwell_minutes_estimate", "mean"),
        n_inbound_legs=("dwell_minutes_estimate", "size"),
    )
    names_src = train_df[["source_center", "source_name", "source_state"]].drop_duplicates(
        "source_center").rename(columns={"source_center": "facility_id",
                                          "source_name": "facility_name",
                                          "source_state": "facility_state"})
    names_dst = train_df[["destination_center", "destination_name", "destination_state"]].drop_duplicates(
        "destination_center").rename(columns={"destination_center": "facility_id",
                                               "destination_name": "facility_name",
                                               "destination_state": "facility_state"})
    names = pd.concat([names_src, names_dst]).drop_duplicates("facility_id").set_index("facility_id")

    nodes = names.join(outbound).join(inbound)
    nodes["avg_outbound_dwell"] = nodes["avg_outbound_dwell"].fillna(0)
    nodes["avg_inbound_dwell"] = nodes["avg_inbound_dwell"].fillna(0)
    nodes["n_outbound_legs"] = nodes["n_outbound_legs"].fillna(0)
    nodes["n_inbound_legs"] = nodes["n_inbound_legs"].fillna(0)
    # weighted combined dwell score across both roles this facility plays
    total_legs = nodes["n_outbound_legs"] + nodes["n_inbound_legs"]
    nodes["hub_dwell_score"] = np.where(
        total_legs > 0,
        (nodes["avg_outbound_dwell"] * nodes["n_outbound_legs"]
         + nodes["avg_inbound_dwell"] * nodes["n_inbound_legs"]) / total_legs.replace(0, np.nan),
        0.0,
    )
    nodes["total_legs_observed"] = total_legs
    # A facility observed once or twice can show an extreme dwell average
    # purely by chance (a single delayed shipment). Flag rather than
    # silently drop, so it's excluded from bottleneck RANKING but still
    # visible in the full export.
    nodes["low_confidence_node"] = total_legs < MIN_LEGS_FOR_RELIABLE_EDGE
    return nodes.reset_index()


def build_graph(corridor_edges: pd.DataFrame) -> nx.DiGraph:
    G = nx.DiGraph()
    for _, row in corridor_edges.iterrows():
        G.add_edge(
            row["source_center"], row["destination_center"],
            weight=row["mean_delay_ratio"],
            num_legs=row["num_legs_train"],
            breach_rate=row["breach_rate"],
            total_delay_minutes=row["total_delay_minutes"],
        )
    return G


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="../data/processed/od_legs.csv")
    parser.add_argument("--outdir", default="../outputs")
    args = parser.parse_args()
    os.makedirs(f"{args.outdir}/graph_tables", exist_ok=True)
    os.makedirs(f"{args.outdir}/figures", exist_ok=True)

    print("Loading od_legs.csv and applying the SAME temporal split as Step 1...")
    df = pd.read_csv(args.input, parse_dates=["od_start_time", "od_end_time"])
    df = df[(df["leg_actual_time"] > 0) & (df["leg_osrm_time"] > 0)].copy()
    df, cutoff = add_temporal_split(df, date_col="od_start_date")
    train_df = df[~df["is_test"]].copy()
    print(f"  cutoff: {cutoff.date()} | train legs: {len(train_df)} | test legs: {df['is_test'].sum()}")

    print("\nBuilding corridor (edge) table from TRAIN period only...")
    corridor_edges = build_corridor_edges(train_df)
    print(f"  {len(corridor_edges)} corridors")
    print(f"  chronically delayed corridors (mean delay ratio > {CHRONIC_DELAY_THRESHOLD}): "
          f"{corridor_edges['chronically_delayed'].sum()} "
          f"({corridor_edges['chronically_delayed'].mean():.1%})")
    print("  NOTE: this threshold barely discriminates here -- the median leg already runs at "
          "~1.9x OSRM (see Step 1's baseline distribution), so >20% catches nearly everything. "
          "Use sla_breach_contribution (total excess minutes) to rank severity instead of the "
          "binary flag alone.")
    print(f"  low-confidence corridors (<{MIN_LEGS_FOR_RELIABLE_EDGE} train legs): "
          f"{corridor_edges['low_confidence'].sum()} ({corridor_edges['low_confidence'].mean():.1%})")

    print("\nBuilding node (facility) dwell features from TRAIN period only...")
    node_features = build_node_features(train_df, corridor_edges)
    print(f"  {len(node_features)} facilities")

    print("\nConstructing directed graph and computing structural metrics...")
    G = build_graph(corridor_edges)
    print(f"  nodes: {G.number_of_nodes()}, edges: {G.number_of_edges()}")

    betweenness = nx.betweenness_centrality(G, weight=None, normalized=True)
    in_degree = dict(G.in_degree())
    out_degree = dict(G.out_degree())
    # clustering requires an undirected view
    clustering = nx.clustering(G.to_undirected())

    struct = pd.DataFrame({
        "facility_id": list(betweenness.keys()),
        "betweenness_centrality": list(betweenness.values()),
    })
    struct["in_degree"] = struct["facility_id"].map(in_degree)
    struct["out_degree"] = struct["facility_id"].map(out_degree)
    struct["clustering_coefficient"] = struct["facility_id"].map(clustering)

    node_features = node_features.merge(struct, on="facility_id", how="left")

    # A genuine bottleneck combines structural importance with actual slowness.
    # Normalize both 0-1 and combine -- simple, interpretable, and traceable
    # (no black-box weighting scheme to defend).
    def normalize(s):
        rng = s.max() - s.min()
        return (s - s.min()) / rng if rng > 0 else s * 0

    node_features["bottleneck_score"] = (
        normalize(node_features["betweenness_centrality"])
        + normalize(node_features["hub_dwell_score"])
    ) / 2

    node_features = node_features.sort_values("bottleneck_score", ascending=False)
    corridor_edges = corridor_edges.sort_values("sla_breach_contribution", ascending=False)

    # Ranking view used for reporting: exclude thin-support facilities so a
    # single outlier shipment can't masquerade as a structural bottleneck.
    # (Full unfiltered table is still saved to CSV below.)
    node_features_for_ranking = node_features[~node_features["low_confidence_node"]].copy()

    # --- save ---
    node_path = f"{args.outdir}/graph_tables/step2_node_features.csv"
    edge_path = f"{args.outdir}/graph_tables/step2_corridor_edges.csv"
    node_features.to_csv(node_path, index=False)
    corridor_edges.to_csv(edge_path, index=False)
    print(f"\nSaved: {node_path}")
    print(f"Saved: {edge_path}")

    # --- top-N reports ---
    print("\n=== TOP 10 BOTTLENECK HUBS (structural importance + dwell, min. 3 legs observed) ===")
    top_hubs = node_features_for_ranking.head(10)[
        ["facility_id", "facility_name", "facility_state", "betweenness_centrality",
         "hub_dwell_score", "total_legs_observed", "bottleneck_score"]
    ]
    print(top_hubs.to_string(index=False))

    print("\n=== TOP 10 CHRONICALLY DELAYED CORRIDORS (by total SLA breach minutes) ===")
    top_corridors = corridor_edges[corridor_edges["low_confidence"] == False].head(10)[
        ["source_name", "destination_name", "num_legs_train", "mean_delay_ratio",
         "breach_rate", "sla_breach_contribution"]
    ]
    print(top_corridors.to_string(index=False))

    # --- plots ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    top_hubs_plot = node_features_for_ranking.head(15).iloc[::-1]
    axes[0].barh(top_hubs_plot["facility_name"], top_hubs_plot["bottleneck_score"], color="#c0392b")
    axes[0].set_title("Top 15 Bottleneck Hubs\n(betweenness centrality + dwell, normalized & combined)")
    axes[0].set_xlabel("Bottleneck score")

    top_corr_plot = corridor_edges[~corridor_edges["low_confidence"]].head(15).iloc[::-1]
    labels = top_corr_plot["source_name"].str.slice(0, 15) + " -> " + top_corr_plot["destination_name"].str.slice(0, 15)
    axes[1].barh(labels, top_corr_plot["sla_breach_contribution"], color="#2980b9")
    axes[1].set_title("Top 15 Chronically Delayed Corridors\n(total excess minutes over OSRM, train period)")
    axes[1].set_xlabel("Total delay minutes")

    plt.tight_layout()
    fig_path = f"{args.outdir}/figures/step2_bottleneck_audit.png"
    plt.savefig(fig_path, dpi=130)
    print(f"\nSaved chart: {fig_path}")


if __name__ == "__main__":
    main()
