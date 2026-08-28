"""Visualise the facility graph used by the GraphSAGE models.

The graph is built from distinct source/destination pairs in the training
period only, matching the GraphSAGE scripts.  This is the input graph that
GraphSAGE aggregates over; GraphSAGE learns node embeddings from it but does
not add or remove route connections.

Run:
    .venv/bin/python plot_graphsage_network.py \
        --input od_legs.csv --nodes step2_node_features.csv \
        --output graphsage_network.png
"""

import argparse

import matplotlib

# This script produces a PNG and should also work in a terminal-only session.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import networkx as nx
import numpy as np
import pandas as pd

from common import TARGET, add_temporal_split


def make_graph(train_df: pd.DataFrame) -> nx.Graph:
    """Build the undirected, route-volume-weighted GraphSAGE input graph."""
    routes = (
        train_df.groupby(["source_center", "destination_center"], as_index=False)
        .size()
        .rename(columns={"size": "legs"})
    )
    graph = nx.Graph()
    for source, destination, legs in routes.itertuples(index=False):
        if source != destination:
            graph.add_edge(source, destination, legs=int(legs))
    return graph


def node_attributes(graph: nx.Graph, train_df: pd.DataFrame, node_stats: pd.DataFrame):
    """Return traffic, dwell score, and display label for each facility."""
    traffic = pd.concat([train_df["source_center"], train_df["destination_center"]]).value_counts()
    stats = node_stats.drop_duplicates("facility_id").set_index("facility_id")
    attrs = {}
    for node in graph.nodes:
        row = stats.loc[node] if node in stats.index else None
        attrs[node] = {
            "traffic": float(traffic.get(node, 0)),
            "dwell": float(row["hub_dwell_score"]) if row is not None else 0.0,
            "label": str(row["facility_name"]) if row is not None and pd.notna(row["facility_name"]) else str(node),
        }
    return attrs


def draw_network(ax, graph, attrs, positions, title, label_count=0):
    nodes = list(graph.nodes)
    traffic = np.array([attrs[node]["traffic"] for node in nodes])
    dwell = np.array([attrs[node]["dwell"] for node in nodes])
    edge_weights = np.array([data["legs"] for _, _, data in graph.edges(data=True)])

    node_size = 8 + 140 * np.log1p(traffic) / max(np.log1p(traffic).max(), 1)
    dwell_norm = Normalize(vmin=np.nanpercentile(dwell, 2), vmax=np.nanpercentile(dwell, 98))
    edge_width = 0.15 + 1.8 * np.log1p(edge_weights) / max(np.log1p(edge_weights).max(), 1)

    nx.draw_networkx_edges(
        graph, positions, ax=ax, width=edge_width, edge_color="#62748a", alpha=0.17
    )
    nx.draw_networkx_nodes(
        graph, positions, ax=ax, node_size=node_size, node_color=dwell,
        cmap="plasma", vmin=dwell_norm.vmin, vmax=dwell_norm.vmax,
        linewidths=0.15, edgecolors="#172033", alpha=0.92,
    )

    if label_count:
        important = sorted(nodes, key=lambda node: attrs[node]["traffic"], reverse=True)[:label_count]
        labels = {node: attrs[node]["label"] for node in important}
        nx.draw_networkx_labels(graph, positions, labels=labels, font_size=6, ax=ax)

    ax.set_title(title, fontsize=12, weight="bold")
    ax.axis("off")
    return ScalarMappable(norm=dwell_norm, cmap="plasma")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="../data/processed/od_legs.csv")
    parser.add_argument("--nodes", default="../outputs/graph_tables/step2_node_features.csv")
    parser.add_argument("--output", default="../outputs/figures/graphsage_network.png")
    parser.add_argument("--top-n", type=int, default=120, help="number of high-traffic hubs in the readable core")
    args = parser.parse_args()

    df = pd.read_csv(args.input, parse_dates=["od_start_time", "od_end_time"])
    df = df[(df[TARGET] > 0) & (df["leg_osrm_time"] > 0)].copy().reset_index(drop=True)
    df, cutoff = add_temporal_split(df, date_col="od_start_date")
    train_df = df[~df["is_test"]]
    graph = make_graph(train_df)
    attrs = node_attributes(graph, train_df, pd.read_csv(args.nodes))

    ranked_nodes = sorted(graph.nodes, key=lambda node: attrs[node]["traffic"], reverse=True)
    core = graph.subgraph(ranked_nodes[:args.top_n]).copy()

    # Fixed layout makes reruns comparable. The core layout is independent so
    # its hubs and routes remain legible instead of becoming a hairball.
    overview_pos = nx.spring_layout(graph, seed=42, k=0.17, iterations=80)
    core_pos = nx.spring_layout(core, seed=42, k=0.42, iterations=150)

    fig, axes = plt.subplots(1, 2, figsize=(22, 11), constrained_layout=True)
    mapper = draw_network(
        axes[0], graph, attrs, overview_pos,
        f"All GraphSAGE training-network facilities\n{graph.number_of_nodes():,} hubs · {graph.number_of_edges():,} undirected routes",
    )
    draw_network(
        axes[1], core, attrs, core_pos,
        f"Top {core.number_of_nodes():,} facilities by training traffic\n{core.number_of_edges():,} routes between selected hubs",
        label_count=15,
    )
    colorbar = fig.colorbar(mapper, ax=axes, shrink=0.68, pad=0.01)
    colorbar.set_label("Hub dwell score (colour)")
    fig.suptitle(
        f"GraphSAGE input graph — training legs through {cutoff.date()}\n"
        "Node area: facility traffic · Edge width: number of training legs",
        fontsize=15,
        weight="bold",
    )
    fig.savefig(args.output, dpi=220, bbox_inches="tight", facecolor="white")
    print(f"Saved {args.output}")
    print(f"Training graph: {graph.number_of_nodes()} facilities, {graph.number_of_edges()} routes")


if __name__ == "__main__":
    main()
