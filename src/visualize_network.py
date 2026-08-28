"""
visualize_network.py

Visualizes the Delhivery logistics network built in Step 2.

NOTE ON TERMINOLOGY: this is *graph visualization*, not a GNN. A GNN
(GraphSAGE) is a predictive model that learns from graph structure -- that's
Step 4, still unbuilt. This script draws the network so you can see it:
which facilities are hubs, which corridors are slow, how the network is
shaped. Both use the same underlying graph, but this one doesn't learn
anything -- it just renders what's already there.

Produces four views (each saved as a PNG):
    1. full_network        - all 1,600+ facilities, positioned by structure
    2. core_network        - top-N facilities by traffic, labeled & readable
    3. bottleneck_map      - same core, colored by bottleneck severity
    4. state_network       - facilities collapsed to state level

Run:
    python visualize_network.py --outdir ./output
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from common import add_temporal_split

SEED = 42


def load_graph_data(od_legs_path: str, nodes_path: str, edges_path: str):
    """Rebuild the same train-period graph used in Step 2, plus the
    precomputed node/edge attribute tables."""
    df = pd.read_csv(od_legs_path, parse_dates=["od_start_time", "od_end_time"])
    df = df[(df["leg_actual_time"] > 0) & (df["leg_osrm_time"] > 0)].copy()
    df, _ = add_temporal_split(df, date_col="od_start_date")
    train_df = df[~df["is_test"]].copy()

    nodes = pd.read_csv(nodes_path)
    edges = pd.read_csv(edges_path)
    return train_df, nodes, edges


def build_graph(edges: pd.DataFrame, nodes: pd.DataFrame) -> nx.DiGraph:
    G = nx.DiGraph()
    node_lookup = nodes.set_index("facility_id")
    for _, r in edges.iterrows():
        G.add_edge(
            r["source_center"], r["destination_center"],
            num_legs=r["num_legs_train"],
            delay_ratio=r["mean_delay_ratio"],
            sla_contribution=r["sla_breach_contribution"],
        )
    for n in G.nodes():
        if n in node_lookup.index:
            row = node_lookup.loc[n]
            G.nodes[n]["name"] = row["facility_name"]
            G.nodes[n]["state"] = row["facility_state"]
            G.nodes[n]["dwell"] = row["hub_dwell_score"]
            G.nodes[n]["betweenness"] = row["betweenness_centrality"]
            G.nodes[n]["bottleneck"] = row["bottleneck_score"]
            G.nodes[n]["traffic"] = row["total_legs_observed"]
        else:
            G.nodes[n]["name"] = n
            G.nodes[n]["state"] = "Unknown"
            for k in ("dwell", "betweenness", "bottleneck", "traffic"):
                G.nodes[n][k] = 0.0
    return G


def plot_full_network(G: nx.DiGraph, outpath: str):
    """Whole network. Too dense to label, but shows overall shape: whether
    it's one connected mass or several regional clusters."""
    print("  computing layout for full network (this is the slow one)...")
    UG = G.to_undirected()
    pos = nx.spring_layout(UG, seed=SEED, k=0.15, iterations=30)

    traffic = np.array([G.nodes[n]["traffic"] for n in G.nodes()])
    sizes = 2 + 60 * (traffic / traffic.max() if traffic.max() > 0 else traffic)
    bottleneck = np.array([G.nodes[n]["bottleneck"] for n in G.nodes()])

    fig, ax = plt.subplots(figsize=(16, 14))
    nx.draw_networkx_edges(UG, pos, ax=ax, alpha=0.12, width=0.4, edge_color="#7f8c8d")
    sc = nx.draw_networkx_nodes(
        UG, pos, ax=ax, node_size=sizes, node_color=bottleneck,
        cmap="YlOrRd", linewidths=0.2, edgecolors="#2c3e50",
    )
    plt.colorbar(sc, ax=ax, shrink=0.6, label="Bottleneck score (centrality + dwell)")

    n_components = nx.number_connected_components(UG)
    ax.set_title(
        f"Delhivery Logistics Network — Full View\n"
        f"{G.number_of_nodes():,} facilities, {G.number_of_edges():,} corridors, "
        f"{n_components} disconnected component(s)\n"
        f"Node size = traffic volume, color = bottleneck severity",
        fontsize=14,
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  saved: {outpath}")
    return n_components


def plot_core_network(G: nx.DiGraph, outpath: str, top_n: int = 60):
    """The busiest facilities only -- readable, labeled, and much more
    useful for a slide or memo than the full hairball."""
    traffic = {n: G.nodes[n]["traffic"] for n in G.nodes()}
    top_nodes = sorted(traffic, key=traffic.get, reverse=True)[:top_n]
    SG = G.subgraph(top_nodes).copy()

    pos = nx.spring_layout(SG.to_undirected(), seed=SEED, k=0.5, iterations=60)

    sizes = [80 + 900 * (G.nodes[n]["traffic"] / max(traffic.values())) for n in SG.nodes()]
    colors = [G.nodes[n]["dwell"] for n in SG.nodes()]

    # edge width by traffic, color by delay severity
    ew = np.array([SG[u][v]["num_legs"] for u, v in SG.edges()], dtype=float)
    ew = 0.3 + 3.0 * (ew / ew.max()) if len(ew) and ew.max() > 0 else ew
    ec = [SG[u][v]["delay_ratio"] for u, v in SG.edges()]

    fig, ax = plt.subplots(figsize=(18, 14))
    edges_drawn = nx.draw_networkx_edges(
        SG, pos, ax=ax, width=ew, edge_color=ec, edge_cmap=plt.cm.coolwarm,
        alpha=0.6, arrows=True, arrowsize=8, connectionstyle="arc3,rad=0.08",
    )
    sc = nx.draw_networkx_nodes(
        SG, pos, ax=ax, node_size=sizes, node_color=colors,
        cmap="YlOrRd", linewidths=0.6, edgecolors="#2c3e50",
    )
    labels = {n: G.nodes[n]["name"].split(" (")[0][:18] for n in SG.nodes()}
    nx.draw_networkx_labels(SG, pos, labels, ax=ax, font_size=7)

    plt.colorbar(sc, ax=ax, shrink=0.5, label="Avg hub dwell (min)")
    ax.set_title(
        f"Core Network — Top {top_n} Facilities by Traffic\n"
        f"Node size = traffic, node color = dwell time, "
        f"edge width = corridor volume, edge color = delay ratio (blue=fast, red=slow)",
        fontsize=13,
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  saved: {outpath}")


def plot_bottleneck_map(G: nx.DiGraph, nodes: pd.DataFrame, outpath: str, top_n: int = 40):
    """Zoom in on the worst bottleneck hubs and everything directly touching
    them -- this is the 'where do we intervene' view."""
    ranked = nodes[~nodes["low_confidence_node"]].nlargest(top_n, "bottleneck_score")
    focal = set(ranked["facility_id"])

    neighbors = set()
    for n in focal:
        if n in G:
            neighbors.update(G.predecessors(n))
            neighbors.update(G.successors(n))
    keep = focal | neighbors
    SG = G.subgraph([n for n in keep if n in G]).copy()

    pos = nx.spring_layout(SG.to_undirected(), seed=SEED, k=0.4, iterations=50)

    node_colors, node_sizes = [], []
    for n in SG.nodes():
        if n in focal:
            node_colors.append(G.nodes[n]["bottleneck"])
            node_sizes.append(120 + 800 * G.nodes[n]["bottleneck"])
        else:
            node_colors.append(0.0)
            node_sizes.append(25)

    fig, ax = plt.subplots(figsize=(18, 14))
    nx.draw_networkx_edges(SG, pos, ax=ax, alpha=0.2, width=0.5,
                            edge_color="#95a5a6", arrows=False)
    sc = nx.draw_networkx_nodes(
        SG, pos, ax=ax, node_size=node_sizes, node_color=node_colors,
        cmap="Reds", vmin=0, vmax=max(node_colors) if node_colors else 1,
        linewidths=0.5, edgecolors="#2c3e50",
    )
    labels = {n: G.nodes[n]["name"].split(" (")[0][:16] for n in focal if n in SG}
    nx.draw_networkx_labels(SG, pos, labels, ax=ax, font_size=8, font_weight="bold")

    plt.colorbar(sc, ax=ax, shrink=0.5, label="Bottleneck score")
    ax.set_title(
        f"Bottleneck Map — Top {top_n} Problem Hubs (labeled) and Their Direct Connections\n"
        f"Only hubs with >= 3 observed legs are eligible to rank",
        fontsize=13,
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  saved: {outpath}")


def plot_state_network(train_df: pd.DataFrame, outpath: str):
    """Collapse facilities to their state. Much simpler graph -- good for
    showing the national picture in a memo."""
    st = train_df.dropna(subset=["source_state", "destination_state"])
    agg = st.groupby(["source_state", "destination_state"]).agg(
        num_legs=("delay_ratio_transit", "size"),
        mean_delay=("delay_ratio_transit", "mean"),
    ).reset_index()
    agg = agg[agg["num_legs"] >= 5]  # drop noise-level state pairs

    SG = nx.DiGraph()
    for _, r in agg.iterrows():
        SG.add_edge(r["source_state"], r["destination_state"],
                    num_legs=r["num_legs"], mean_delay=r["mean_delay"])

    volume = {}
    for s in SG.nodes():
        volume[s] = (agg[agg["source_state"] == s]["num_legs"].sum()
                     + agg[agg["destination_state"] == s]["num_legs"].sum())

    pos = nx.spring_layout(SG.to_undirected(), seed=SEED, k=0.8, iterations=80)
    sizes = [200 + 3000 * (volume[s] / max(volume.values())) for s in SG.nodes()]

    ew = np.array([SG[u][v]["num_legs"] for u, v in SG.edges()], dtype=float)
    ew = 0.4 + 4.0 * (ew / ew.max())
    ec = [SG[u][v]["mean_delay"] for u, v in SG.edges()]

    fig, ax = plt.subplots(figsize=(16, 13))
    nx.draw_networkx_edges(SG, pos, ax=ax, width=ew, edge_color=ec,
                            edge_cmap=plt.cm.coolwarm, alpha=0.55,
                            arrows=True, arrowsize=10,
                            connectionstyle="arc3,rad=0.1")
    nx.draw_networkx_nodes(SG, pos, ax=ax, node_size=sizes,
                            node_color="#34495e", linewidths=0.8,
                            edgecolors="white")
    nx.draw_networkx_labels(SG, pos, ax=ax, font_size=9,
                             font_color="white", font_weight="bold")
    ax.set_title(
        "State-Level Network — Interstate Corridors (>= 5 legs)\n"
        "Node size = total leg volume, edge width = corridor volume, "
        "edge color = mean delay ratio (blue=fast, red=slow)",
        fontsize=13,
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  saved: {outpath}")


def print_network_stats(G: nx.DiGraph, n_components: int):
    UG = G.to_undirected()
    degrees = [d for _, d in UG.degree()]
    largest = max(nx.connected_components(UG), key=len)
    print("\n=== NETWORK STRUCTURE SUMMARY ===")
    print(f"Facilities (nodes):        {G.number_of_nodes():,}")
    print(f"Corridors (edges):         {G.number_of_edges():,}")
    print(f"Connected components:      {n_components}")
    print(f"Largest component size:    {len(largest):,} "
          f"({len(largest)/G.number_of_nodes():.1%} of network)")
    print(f"Mean degree:               {np.mean(degrees):.2f}")
    print(f"Median degree:             {np.median(degrees):.0f}")
    print(f"Max degree:                {max(degrees)}")
    print(f"Network density:           {nx.density(G):.5f}")
    iso = sum(1 for d in degrees if d == 1)
    print(f"Leaf facilities (degree 1): {iso:,} ({iso/len(degrees):.1%})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="../outputs/figures")
    parser.add_argument("--od-legs", default="../data/processed/od_legs.csv")
    parser.add_argument("--nodes", default="../outputs/graph_tables/step2_node_features.csv")
    parser.add_argument("--edges", default="../outputs/graph_tables/step2_corridor_edges.csv")
    parser.add_argument("--top-n-core", type=int, default=60)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    print("Loading graph data...")
    train_df, nodes, edges = load_graph_data(args.od_legs, args.nodes, args.edges)
    G = build_graph(edges, nodes)

    print("\nGenerating visualizations...")
    n_comp = plot_full_network(G, f"{args.outdir}/viz_1_full_network.png")
    plot_core_network(G, f"{args.outdir}/viz_2_core_network.png", args.top_n_core)
    plot_bottleneck_map(G, nodes, f"{args.outdir}/viz_3_bottleneck_map.png")
    plot_state_network(train_df, f"{args.outdir}/viz_4_state_network.png")

    print_network_stats(G, n_comp)


if __name__ == "__main__":
    main()
