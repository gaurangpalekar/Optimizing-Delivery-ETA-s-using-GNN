"""
step3_node2vec_gbm.py

"Graph-enhanced" ETA model per the brief's node2vec/GraphSAGE option.
Adds a node2vec-style structural embedding for the source and destination
facility of each leg as extra features on top of the exact same feature set
and model used in Step 1, so the comparison isolates the effect of adding
graph structure.

IMPLEMENTATION NOTE (read before reviewing/reusing):
    The `node2vec` and `gensim` packages are not installed in this
    environment and there is no network access to install them. Rather than
    skip node2vec, this implements its two stages directly:
      1. Biased 2nd-order random walks (the actual node2vec walk-generation
         algorithm, with return parameter p and in-out parameter q) over the
         TRAIN-period graph.
      2. Instead of training a skip-gram model via SGD (what gensim's
         word2vec does), the walk co-occurrence matrix is converted to PPMI
         (positive pointwise mutual information) and factorized with
         TruncatedSVD.
    Qiu et al. (WSDM 2018, "Network Embedding as Matrix Factorization")
    proved DeepWalk/node2vec's skip-gram objective is implicitly factorizing
    exactly this PPMI matrix -- so this produces embeddings of the same
    family through direct linear algebra instead of stochastic gradient
    descent. It is a legitimate substitution, not an approximation of
    convenience, and is documented here so the choice is traceable.

LEAKAGE / TRANSDUCTIVE LIMITATION (important, read before Step 4):
    Embeddings are computed from the TRAIN-period graph only. node2vec is
    transductive: it can only produce an embedding for a node it has seen.
    Any facility that appears ONLY in the test period has no learned
    embedding and falls back to the mean embedding vector -- a neutral but
    uninformative placeholder. The script reports how many test-set legs
    are affected. This limitation is a real motivation for trying an
    inductive model (GraphSAGE, Step 4), which can embed unseen nodes from
    their features.

Run:
    python step3_node2vec_gbm.py --input ./output/od_legs.csv --outdir ./output
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from common import (
    add_temporal_split,
    LEAKAGE_SAFE_NUMERIC_FEATURES,
    LEAKAGE_SAFE_CATEGORICAL_FEATURES,
    TARGET,
)

RNG_SEED = 42
EMBED_DIM = 16
NUM_WALKS_PER_NODE = 10
WALK_LENGTH = 40
WINDOW_SIZE = 5
P_PARAM = 1.0   # return parameter (1.0 = neutral, standard DeepWalk-like)
Q_PARAM = 1.0   # in-out parameter (1.0 = neutral; >1 biases toward local/BFS-like,
                # <1 biases toward outward/DFS-like exploration)


def build_train_graph(train_df: pd.DataFrame) -> nx.Graph:
    """Undirected, weighted by traffic volume (num legs observed on that
    corridor). Undirected because we want a structural "role/position"
    embedding, not a directional flow embedding -- and it avoids dead-end
    walks at facilities that are pure sinks or sources."""
    counts = train_df.groupby(["source_center", "destination_center"]).size().reset_index(name="weight")
    G = nx.Graph()
    for _, row in counts.iterrows():
        u, v, w = row["source_center"], row["destination_center"], row["weight"]
        if G.has_edge(u, v):
            G[u][v]["weight"] += w
        else:
            G.add_edge(u, v, weight=w)
    return G


def node2vec_walk(G: nx.Graph, start, walk_length: int, p: float, q: float, rng: np.random.Generator):
    walk = [start]
    while len(walk) < walk_length:
        cur = walk[-1]
        neighbors = list(G.neighbors(cur))
        if not neighbors:
            break
        if len(walk) == 1:
            w = np.array([G[cur][n]["weight"] for n in neighbors], dtype=float)
        else:
            prev = walk[-2]
            prev_neighbors = set(G.neighbors(prev))
            w = []
            for n in neighbors:
                base = G[cur][n]["weight"]
                if n == prev:
                    alpha = 1.0 / p
                elif n in prev_neighbors:
                    alpha = 1.0
                else:
                    alpha = 1.0 / q
                w.append(base * alpha)
            w = np.array(w, dtype=float)
        if w.sum() <= 0:
            break
        w = w / w.sum()
        nxt = neighbors[rng.choice(len(neighbors), p=w)]
        walk.append(nxt)
    return walk


def generate_walks(G: nx.Graph, num_walks: int, walk_length: int, p: float, q: float, seed: int):
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    walks = []
    for _ in range(num_walks):
        rng.shuffle(nodes)
        for n in nodes:
            walks.append(node2vec_walk(G, n, walk_length, p, q, rng))
    return walks


def walks_to_ppmi(walks, nodes, window: int) -> sparse.csr_matrix:
    idx = {n: i for i, n in enumerate(nodes)}
    n_nodes = len(nodes)
    co = sparse.lil_matrix((n_nodes, n_nodes), dtype=np.float64)

    for walk in walks:
        L = len(walk)
        for i, center in enumerate(walk):
            ci = idx[center]
            lo, hi = max(0, i - window), min(L, i + window + 1)
            for j in range(lo, hi):
                if j == i:
                    continue
                cj = idx[walk[j]]
                co[ci, cj] += 1.0

    co = co.tocsr()
    total = co.sum()
    row_sums = np.asarray(co.sum(axis=1)).flatten()
    col_sums = np.asarray(co.sum(axis=0)).flatten()

    co_coo = co.tocoo()
    data = []
    for r, c, v in zip(co_coo.row, co_coo.col, co_coo.data):
        if row_sums[r] == 0 or col_sums[c] == 0:
            continue
        pmi = np.log((v * total) / (row_sums[r] * col_sums[c]) + 1e-12)
        data.append(max(pmi, 0.0))  # PPMI: clip negative PMI to 0
    ppmi = sparse.csr_matrix((data, (co_coo.row, co_coo.col)), shape=co.shape)
    return ppmi


def compute_node2vec_embeddings(train_df: pd.DataFrame):
    print("  building train-period graph for embedding...")
    G = build_train_graph(train_df)
    print(f"    nodes: {G.number_of_nodes()}, edges: {G.number_of_edges()}")

    print(f"  generating {NUM_WALKS_PER_NODE} walks/node, length {WALK_LENGTH} "
          f"(p={P_PARAM}, q={Q_PARAM})...")
    walks = generate_walks(G, NUM_WALKS_PER_NODE, WALK_LENGTH, P_PARAM, Q_PARAM, RNG_SEED)

    nodes = list(G.nodes())
    print("  building PPMI co-occurrence matrix from walks...")
    ppmi = walks_to_ppmi(walks, nodes, WINDOW_SIZE)

    print(f"  factorizing with TruncatedSVD (dim={EMBED_DIM})...")
    svd = TruncatedSVD(n_components=EMBED_DIM, random_state=RNG_SEED)
    emb = svd.fit_transform(ppmi)
    print(f"    explained variance ratio (sum): {svd.explained_variance_ratio_.sum():.3f}")

    emb_df = pd.DataFrame(emb, index=nodes, columns=[f"emb_{i}" for i in range(EMBED_DIM)])
    return emb_df


def attach_embeddings(df: pd.DataFrame, emb_df: pd.DataFrame) -> pd.DataFrame:
    mean_vec = emb_df.mean(axis=0)
    src = df["source_center"].map(lambda n: emb_df.loc[n] if n in emb_df.index else mean_vec)
    dst = df["destination_center"].map(lambda n: emb_df.loc[n] if n in emb_df.index else mean_vec)
    src_df = pd.DataFrame(src.tolist(), index=df.index).add_prefix("src_")
    dst_df = pd.DataFrame(dst.tolist(), index=df.index).add_prefix("dst_")

    unseen_src = ~df["source_center"].isin(emb_df.index)
    unseen_dst = ~df["destination_center"].isin(emb_df.index)
    df = df.copy()
    df["node2vec_unseen_node"] = unseen_src | unseen_dst

    return pd.concat([df, src_df, dst_df], axis=1)


def within_pct(y_true, y_pred, pct=0.15) -> float:
    rel_err = np.abs(y_pred - y_true) / np.abs(y_true)
    return float((rel_err <= pct).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="../data/processed/od_legs.csv")
    parser.add_argument("--outdir", default="../outputs")
    args = parser.parse_args()
    os.makedirs(f"{args.outdir}/metrics", exist_ok=True)
    os.makedirs(f"{args.outdir}/embeddings", exist_ok=True)

    print("Loading od_legs.csv and applying the SAME temporal split as Step 1/2...")
    df = pd.read_csv(args.input, parse_dates=["od_start_time", "od_end_time"])
    df = df[(df["leg_actual_time"] > 0) & (df["leg_osrm_time"] > 0)].copy()
    df, cutoff = add_temporal_split(df, date_col="od_start_date")
    train_df = df[~df["is_test"]].copy()
    print(f"  cutoff: {cutoff.date()} | train legs: {len(train_df)} | test legs: {df['is_test'].sum()}")

    print("\nComputing node2vec-style embeddings from TRAIN graph only...")
    emb_df = compute_node2vec_embeddings(train_df)

    print("\nAttaching source/destination embeddings to every leg...")
    df = attach_embeddings(df, emb_df)
    n_unseen_test = df.loc[df["is_test"], "node2vec_unseen_node"].sum()
    n_test = df["is_test"].sum()
    print(f"  test legs touching a facility unseen in train (transductive limitation): "
          f"{n_unseen_test}/{n_test} ({n_unseen_test/n_test:.1%})")

    emb_cols = [c for c in df.columns if c.startswith("src_emb_") or c.startswith("dst_emb_")]
    feature_cols = LEAKAGE_SAFE_NUMERIC_FEATURES + emb_cols
    X = df[feature_cols + LEAKAGE_SAFE_CATEGORICAL_FEATURES].copy()
    for c in LEAKAGE_SAFE_CATEGORICAL_FEATURES:
        X[c] = X[c].fillna("UNKNOWN").astype("category")
    y = df[TARGET].values
    is_test = df["is_test"].values

    X_train, X_test = X[~is_test], X[is_test]
    y_train, y_test = y[~is_test], y[is_test]

    print("\nTraining HistGradientBoostingRegressor (baseline features + node2vec embeddings)...")
    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_depth=6,
        early_stopping=True,
        random_state=42,
    )
    model.fit(X_train, y_train)
    preds = np.clip(model.predict(X_test), a_min=0, a_max=None)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    acc15 = within_pct(y_test, preds, 0.15)

    # same breakdown for legs where node2vec had a real (non-fallback) embedding
    seen_mask = ~df.loc[is_test, "node2vec_unseen_node"].values
    if seen_mask.sum() > 0:
        mae_seen = mean_absolute_error(y_test[seen_mask], preds[seen_mask])
        acc15_seen = within_pct(y_test[seen_mask], preds[seen_mask], 0.15)
    else:
        mae_seen, acc15_seen = None, None

    with open(f"{args.outdir}/metrics/step1_baseline_metrics.json") as f:
        baseline_metrics = json.load(f)

    metrics = {
        "cutoff_date": str(cutoff.date()),
        "n_train": int((~is_test).sum()),
        "n_test": int(is_test.sum()),
        "pct_test_legs_with_unseen_node": round(float(n_unseen_test / n_test), 4),
        "node2vec_gbm_model": {
            "mae_minutes": round(mae, 2),
            "rmse_minutes": round(rmse, 2),
            "pct_within_15pct": round(acc15, 4),
        },
        "node2vec_gbm_model_seen_nodes_only": {
            "mae_minutes": round(mae_seen, 2) if mae_seen is not None else None,
            "pct_within_15pct": round(acc15_seen, 4) if acc15_seen is not None else None,
        },
        "step1_baseline_for_comparison": baseline_metrics["baseline_model"],
    }
    metrics["improvement_vs_baseline"] = {
        "mae_reduction_minutes": round(baseline_metrics["baseline_model"]["mae_minutes"] - mae, 2),
        "mae_reduction_pct": round(
            1 - mae / baseline_metrics["baseline_model"]["mae_minutes"], 4
        ),
        "acc15_gain_pp": round(
            (acc15 - baseline_metrics["baseline_model"]["pct_within_15pct"]) * 100, 2
        ),
    }

    print("\n=== RESULTS ===")
    print(json.dumps(metrics, indent=2))

    metrics_path = f"{args.outdir}/metrics/step3_node2vec_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved metrics: {metrics_path}")

    emb_path = f"{args.outdir}/embeddings/step3_node_embeddings.csv"
    emb_df.to_csv(emb_path)
    print(f"Saved embeddings: {emb_path}")


if __name__ == "__main__":
    main()
