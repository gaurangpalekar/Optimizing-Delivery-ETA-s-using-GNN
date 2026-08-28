"""
step4_graphsage_numpy.py

GraphSAGE (Step 4) implemented from scratch in NumPy with manual backprop.

WHY A FROM-SCRATCH IMPLEMENTATION:
    torch / torch_geometric are not installed in the environment this was
    developed in and there is no network access to install them. Rather than
    ship an untested script, this implements GraphSAGE directly so real
    benchmark numbers can be produced on the same train/test split as
    Steps 1 and 3. A PyTorch Geometric version of the same model is provided
    separately (step4_graphsage_pyg.py) for running on a machine with the
    libraries available -- prefer that one for the final submission if you
    can run it; use this to understand what the model is actually doing.

WHAT GRAPHSAGE DOES (and how it differs from node2vec in Step 3):
    node2vec learns a node's embedding purely from its POSITION in the graph
    (who it's connected to). It is transductive: a facility never seen during
    training has no embedding at all.

    GraphSAGE instead learns a FUNCTION that builds a node's embedding by
    aggregating its own features with the averaged features of its
    neighbours:

        h_v^(k) = ReLU( W^(k) · [ h_v^(k-1)  ||  mean_{u in N(v)} h_u^(k-1) ] )

    Because it learns weights over FEATURES rather than a lookup table of
    node IDs, it is inductive: given a new facility's features and its
    neighbours, it can produce an embedding for a node it has never seen.
    That directly addresses the 2.1% of test legs that fell back to a mean
    vector in Step 3.

    Two layers means each facility's embedding incorporates information from
    its neighbours AND its neighbours' neighbours (2 hops).

ARCHITECTURE:
    node features X  ->  SAGE layer 1  ->  SAGE layer 2  ->  h (per facility)
    for each leg: [ h_source || h_destination || leg tabular features ]
                  -> linear head -> predicted log(transit time)

LEAKAGE DISCIPLINE:
    - Graph structure and node features are built from TRAIN-period legs only.
    - The same temporal split as Steps 1-3 (via common.add_temporal_split).
    - Leg features restricted to pre-departure information.

Run:
    python step4_graphsage_numpy.py --input ./output/od_legs.csv --outdir ./output
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import mean_absolute_error, mean_squared_error

from common import add_temporal_split, TARGET

SEED = 42
HIDDEN_DIM = 32
N_EPOCHS = 300
LEARNING_RATE = 0.01
L2_REG = 1e-4


# ----------------------------------------------------------------------
# Graph + feature construction
# ----------------------------------------------------------------------

def build_adjacency(train_df: pd.DataFrame, facilities: list):
    """Row-normalised adjacency (the 'mean aggregator'). Undirected, because
    a facility's operational character is shaped by everything it connects
    to, in either direction."""
    idx = {f: i for i, f in enumerate(facilities)}
    n = len(facilities)

    rows, cols = [], []
    pairs = train_df[["source_center", "destination_center"]].drop_duplicates()
    for s, d in pairs.itertuples(index=False):
        if s in idx and d in idx:
            rows += [idx[s], idx[d]]
            cols += [idx[d], idx[s]]

    A = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(n, n), dtype=np.float64
    )
    A.data[:] = 1.0  # collapse duplicate edges to binary adjacency

    deg = np.asarray(A.sum(axis=1)).flatten()
    deg[deg == 0] = 1.0  # isolated nodes aggregate to zero, avoid div-by-zero
    D_inv = sparse.diags(1.0 / deg)
    return (D_inv @ A).tocsr(), idx


def build_node_features(train_df: pd.DataFrame, facilities: list, node_stats: pd.DataFrame):
    """
    Node features are what makes GraphSAGE inductive -- these are the inputs
    the learned function operates on. All computed from TRAIN period only.
    """
    ns = node_stats.set_index("facility_id")
    feats = []
    for f in facilities:
        if f in ns.index:
            r = ns.loc[f]
            feats.append([
                np.log1p(r["total_legs_observed"]),
                np.log1p(r["hub_dwell_score"]),
                r["betweenness_centrality"],
                r["clustering_coefficient"],
                np.log1p(r["in_degree"]),
                np.log1p(r["out_degree"]),
                np.log1p(r["avg_outbound_dwell"]),
                np.log1p(r["avg_inbound_dwell"]),
            ])
        else:
            feats.append([0.0] * 8)
    X = np.array(feats, dtype=np.float64)

    # standardise
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def build_leg_features(df: pd.DataFrame):
    """Pre-departure tabular features for each leg -- same information the
    Step 1 baseline had, so any gain is attributable to the graph."""
    tab = pd.DataFrame({
        "log_osrm_time": np.log1p(df["leg_osrm_time"].values),
        "log_osrm_distance": np.log1p(df["leg_osrm_distance"].values),
        "hour_sin": np.sin(2 * np.pi * df["od_start_hour"].values / 24),
        "hour_cos": np.cos(2 * np.pi * df["od_start_hour"].values / 24),
        "dow": df["od_start_dow"].values,
        "is_ftl": (df["route_type"].values == "FTL").astype(float),
    })
    T = tab.values.astype(np.float64)
    mu, sd = T.mean(axis=0), T.std(axis=0)
    sd[sd == 0] = 1.0
    return (T - mu) / sd


# ----------------------------------------------------------------------
# Model: 2-layer GraphSAGE + linear regression head, manual forward/backward
# ----------------------------------------------------------------------

class GraphSAGE:
    def __init__(self, in_dim, hidden_dim, tab_dim, rng):
        # He initialisation for ReLU layers
        self.W1 = rng.normal(0, np.sqrt(2.0 / (2 * in_dim)), (2 * in_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0, np.sqrt(2.0 / (2 * hidden_dim)), (2 * hidden_dim, hidden_dim))
        self.b2 = np.zeros(hidden_dim)
        head_dim = 2 * hidden_dim + tab_dim
        self.Wh = rng.normal(0, np.sqrt(2.0 / head_dim), (head_dim, 1))
        self.bh = np.zeros(1)

        self.params = ["W1", "b1", "W2", "b2", "Wh", "bh"]
        self._init_adam()

    def _init_adam(self):
        self.m = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.v = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.t = 0

    def forward_nodes(self, X, A):
        """Two SAGE layers over ALL nodes. Returns embeddings + cache."""
        # layer 1: concat(self, mean of neighbours) -> linear -> ReLU
        AX = A @ X
        C1 = np.hstack([X, AX])
        Z1 = C1 @ self.W1 + self.b1
        H1 = np.maximum(Z1, 0)

        # layer 2
        AH1 = A @ H1
        C2 = np.hstack([H1, AH1])
        Z2 = C2 @ self.W2 + self.b2
        H2 = np.maximum(Z2, 0)

        return H2, {"X": X, "AX": AX, "C1": C1, "Z1": Z1, "H1": H1,
                     "AH1": AH1, "C2": C2, "Z2": Z2, "H2": H2, "A": A}

    def forward_legs(self, H, src_idx, dst_idx, T):
        """Assemble per-leg input from the two endpoint embeddings + tabular."""
        Hs, Hd = H[src_idx], H[dst_idx]
        F = np.hstack([Hs, Hd, T])
        yhat = (F @ self.Wh + self.bh).flatten()
        return yhat, F

    def backward(self, cache, F, src_idx, dst_idx, resid, n_nodes, hidden_dim):
        """
        Manual backprop. resid = dL/dyhat (already averaged over the batch).
        """
        grads = {}

        # head
        grads["Wh"] = F.T @ resid.reshape(-1, 1)
        grads["bh"] = np.array([resid.sum()])

        # dL/dF -> split into source-embedding and dest-embedding parts
        dF = resid.reshape(-1, 1) @ self.Wh.T
        dHs = dF[:, :hidden_dim]
        dHd = dF[:, hidden_dim:2 * hidden_dim]

        # scatter leg-level gradients back onto nodes
        dH2 = np.zeros((n_nodes, hidden_dim))
        np.add.at(dH2, src_idx, dHs)
        np.add.at(dH2, dst_idx, dHd)

        A = cache["A"]

        # layer 2
        dZ2 = dH2 * (cache["Z2"] > 0)
        grads["W2"] = cache["C2"].T @ dZ2
        grads["b2"] = dZ2.sum(axis=0)
        dC2 = dZ2 @ self.W2.T
        dH1_self = dC2[:, :hidden_dim]
        dAH1 = dC2[:, hidden_dim:]
        dH1 = dH1_self + A.T @ dAH1   # mean-agg is linear: backprop via A^T

        # layer 1
        dZ1 = dH1 * (cache["Z1"] > 0)
        grads["W1"] = cache["C1"].T @ dZ1
        grads["b1"] = dZ1.sum(axis=0)
        # no gradient needed w.r.t. X (input features are fixed)

        return grads

    def adam_step(self, grads, lr, l2, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for p in self.params:
            g = grads[p] + l2 * getattr(self, p) if p.startswith("W") else grads[p]
            self.m[p] = b1 * self.m[p] + (1 - b1) * g
            self.v[p] = b2 * self.v[p] + (1 - b2) * (g ** 2)
            mhat = self.m[p] / (1 - b1 ** self.t)
            vhat = self.v[p] / (1 - b2 ** self.t)
            setattr(self, p, getattr(self, p) - lr * mhat / (np.sqrt(vhat) + eps))


# ----------------------------------------------------------------------

def within_pct(y_true, y_pred, pct=0.15):
    return float((np.abs(y_pred - y_true) / np.abs(y_true) <= pct).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="../data/processed/od_legs.csv")
    parser.add_argument("--nodes", default="../outputs/graph_tables/step2_node_features.csv")
    parser.add_argument("--outdir", default="../outputs")
    args = parser.parse_args()
    os.makedirs(f"{args.outdir}/metrics", exist_ok=True)
    os.makedirs(f"{args.outdir}/embeddings", exist_ok=True)

    rng = np.random.default_rng(SEED)

    print("Loading data with the SAME temporal split as Steps 1-3...")
    df = pd.read_csv(args.input, parse_dates=["od_start_time", "od_end_time"])
    df = df[(df[TARGET] > 0) & (df["leg_osrm_time"] > 0)].copy().reset_index(drop=True)
    df, cutoff = add_temporal_split(df, date_col="od_start_date")
    train_mask = ~df["is_test"].values
    test_mask = df["is_test"].values
    print(f"  cutoff: {cutoff.date()} | train legs: {train_mask.sum()} | test legs: {test_mask.sum()}")

    node_stats = pd.read_csv(args.nodes)

    # Facility universe: every node appearing anywhere (train or test).
    # GraphSAGE can embed test-only facilities because it operates on
    # FEATURES -- this is precisely the inductive advantage over node2vec.
    facilities = sorted(set(df["source_center"]) | set(df["destination_center"]))
    print(f"  facilities: {len(facilities)}")

    train_df = df[train_mask]
    A, idx = build_adjacency(train_df, facilities)
    X = build_node_features(train_df, facilities, node_stats)
    T = build_leg_features(df)

    src_idx = df["source_center"].map(idx).values
    dst_idx = df["destination_center"].map(idx).values

    # Train on log target: leg times span 1 to 4,532 minutes, so raw-scale
    # squared error would be dominated by a handful of extreme legs.
    y_raw = df[TARGET].values.astype(np.float64)
    y_log = np.log1p(y_raw)

    model = GraphSAGE(X.shape[1], HIDDEN_DIM, T.shape[1], rng)

    print(f"\nTraining 2-layer GraphSAGE ({N_EPOCHS} epochs, full-batch)...")
    tr_idx = np.where(train_mask)[0]
    n_nodes = len(facilities)

    best_val = np.inf
    best_state = None
    # hold out the last 15% of TRAIN (chronologically) for early stopping,
    # so the test set is never used for model selection
    n_val = int(0.15 * len(tr_idx))
    order = np.argsort(df.loc[train_mask, "od_start_time"].values)
    tr_sub = tr_idx[order[:-n_val]]
    val_sub = tr_idx[order[-n_val:]]

    for epoch in range(N_EPOCHS):
        H, cache = model.forward_nodes(X, A)
        yhat, F = model.forward_legs(H, src_idx[tr_sub], dst_idx[tr_sub], T[tr_sub])

        err = yhat - y_log[tr_sub]
        loss = np.mean(err ** 2)
        resid = (2.0 / len(tr_sub)) * err

        grads = model.backward(cache, F, src_idx[tr_sub], dst_idx[tr_sub],
                                resid, n_nodes, HIDDEN_DIM)
        model.adam_step(grads, LEARNING_RATE, L2_REG)

        if epoch % 20 == 0 or epoch == N_EPOCHS - 1:
            Hv, _ = model.forward_nodes(X, A)
            yv, _ = model.forward_legs(Hv, src_idx[val_sub], dst_idx[val_sub], T[val_sub])
            val_mse = np.mean((yv - y_log[val_sub]) ** 2)
            val_mae = mean_absolute_error(y_raw[val_sub], np.expm1(yv))
            print(f"  epoch {epoch:4d} | train MSE(log) {loss:.4f} | "
                  f"val MSE(log) {val_mse:.4f} | val MAE {val_mae:.2f} min")
            if val_mse < best_val:
                best_val = val_mse
                best_state = {p: getattr(model, p).copy() for p in model.params}

    if best_state is not None:
        for p, v in best_state.items():
            setattr(model, p, v)
        print("  (restored best-validation weights)")

    print("\nEvaluating on held-out test period...")
    H, _ = model.forward_nodes(X, A)
    yhat_log, _ = model.forward_legs(H, src_idx[test_mask], dst_idx[test_mask], T[test_mask])
    preds = np.clip(np.expm1(yhat_log), 0, None)
    y_test = y_raw[test_mask]

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    acc15 = within_pct(y_test, preds, 0.15)

    # compare against earlier steps
    prior = {}
    for name, fn in [("step1", "step1_baseline_metrics.json"),
                      ("step3", "step3_node2vec_metrics.json")]:
        p = f"{args.outdir}/metrics/{fn}"  # prior steps' metrics live in outputs/metrics/
        if os.path.exists(p):
            with open(p) as f:
                prior[name] = json.load(f)

    metrics = {
        "cutoff_date": str(cutoff.date()),
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "architecture": f"2-layer GraphSAGE (mean aggregator), hidden={HIDDEN_DIM}, "
                        f"linear head, trained on log1p target",
        "graphsage_model": {
            "mae_minutes": round(mae, 2),
            "rmse_minutes": round(rmse, 2),
            "pct_within_15pct": round(acc15, 4),
        },
    }
    if "step1" in prior:
        metrics["step1_baseline"] = prior["step1"]["baseline_model"]
    if "step3" in prior:
        metrics["step3_node2vec"] = prior["step3"]["node2vec_gbm_model"]

    print("\n=== RESULTS ===")
    print(json.dumps(metrics, indent=2))

    out = f"{args.outdir}/metrics/step4_graphsage_metrics.json"
    with open(out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved: {out}")

    emb = pd.DataFrame(H, index=facilities,
                        columns=[f"sage_{i}" for i in range(HIDDEN_DIM)])
    emb_path = f"{args.outdir}/embeddings/step4_graphsage_embeddings.csv"
    emb.to_csv(emb_path)
    print(f"Saved: {emb_path}")

    # ------------------------------------------------------------------
    # APPLES-TO-APPLES VARIANT
    # ------------------------------------------------------------------
    # The end-to-end model above uses a LINEAR head on a log target, while
    # Steps 1 and 3 used a gradient-boosted head on the raw target. So the
    # comparison above conflates two changes: the embedding method AND the
    # prediction head.
    #
    # To isolate the embedding quality, feed the learned SAGE embeddings
    # into the EXACT same GBM setup Step 3 used for node2vec. Any difference
    # is then attributable to the embeddings alone -- which is the
    # comparison the brief actually asks for.
    print("\n--- Variant: SAGE embeddings + same GBM as Steps 1/3 ---")
    from sklearn.ensemble import HistGradientBoostingRegressor
    from common import LEAKAGE_SAFE_NUMERIC_FEATURES, LEAKAGE_SAFE_CATEGORICAL_FEATURES

    sage_src = pd.DataFrame(H[src_idx], columns=[f"src_sage_{i}" for i in range(HIDDEN_DIM)],
                             index=df.index)
    sage_dst = pd.DataFrame(H[dst_idx], columns=[f"dst_sage_{i}" for i in range(HIDDEN_DIM)],
                             index=df.index)
    Xg = pd.concat([df[LEAKAGE_SAFE_NUMERIC_FEATURES].reset_index(drop=True),
                    sage_src.reset_index(drop=True),
                    sage_dst.reset_index(drop=True)], axis=1)
    for c in LEAKAGE_SAFE_CATEGORICAL_FEATURES:
        Xg[c] = df[c].fillna("UNKNOWN").astype("category").values

    gbm = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_depth=6,
        early_stopping=True, random_state=42,
    )
    gbm.fit(Xg[train_mask], y_raw[train_mask])
    gpreds = np.clip(gbm.predict(Xg[test_mask]), 0, None)

    g_mae = mean_absolute_error(y_test, gpreds)
    g_rmse = np.sqrt(mean_squared_error(y_test, gpreds))
    g_acc15 = within_pct(y_test, gpreds, 0.15)
    print(f"  MAE {g_mae:.2f} min | RMSE {g_rmse:.2f} | within-15% {g_acc15:.4f}")

    metrics["graphsage_embeddings_plus_gbm"] = {
        "mae_minutes": round(g_mae, 2),
        "rmse_minutes": round(g_rmse, 2),
        "pct_within_15pct": round(g_acc15, 4),
        "note": "SAGE embeddings fed into the same GBM/head used in Steps 1 and 3, "
                "so this isolates embedding quality from head architecture.",
    }
    with open(out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Updated: {out}")


if __name__ == "__main__":
    main()
