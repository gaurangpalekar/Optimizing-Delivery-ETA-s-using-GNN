"""
step4_graphsage_pyg.py

GraphSAGE (Step 4) using PyTorch Geometric -- the reference implementation
for your final submission.

>>> NOT RUN / NOT TESTED in the environment this was written in: torch and
>>> torch_geometric were unavailable and there was no network access to
>>> install them. The logic mirrors step4_graphsage_numpy.py, which WAS run
>>> end-to-end and produced the benchmark numbers in
>>> step4_graphsage_metrics.json. Run this on your own machine and confirm
>>> the numbers land in the same region before quoting them.

Install:
    pip install torch torch_geometric

Run:
    python step4_graphsage_pyg.py --input ./output/od_legs.csv \
        --nodes ./output/step2_node_features.csv --outdir ./output

WHAT THIS MODEL DOES
    node2vec (Step 3) embeds a facility from its POSITION in the graph. It is
    transductive -- a facility unseen in training gets no embedding at all.

    GraphSAGE learns a FUNCTION that builds an embedding by aggregating a
    node's own features with the mean of its neighbours' features:

        h_v^(k) = ReLU( W^(k) · [ h_v^(k-1) || mean_{u in N(v)} h_u^(k-1) ] )

    Because the weights operate on FEATURES rather than node identities, it
    generalises to facilities never seen in training -- addressing the 2.1%
    of test legs that fell back to a mean vector in Step 3.

    Two layers = each facility sees 2 hops out (neighbours, and neighbours
    of neighbours).

ARCHITECTURE
    node features -> SAGEConv -> ReLU -> dropout -> SAGEConv -> h
    per leg: [h_source || h_destination || leg tabular features] -> MLP -> ŷ

LEAKAGE DISCIPLINE (identical to Steps 1-3)
    - graph edges and node features from TRAIN-period legs only
    - same temporal split via common.add_temporal_split
    - leg features limited to pre-departure information
    - early stopping on a chronological slice of TRAIN, never on test
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

from common import add_temporal_split, TARGET

SEED = 42
HIDDEN_DIM = 32
N_EPOCHS = 300
LEARNING_RATE = 0.01
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2
PATIENCE = 40


# ----------------------------------------------------------------------
# Feature construction (mirrors the NumPy version exactly)
# ----------------------------------------------------------------------

def build_node_features(facilities, node_stats):
    ns = node_stats.set_index("facility_id")
    rows = []
    for f in facilities:
        if f in ns.index:
            r = ns.loc[f]
            rows.append([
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
            rows.append([0.0] * 8)
    X = np.array(rows, dtype=np.float32)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def build_edge_index(train_df, idx):
    """Undirected edge_index (both directions), from TRAIN legs only."""
    pairs = train_df[["source_center", "destination_center"]].drop_duplicates()
    src, dst = [], []
    for s, d in pairs.itertuples(index=False):
        if s in idx and d in idx:
            src += [idx[s], idx[d]]
            dst += [idx[d], idx[s]]
    return torch.tensor([src, dst], dtype=torch.long)


def build_leg_features(df):
    tab = pd.DataFrame({
        "log_osrm_time": np.log1p(df["leg_osrm_time"].values),
        "log_osrm_distance": np.log1p(df["leg_osrm_distance"].values),
        "hour_sin": np.sin(2 * np.pi * df["od_start_hour"].values / 24),
        "hour_cos": np.cos(2 * np.pi * df["od_start_hour"].values / 24),
        "dow": df["od_start_dow"].values,
        "is_ftl": (df["route_type"].values == "FTL").astype(float),
    })
    T = tab.values.astype(np.float32)
    mu, sd = T.mean(0), T.std(0)
    sd[sd == 0] = 1.0
    return (T - mu) / sd


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------

class SAGERegressor(nn.Module):
    def __init__(self, in_dim, hidden_dim, tab_dim, dropout=DROPOUT):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim, aggr="mean")
        self.conv2 = SAGEConv(hidden_dim, hidden_dim, aggr="mean")
        self.dropout = dropout
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim + tab_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def embed(self, x, edge_index):
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.conv2(h, edge_index))
        return h

    def forward(self, x, edge_index, src_idx, dst_idx, tab):
        h = self.embed(x, edge_index)
        feat = torch.cat([h[src_idx], h[dst_idx], tab], dim=1)
        return self.head(feat).squeeze(-1)


# ----------------------------------------------------------------------

def within_pct(y_true, y_pred, pct=0.15):
    return float((np.abs(y_pred - y_true) / np.abs(y_true) <= pct).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="../data/processed/od_legs.csv")
    ap.add_argument("--nodes", default="../outputs/graph_tables/step2_node_features.csv")
    ap.add_argument("--outdir", default="../outputs")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.outdir, "metrics"), exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "embeddings"), exist_ok=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading data with the SAME temporal split as Steps 1-3...")
    df = pd.read_csv(args.input, parse_dates=["od_start_time", "od_end_time"])
    df = df[(df[TARGET] > 0) & (df["leg_osrm_time"] > 0)].copy().reset_index(drop=True)
    df, cutoff = add_temporal_split(df, date_col="od_start_date")
    train_mask = ~df["is_test"].values
    test_mask = df["is_test"].values
    print(f"  cutoff: {cutoff.date()} | train: {train_mask.sum()} | test: {test_mask.sum()}")

    node_stats = pd.read_csv(args.nodes)
    facilities = sorted(set(df["source_center"]) | set(df["destination_center"]))
    idx = {f: i for i, f in enumerate(facilities)}
    print(f"  facilities: {len(facilities)}")

    X = torch.tensor(build_node_features(facilities, node_stats), device=device)
    edge_index = build_edge_index(df[train_mask], idx).to(device)
    T = torch.tensor(build_leg_features(df), device=device)

    src_idx = torch.tensor(df["source_center"].map(idx).values, dtype=torch.long, device=device)
    dst_idx = torch.tensor(df["destination_center"].map(idx).values, dtype=torch.long, device=device)

    y_raw = df[TARGET].values.astype(np.float64)
    y_log = torch.tensor(np.log1p(y_raw), dtype=torch.float32, device=device)

    # chronological validation slice carved out of TRAIN for early stopping
    tr_idx = np.where(train_mask)[0]
    order = np.argsort(df.loc[train_mask, "od_start_time"].values)
    n_val = int(0.15 * len(tr_idx))
    tr_sub = torch.tensor(tr_idx[order[:-n_val]], dtype=torch.long, device=device)
    val_sub = torch.tensor(tr_idx[order[-n_val:]], dtype=torch.long, device=device)
    te_sub = torch.tensor(np.where(test_mask)[0], dtype=torch.long, device=device)

    model = SAGERegressor(X.shape[1], HIDDEN_DIM, T.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    print(f"\nTraining GraphSAGE ({N_EPOCHS} epochs max, patience {PATIENCE})...")
    best_val, best_state, bad = np.inf, None, 0

    for epoch in range(N_EPOCHS):
        model.train()
        opt.zero_grad()
        pred = model(X, edge_index, src_idx[tr_sub], dst_idx[tr_sub], T[tr_sub])
        loss = F.mse_loss(pred, y_log[tr_sub])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            vp = model(X, edge_index, src_idx[val_sub], dst_idx[val_sub], T[val_sub])
            val_loss = F.mse_loss(vp, y_log[val_sub]).item()

        if val_loss < best_val - 1e-5:
            best_val, bad = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1

        if epoch % 20 == 0 or epoch == N_EPOCHS - 1:
            val_mae = mean_absolute_error(
                y_raw[val_sub.cpu().numpy()], np.expm1(vp.cpu().numpy())
            )
            print(f"  epoch {epoch:4d} | train MSE(log) {loss.item():.4f} | "
                  f"val MSE(log) {val_loss:.4f} | val MAE {val_mae:.2f} min")

        if bad >= PATIENCE:
            print(f"  early stop at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        print("  (restored best-validation weights)")

    print("\nEvaluating on held-out test period...")
    model.eval()
    with torch.no_grad():
        tp = model(X, edge_index, src_idx[te_sub], dst_idx[te_sub], T[te_sub])
        H = model.embed(X, edge_index).cpu().numpy()

    preds = np.clip(np.expm1(tp.cpu().numpy()), 0, None)
    y_test = y_raw[test_mask]

    mae = mean_absolute_error(y_test, preds)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    acc15 = within_pct(y_test, preds, 0.15)

    metrics = {
        "cutoff_date": str(cutoff.date()),
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "architecture": f"2-layer SAGEConv (mean aggr), hidden={HIDDEN_DIM}, "
                        f"MLP head, log1p target, dropout={DROPOUT}",
        "graphsage_pyg": {
            "mae_minutes": round(mae, 2),
            "rmse_minutes": round(rmse, 2),
            "pct_within_15pct": round(acc15, 4),
        },
    }

    # --- apples-to-apples variant: SAGE embeddings into the Step 1/3 GBM ---
    # The end-to-end model uses an MLP head on a log target; Steps 1 and 3
    # used a GBM on the raw target. Feeding these embeddings into that same
    # GBM isolates embedding quality from head architecture -- this is the
    # comparison the brief is really asking for.
    print("\n--- Variant: SAGE embeddings + same GBM as Steps 1/3 ---")
    from sklearn.ensemble import HistGradientBoostingRegressor
    from common import LEAKAGE_SAFE_NUMERIC_FEATURES, LEAKAGE_SAFE_CATEGORICAL_FEATURES

    si = df["source_center"].map(idx).values
    di = df["destination_center"].map(idx).values
    Xg = pd.concat([
        df[LEAKAGE_SAFE_NUMERIC_FEATURES].reset_index(drop=True),
        pd.DataFrame(H[si], columns=[f"src_sage_{i}" for i in range(HIDDEN_DIM)]),
        pd.DataFrame(H[di], columns=[f"dst_sage_{i}" for i in range(HIDDEN_DIM)]),
    ], axis=1)
    for c in LEAKAGE_SAFE_CATEGORICAL_FEATURES:
        Xg[c] = df[c].fillna("UNKNOWN").astype("category").values

    gbm = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_depth=6,
        early_stopping=True, random_state=42,
    )
    gbm.fit(Xg[train_mask], y_raw[train_mask])
    gp = np.clip(gbm.predict(Xg[test_mask]), 0, None)

    g_mae = mean_absolute_error(y_test, gp)
    g_rmse = float(np.sqrt(mean_squared_error(y_test, gp)))
    g_acc15 = within_pct(y_test, gp, 0.15)
    print(f"  MAE {g_mae:.2f} min | RMSE {g_rmse:.2f} | within-15% {g_acc15:.4f}")

    metrics["graphsage_embeddings_plus_gbm"] = {
        "mae_minutes": round(g_mae, 2),
        "rmse_minutes": round(g_rmse, 2),
        "pct_within_15pct": round(g_acc15, 4),
    }

    for name, fn in [("step1_baseline", "step1_baseline_metrics.json"),
                      ("step3_node2vec", "step3_node2vec_metrics.json")]:
        p = os.path.join(args.outdir, "metrics", fn)  # prior steps' metrics live in outputs/metrics/
        if os.path.exists(p):
            with open(p) as f:
                prior = json.load(f)
            metrics[name] = prior.get("baseline_model") or prior.get("node2vec_gbm_model")

    print("\n=== RESULTS ===")
    print(json.dumps(metrics, indent=2))

    out = os.path.join(args.outdir, "metrics", "step4_graphsage_pyg_metrics.json")
    with open(out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved: {out}")

    pd.DataFrame(H, index=facilities,
                 columns=[f"sage_{i}" for i in range(HIDDEN_DIM)]).to_csv(
        os.path.join(args.outdir, "embeddings", "step4_graphsage_pyg_embeddings.csv"))
    print("Saved embeddings.")


if __name__ == "__main__":
    main()
