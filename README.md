# Optimizing Delivery ETAs with Graph-Based Network Intelligence

A graph-based machine learning system for the Delhivery logistics network: models the facility network as a graph, benchmarks graph-enhanced ETA models against a non-graph baseline, audits the network for structural bottlenecks, and builds a distance-controlled FTL vs. Carting comparison — all evaluated on a leakage-safe temporal split.

**Read this first:** [`docs/Network_Operations_Strategy_Memo.md`](docs/Network_Operations_Strategy_Memo.md) — the business-facing deliverable. Everything else in this repo is the analysis and code behind it.

For the full technical narrative (why each decision was made, what the data quality issues were, what the "two definitions of actual time" finding is), read [`docs/INSIGHTS_AND_FINDINGS.md`](docs/INSIGHTS_AND_FINDINGS.md).

---

## Contribution

Analysis and documentation support for the delivery ETA optimization study.

## Results

All models predict leg-level transit time, using an identical feature set and an identical temporal train/test split (train through 29 Sep 2018, test after), so the comparison isolates the effect of adding graph structure.

| Model | MAE (min) | % within 15% of actual |
|---|---|---|
| Raw OSRM (no model) | 29.51 | 9.8% |
| Baseline GBM (no graph) | 20.32 | 25.5% |
| Baseline + node2vec graph embeddings | 18.00 | 27.2% |
| **Baseline + GraphSAGE embeddings (best)** | **17.13** | **30.5%** |

Rolled up to **trip level** (the metric the brief actually specifies), evaluated on 2,346 fully-observed test-period trips: **MAE 269.75 min, 26.1% within 15% of actual door-to-door time.**

Full bottleneck audit, FTL vs. Carting analysis, and dwell-reduction recommendations with quantified impact are in the Strategy Memo.

---

## Repository structure

```
├── data/
│   ├── raw/delivery_data.csv          # original scan-level dataset (144,867 rows)
│   └── processed/
│       ├── od_legs.csv                # one row per hub-to-hub leg (26,369 rows) — the analysis base table
│       └── trips.csv                  # one row per end-to-end trip (14,817 rows)
│
├── docs/
│   ├── Problem_Statement.pdf          # original brief
│   ├── Network_Operations_Strategy_Memo.md   # the business deliverable
│   ├── INSIGHTS_AND_FINDINGS.md       # full technical write-up and methodology log
│   └── data_profile_report.html       # auto-generated data profiling report
│
├── src/                               # run in this order
│   ├── common.py                      # shared temporal split + leakage-safe feature lists (imported by every step)
│   ├── step0_preprocess.py            # raw scans -> od_legs.csv / trips.csv
│   ├── step1_baseline.py              # non-graph baseline model (the yardstick)
│   ├── step2_graph_audit.py           # graph construction, centrality, bottleneck audit
│   ├── step3_node2vec_gbm.py          # node2vec embeddings + baseline model
│   ├── step4_graphsage_numpy.py       # GraphSAGE from scratch in NumPy (no torch required)
│   ├── step4_graphsage_pyg.py         # GraphSAGE via PyTorch Geometric (reference implementation)
│   ├── step5_ftl_vs_carting.py        # FTL vs Carting decision framework
│   ├── step6_trip_level_evaluation.py # rolls leg predictions up to the brief's stated trip-level metric
│   ├── visualize_network.py           # 4 network visualizations
│   └── plot_graphsage_network.py      # GraphSAGE-specific network plot
│
└── outputs/                           # everything the scripts above produce
    ├── metrics/                       # benchmark JSONs for every model
    ├── predictions/                   # per-leg and per-trip test-set predictions
    ├── embeddings/                    # node2vec and GraphSAGE embedding vectors (CSV)
    ├── graph_tables/                  # facility-level and corridor-level graph metrics
    ├── ftl_vs_carting/                # overlap-zone comparisons and time-opportunity analysis
    ├── trip_level_evaluation/         # trip-level rollup predictions
    └── figures/                       # all charts and network visualizations
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`torch` / `torch_geometric` are only needed for `step4_graphsage_pyg.py`. Everything else — including a full NumPy implementation of GraphSAGE — runs on the base dependencies alone.

## Running the pipeline

Run from inside `src/`; each script's defaults already point at the right relative paths.

```bash
cd src
python step0_preprocess.py                # data/raw -> data/processed
python step1_baseline.py                  # -> outputs/metrics, outputs/predictions
python step2_graph_audit.py                # -> outputs/graph_tables, outputs/figures
python step3_node2vec_gbm.py               # -> outputs/metrics, outputs/embeddings
python step4_graphsage_numpy.py            # -> outputs/metrics, outputs/embeddings
python step4_graphsage_pyg.py              # requires torch + torch_geometric
python step5_ftl_vs_carting.py             # -> outputs/ftl_vs_carting
python step6_trip_level_evaluation.py      # -> outputs/trip_level_evaluation
python visualize_network.py                # -> outputs/figures
python plot_graphsage_network.py           # -> outputs/figures
```

Every script accepts `--input` / `--outdir` (or step-specific equivalents) if you want to point at different paths — run with `--help` to see them.

---

## Methodology, in brief

- **Temporal train/test split**, not random — corridors repeat across many rows, so a random split would leak a corridor's future performance into training. Every model in this repo uses the identical split, defined once in `common.py`.
- **Two definitions of "actual time"** exist in the raw data: transit time (motion only) and wall-clock time (transit + hub dwell). OSRM only models road transit, so comparing it to wall-clock time inflates the apparent error 7x. Models predict transit time; dwell is handled separately as a hub-level historical average. Full derivation in `INSIGHTS_AND_FINDINGS.md` §2.
- **Graph advantage is measured, not claimed**: every graph-enhanced model uses the exact feature set, model class, and split as the Step 1 baseline, changing only the embedding — so the MAE/accuracy delta is directly attributable to graph structure.
- **GraphSAGE without `node2vec`/`gensim`/`torch` (Step 3–4)**: these packages were unavailable in the primary development environment (no network access to install them). `step3_node2vec_gbm.py` implements real node2vec random walks and factorizes the resulting co-occurrence matrix via SVD instead of gensim's skip-gram training — a mathematically equivalent substitution (Qiu et al., WSDM 2018), not an approximation of convenience. `step4_graphsage_numpy.py` implements GraphSAGE with manual backpropagation and was verified end-to-end; `step4_graphsage_pyg.py` is the standard PyTorch Geometric version, run and confirmed separately (MAE 17.65 vs. the NumPy version's 17.13 — consistent).
- **Minimum observation thresholds** on bottleneck/corridor rankings — an early pass ranked a facility with a single 3,107-minute dwell observation as the #2 bottleneck in the network. Rankings now require ≥3 observed legs; full unfiltered data is retained in the CSV exports.
- **FTL vs. Carting** is deliberately *not* a naive average comparison — route type is confounded with distance/urbanity (Carting: median 12.6km, 90% same-state; FTL: median 27.3km, 77% same-state). The framework restricts comparison to the 15–150km "overlap zone" where both modes are genuinely used, and explicitly declines to recommend a mode switch without cost data. Full reasoning in `INSIGHTS_AND_FINDINGS.md` §9 and the Strategy Memo §4.

## Known limitations

- No cost data exists anywhere in the source dataset — all financial framing in the memo is explicitly marked as a time-based proxy, never a validated savings figure.
- 18-day window (12 Sep – 6 Oct 2018) — no seasonality captured.
- `is_cutoff` / `cutoff_factor` / `cutoff_timestamp` columns are undocumented in the brief and unused in modeling pending a data dictionary.
- Dwell time is attributed to the source facility of each leg; the scan data doesn't distinguish origin-side loading delay from destination-side queueing.
- The graph is data-thin: a quarter of corridors have ≤2 observed legs. All rankings apply a minimum-support filter for this reason (see Methodology above).

## Data source

`data/raw/delivery_data.csv` is the Delhivery logistics dataset provided with the problem statement (see `docs/Problem_Statement.pdf`). If this file exceeds your Git hosting's size comfort, consider [Git LFS](https://git-lfs.com/) or excluding it via `.gitignore` and documenting a download link instead — see the note in `.gitignore`.
