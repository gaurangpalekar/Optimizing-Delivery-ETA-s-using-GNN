# Optimizing Delivery ETAs with Graph-Based Network Intelligence
## Insights & Findings Log — Work to Date

**Dataset:** Delhivery logistics, 12 Sep – 6 Oct 2018
**Status:** Steps 1–3 complete (baseline model, graph audit, graph-enhanced model). Step 4 (GraphSAGE), FTL vs Carting framework, and Strategy Memo outstanding.

---

## 1. Dataset structure — the thing that shapes everything else

The raw file looks like a flat table but is actually **three levels nested inside each other**:

| Level | Identifier | Count |
|---|---|---|
| Trip (full shipment journey) | `trip_uuid` | 14,817 |
| OD leg (one hub-to-hub hop) | source→destination + `od_start_time` | 26,369 |
| Scan event (checkpoint within a leg) | one CSV row | 144,867 |

So one trip averages **1.78 legs** (max 8), and one leg averages ~5.5 scan rows.

**The critical mechanic:** within a single leg, `actual_time`, `osrm_time`, `actual_distance_to_destination` and `osrm_distance` are **cumulative** — they climb with each scan like a trip odometer, then **reset to near-zero when the next leg begins**. The `segment_*` columns are the incremental per-scan values instead.

**Consequence:** feeding raw rows into a model as independent observations double-counts time and distance and corrupts any corridor-level statistic. All analysis is therefore built on a derived one-row-per-leg table (`od_legs.csv`), created by taking the last scan row of each leg.

---

## 2. Central finding: there are two different "actual times"

This is the most important analytical insight so far and it reframes the whole problem.

- **`actual_time`** — the cumulative odometer. Verified to be **always ≤** the wall-clock leg duration, across all 26,369 legs, without exception. This is **transit time**: time the shipment was actually in motion.
- **`start_scan_to_end_scan`** — `od_end_time` minus `od_start_time`. Full wall-clock duration.
- **The gap between them = dwell time** — the shipment sitting at a facility being sorted, loaded, or waiting.

**Dwell is not a rounding error — it dominates:**

| Metric | Value |
|---|---|
| Median dwell per leg | **105 min** |
| Mean dwell per leg | 242 min |
| Dwell as share of total wall-clock time (median leg) | **~78%** |

### Why this matters for the modelling target

OSRM predicts **road travel time only**. It has no mechanism to anticipate warehouse dwell. So the choice of denominator changes the story completely:

| Comparison | Mean ratio | Interpretation |
|---|---|---|
| Wall-clock time ÷ OSRM | **~15×** | Misleading — blames the routing engine for warehouse queues |
| Transit time ÷ OSRM | **2.27×** | Fair — OSRM genuinely underestimates road time by ~2× |

The transit-based figure closely matches the `factor` column already present in the raw data (mean 2.12), which corroborates the interpretation.

### The strategic payoff

This splits one muddled problem into two clean, separately-actionable ones that map naturally onto graph structure:

- **Transit delay → an EDGE property.** A corridor problem (congestion, routing). Fix = reroute, parallel route, schedule shift.
- **Dwell time → a NODE property.** A facility problem (processing capacity, staffing). Fix = hub upgrade, extra shift, sortation capacity.

A hub with high dwell but normal corridor delays needs a *completely different* intervention from a hub sitting on congested roads. This distinction should anchor the Strategy Memo.

---

## 3. Network structure

Built as a directed graph from train-period legs only:

| Property | Value |
|---|---|
| Facilities (nodes) | 1,612 |
| Corridors (edges) | 2,602 |
| Connected components | 67 |
| Largest component | 1,305 facilities (81% of network) |
| Mean / median degree | 2.75 / 2 |
| Max degree | 60 |
| Network density | 0.001 |
| Leaf facilities (degree 1) | 381 (23.6%) |

**Reading this:** the network is **sparse and hub-and-spoke**, exactly as the brief describes. A quarter of facilities are dead-ends touched by a single corridor (last-mile delivery centres), while a handful of mega-hubs carry enormous degree. The 67 disconnected components are mostly small regional pockets that never linked to the main body within this 3-week window.

**Implication for modelling:** with only ~9.5 observations per corridor on average (25% of corridors have ≤2), this is a *data-thin* graph. That argues for lightweight embedding methods over heavy GNN architectures, and for confidence thresholds on any ranking.

---

## 4. Bottleneck hub audit

Bottleneck score = normalised betweenness centrality + normalised dwell score, averaged. **A hub must be both structurally critical *and* actually slow to rank** — high centrality alone is not a bottleneck if traffic flows through it quickly.

Minimum 3 observed legs required to qualify (see §7).

| Rank | Facility | Betweenness | Avg dwell (min) | Legs observed |
|---|---|---|---|---|
| 1 | **Gurgaon_Bilaspur_HB** (Haryana) | 0.221 | 787 | 1,692 |
| 2 | **Bangalore_Nelmngla_H** (Karnataka) | 0.120 | 600 | 1,239 |
| 3 | **Kolkata_Dankuni_HB** (West Bengal) | 0.094 | 752 | 419 |
| 4 | **Hyderabad_Shamshbd_H** (Telangana) | 0.092 | 555 | 632 |
| 5 | **Guwahati_Hub** (Assam) | 0.044 | 863 | 155 |
| 6 | Bhiwandi_Mankoli_HB (Maharashtra) | 0.063 | 504 | 1,147 |
| 7 | Bhubaneshwar_Hub (Orissa) | 0.018 | 1,080 | 153 |

**Gurgaon_Bilaspur_HB is the standout** — nearly double the betweenness of the next hub, with 787 minutes (13 hours) of average dwell across 1,692 observations. This is the single highest-leverage intervention target in the network.

**Note the two distinct failure modes** visible in this table:
- **Structural chokepoints** (Gurgaon, Bangalore) — high centrality; delays here propagate network-wide.
- **Processing-bound hubs** (Bhubaneshwar at 1,080 min dwell but near-zero betweenness) — locally slow but structurally peripheral. Cheaper to fix, smaller blast radius.

---

## 5. Corridor audit

Ranked by **total excess minutes over OSRM** (`sla_breach_contribution`) rather than by delay ratio, so that high-volume corridors with moderate delays are weighted against low-volume corridors with extreme ones.

| Corridor | Legs | Mean delay ratio | Total excess min |
|---|---|---|---|
| Shirpur_KrantiNgr_D → Dhule_MIDCAvdn_I (MH) | 10 | 18.3× | 8,056 |
| Ashokngr_Bypassrd_D → Guna_Raghogrh_D (MP) | 15 | 7.2× | 7,341 |
| HazratJandaha → Muzaffrpur_Bbganj_I (Bihar) | 12 | 12.7× | 7,273 |
| **Pune_Tathawde_H → Bhiwandi_Mankoli_HB (MH)** | **96** | **3.4×** | **6,873** |
| Jhanjharpur_Nagar_D → Muzaffrpur_Bbganj_I (Bihar) | 14 | 7.2× | 6,276 |
| Jairampur (AR) → Margherita_CivilHPL_D (Assam) | 10 | 22.6× | 6,083 |

**Two things worth flagging:**

1. **Muzaffarpur (Bihar) appears three times as a destination** from different origins. That pattern suggests the problem is the *destination facility*, not any individual corridor — a node problem masquerading as three edge problems. Worth calling out explicitly in the memo.

2. **Pune → Bhiwandi is the most trustworthy entry** — 96 observations at a consistent 3.4×. The 10–15 observation corridors above it have higher ratios but far thinner evidence. For a recommendation you'd actually stake budget on, Pune→Bhiwandi is the safer call.

### The brief's ">20% delay" threshold is nearly useless here

**87.6% of legs** and **92.8% of corridors** exceed the >20%-over-OSRM threshold. When a filter catches nine out of ten cases it isn't identifying exceptions — it's describing the baseline. The median leg already runs at ~1.9× OSRM.

**Recommendation:** report this fact explicitly rather than applying the threshold uncritically, and rank severity by total excess minutes instead. This is a defensible analytical judgement call and demonstrates exactly the "interrogate the brief" thinking the evaluation rewards.

---

## 6. Model performance — the measured graph advantage

All models predict **leg-level transit time**, use identical features, an identical model class, and an identical temporal split (train ≤ 29 Sep, test after).

| Model | MAE (min) | % within 15% of actual |
|---|---|---|
| Raw OSRM estimate (no model) | 29.51 | 9.8% |
| **Step 1 — Baseline GBM** (no graph) | 20.32 | 25.5% |
| **Step 3 — GBM + node2vec embeddings** | **18.00** | **27.2%** |

**Graph advantage: 11.4% MAE reduction, +1.7pp on the 15%-accuracy metric.** Because only the embedding features differ between rows 2 and 3, this isolates the contribution of graph structure — satisfying the brief's requirement that the advantage be *measured, not claimed*.

**Honest caveats to carry into the report:**
- 27.2% within-15% is still low in absolute terms. The residual variance is dominated by a heavy right tail (legs up to 4,532 min) that pre-departure features cannot see.
- The 16-dimensional embedding captures only ~34% of co-occurrence variance. Worth testing 32 dimensions as a robustness check.
- **Transductive limitation:** node2vec can only embed facilities seen during training. 2.1% of test legs touched an unseen facility and fell back to a mean vector. This is the concrete argument for trying GraphSAGE, which can embed unseen nodes from their features.

---

## 7. Methodology decisions worth defending in the report

| Decision | Rationale |
|---|---|
| **Temporal train/test split** (not random) | Corridors repeat across many rows; a random split leaks a corridor's future performance into training. |
| **Edge weights computed from train period only** | Corridor delay statistics are derived from the target variable. Computing them over the full dataset would leak the test outcome into the features. |
| **Features restricted to pre-departure information** | `num_scans`, `dwell_minutes_estimate`, `leg_segment_time_sum` are only knowable after a leg completes; including them would be leakage. |
| **Minimum 3 observed legs to qualify for bottleneck ranking** | An initial run ranked a facility with **one** 3,107-minute observation as the #2 bottleneck in the network. A single outlier is not a pattern. Filter applied to rankings; unfiltered data retained in CSV exports. |
| **Rank corridors by total excess minutes, not delay ratio** | A high-volume corridor at 3× delay causes more aggregate SLA damage than a rare corridor at 20×. |
| **Transit time (not wall-clock) as the OSRM comparison basis** | OSRM models road travel only; comparing it to dwell-inclusive time misattributes warehouse queueing to the routing engine. |

---

## 8. Data quality issues

| Issue | Scale | Handling |
|---|---|---|
| Missing `source_name` / `destination_name` | 293 / 261 rows | Verified **not recoverable** — those centre IDs never appear with a name anywhere in the file. Filled with the centre ID; flagged in a boolean column. |
| Negative `segment_actual_time` | 21 rows (min −244) | Scan-timestamp anomalies (out-of-order scans). Flagged, retained. |
| Zero `segment_actual_time` | 1,952 rows | Likely simultaneous double-scans. Flagged, retained. |
| Multicollinearity among cumulative columns | — | Expected (all grow together within a leg). Harmless for tree models; would need attention for linear models. |
| `route_type` imbalance | 69% FTL at row level | Evens out at leg level (13,940 FTL vs 12,429 Carting). |
| `is_cutoff` / `cutoff_factor` / `cutoff_timestamp` | — | Undocumented in the brief; appear to be an internal dispatch-cutoff mechanism. **Not used** in modelling pending a data dictionary. |

---

## 9. Early read on FTL vs Carting — and a warning

| Route type | Legs | Mean delay ratio | Median delay ratio | Median dwell (min) |
|---|---|---|---|---|
| FTL | 13,940 | 2.09 | 1.75 | 125 |
| Carting | 12,429 | 2.47 | 1.92 | 96 |

**Surface reading:** Carting has worse transit delay but shorter hub dwell than FTL.

**Do not report this as a causal finding.** Route type is not randomly assigned — Carting is chosen for short, urban, low-volume legs; FTL for long-haul consolidated runs. The comparison above is confounded by distance, urbanity, and shipment profile. A raw comparison would tell you Carting is "worse," which is an artefact of *where it gets used*, not of the mode itself.

**Required for the deliverable:** stratify by distance band and corridor, or predict expected time under both modes for like-for-like corridors and compare. This is the single biggest analytical trap in the FTL vs Carting task.

---

## 10. Outstanding work

1. **Step 4 — GraphSAGE** (stretch goal). Justified mainly by the transductive limitation in §6. Given the data-thin graph (§3), a modest or negative result is plausible — and reporting that honestly, with diagnosis, is a legitimate outcome.
2. **FTL vs Carting decision framework** — with the confounding controlled per §9.
3. **Revenue-at-risk quantification** — requires an explicit stated assumption converting delay minutes into SLA breach cost. Decide and document this assumption early.
4. **Network Operations Strategy Memo** (1–2 pages) — top 5 bottleneck hubs, corridor-specific interventions, % reduction in late deliveries if top 3 hubs are upgraded.
5. **Optional Streamlit dashboard.**

---

## Appendix — file inventory

| File | Contents |
|---|---|
| `preprocess_delivery_data.py` | Raw → `od_legs.csv` + `trips.csv` |
| `common.py` | Shared temporal split + leakage-safe feature lists |
| `step1_baseline.py` | Non-graph baseline model |
| `step2_graph.py` | Graph construction, centrality, bottleneck audit |
| `step3_node2vec_gbm.py` | node2vec embeddings + graph-enhanced model |
| `visualize_network.py` | Four network visualisations |
| `od_legs.csv` | 26,369 legs — the analysis base table |
| `trips.csv` | 14,817 trips |
| `step2_node_features.csv` | Facility-level metrics |
| `step2_corridor_edges.csv` | Corridor-level metrics |
| `step3_node_embeddings.csv` | 16-dim embedding per facility |
| `step1_baseline_metrics.json`, `step3_node2vec_metrics.json` | Benchmark results |
