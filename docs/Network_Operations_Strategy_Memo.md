# Network Operations Strategy Memo
**To:** Head of Network Operations
**From:** Data Science Team
**Re:** Graph-based intelligence for delivery ETA accuracy and network bottlenecks

---

## Summary

Our current OSRM-based ETA system underestimates real transit time by roughly **2.3x** on average. We built a graph-based model of the facility network that cuts prediction error by **~16%** against a strong non-graph baseline, and used the same network to identify exactly where and why delays concentrate. Three findings translate directly into action:

1. A small number of hubs — led by **Gurgaon_Bilaspur_HB** — account for a disproportionate share of network-wide dwell time and sit at structural chokepoints simultaneously.
2. Delay is **not evenly spread** across shipments — the worst 10% of legs account for **51% of all dwell hours**, meaning the fix is exception handling, not blanket capacity expansion.
3. Full Truck Load (FTL) shipments run consistently slower door-to-door than Carting in the distance range where both are viable, but this is largely a designed trade-off (batch consolidation), not a fixable inefficiency — we flag this rather than overstate it.

---

## 1. Model performance: the graph advantage is measured, not claimed

All models predict leg-level transit time, use an identical feature set, and an identical time-based train/test split (train through 29 Sep 2018, test after).

| Model | MAE (min) | % within 15% of actual |
|---|---|---|
| Raw OSRM (no model) | 29.51 | 9.8% |
| Baseline GBM (no graph) | 20.32 | 25.5% |
| + node2vec graph embeddings | 18.00 | 27.2% |
| **+ GraphSAGE embeddings (best)** | **17.13** | **30.5%** |

The GraphSAGE-embedding model reduces error by **15.7%** over the non-graph baseline. We also rolled predictions up to the metric practically matters most — **trip-level accuracy** (summing each trip's legs, plus each hub's historical dwell): **26.1% of trips land within 15% of actual door-to-door time**, evaluated on 2,346 fully-observed test-period trips.

**Honest limitation:** 30.5% (leg-level) and 26.1% (trip-level) within-15% accuracy are real improvements but still leave most predictions outside that band. The residual error is concentrated in a heavy right tail (some legs run into the thousands of minutes) that pre-departure features fundamentally cannot see — this points toward the exception-handling recommendation in Section 3, not further model tuning.

---

## 2. Top 5 bottleneck hubs

Ranked by a combined score of structural centrality (how much traffic must pass through this hub to reach elsewhere) and dwell time, restricted to hubs with ≥3 observed legs so a single outlier shipment can't inflate the ranking.

| Rank | Hub | Betweenness centrality | Avg dwell | Legs observed |
|---|---|---|---|---|
| 1 | **Gurgaon_Bilaspur_HB** (Haryana) | 0.221 (highest in network) | 787 min | 1,692 |
| 2 | **Bangalore_Nelmngla_H** (Karnataka) | 0.120 | 600 min | 1,239 |
| 3 | **Bhiwandi_Mankoli_HB** (Maharashtra) | 0.063 | 504 min | 1,147 |
| 4 | **Hyderabad_Shamshbd_H** (Telangana) | 0.092 | 555 min | 632 |
| 5 | **Kolkata_Dankuni_HB** (West Bengal) | 0.094 | 752 min | 419 |

These five combined account for an estimated **37% of all excess dwell hours network-wide** (relative to what similarly-sized hubs typically achieve).

---

## 3. Recommended interventions

### 3.1 Aging-shipment escalation (immediate, low-cost)

**Finding:** Delay is not a uniformly slow average — it's a fat tail. At Gurgaon_Bilaspur_HB, the middle 50% of shipments clear in under 6 hours (p25: 206 min, median: 367 min), but the worst 10% take up to 43 hours. Network-wide, the slowest 10% of legs hold **51% of all dwell hours**.

**Recommendation:** Flag any shipment exceeding its hub's own 75th-percentile dwell time and force a disposition decision — dispatch on the next available vehicle (even under-loaded) or reroute — rather than letting it wait indefinitely for optimal consolidation.

**Quantified impact:** Capping Gurgaon's tail at its own p75 recovers an estimated **4,073 hours over the ~18-day observation window (25.4% of that hub's total dwell)**. This is arithmetic on observed data (the hub already hits p75 performance 75% of the time), not a modeled projection.

**Trade-off:** Forcing dispatch of partially-loaded trucks trades some transport cost-efficiency for speed. We recommend this only for shipments past the escalation threshold, not as a blanket policy.

### 3.2 Shift rebalancing at top hubs (near-term, low-cost)

**Finding:** Dwell time varies 4.6x by time of day — 57 min at 2am vs. 262 min at noon — with negligible day-of-week variation (99–126 min across all weekdays). The network already proves it can run at 60–90 min dwell during off-peak hours with existing infrastructure.

**Recommendation:** Shift sortation staffing at the top 5 hubs toward the 10:00–19:00 window.

**Quantified impact:** Target midday dwell down to the daily median (~105 min), a conservative goal versus the off-peak best — this is a scheduling change requiring no capital expenditure.

### 3.3 Sortation capacity upgrade — top 3 hubs (medium-term, capex)

**Finding:** Best-in-class hubs at every traffic volume level run at ~118 min average dwell — high volume does not force high dwell. Gurgaon, Bangalore, and Bhiwandi sit far above this peer benchmark.

**Recommendation:** Prioritize capacity/staffing investment at these three hubs specifically.

**Quantified impact:** Theoretical ceiling if these hubs matched peer performance: ~18,868 hours (Gurgaon alone) over the observation window. We recommend budgeting for **50% gap closure** as the realistic target, since peer parity assumes away real structural differences — Gurgaon has the network's highest betweenness centrality and handles genuinely harder consolidation work than a typically-sized hub.

**Trade-off:** This is the only capex recommendation of the three; it should follow, not precede, 3.1 and 3.2, since exception handling and scheduling changes are cheaper and address roughly two-thirds of the identified opportunity.

---

## 4. FTL vs. Carting — a flagged finding, not a firm recommendation

**Finding:** In the 15–150km range where both modes are genuinely used in volume (16,801 legs, 2,390 corridors), Carting is consistently faster door-to-door:

| Distance | FTL median wall-clock | Carting median wall-clock |
|---|---|---|
| 15–30km | 182 min | 147 min |
| 30–60km | 198 min | 114 min |
| 60–150km | 191 min | 174 min |

This holds even on the 16 corridors where both modes have genuinely been tried head-to-head: FTL drives faster (47 vs. 96 min transit) but dwells nearly twice as long (210 vs. 119 min) waiting to fill the truck, so Carting wins end-to-end.

**Why we are not recommending a mode switch:** FTL (Full Truck Load) is designed around waiting to consolidate a full load — that dwell is largely intentional batching for cost efficiency, not a processing failure. This dataset contains no cost data, so a time-only comparison cannot complete the trade-off the brief asks for. Recommending a blanket switch to Carting on time evidence alone, without knowing the cost side, would be exactly the kind of unsubstantiated recommendation this analysis is meant to avoid.

**What we recommend instead:** Tighten FTL's consolidation logic — smaller batch-size thresholds or time-boxed consolidation windows — which targets the dwell inefficiency directly without abandoning the cost rationale for FTL. If cost data becomes available, this comparison is fully built (see `outputs/ftl_vs_carting/`) and can be extended into a complete time-cost framework immediately.

**Scale of the opportunity, stated as time only:** If FTL legs in the overlap zone matched Carting's median wall-clock time, an estimated **63,884 hours** would be recovered across the window — offered as an upper-bound time opportunity, not a validated savings figure.

---

## 5. What this analysis cannot tell you

- **No cost data exists in this dataset.** All recommendations above are time-based; none are validated financially.
- **18-day window (12 Sep – 6 Oct 2018).** No festival-season or annual seasonality is captured.
- **Dwell is attributed to the source hub** for lack of finer scan data distinguishing origin-side loading delay from destination-side queueing.
- **Peer benchmarks describe a gap, not a guaranteed outcome** — they are not a causal estimate of what a specific intervention will achieve.
