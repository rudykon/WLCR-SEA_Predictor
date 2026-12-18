# Results

WLCR-SEA is not uniformly the most accurate model. DLinear leads when history
is complete, and moderate-loss rankings against aligned neural controls remain
unresolved. Under **50% telemetry loss** across all four outage patterns,
however, WLCR-SEA decisively beats all three augmentation-matched neural
controls in both forecast error and downstream PRB planning cost under both
original and aligned WAPE model selection, transfers directly to 12:00 and
18:00 start times where frozen neural baselines collapse, and serves scoring
plus full JSON auditing faster on five commodity CPU cores than on four GPUs.

!!! info "Metric labels & exploratory scope"
    Lower WAPE and lower planning cost $C_\gamma$ are better. Every WAPE below
    is explicitly labeled by aggregation (**macro-indicator WAPE** unless
    stated otherwise). All accuracy comparisons are **exploratory**, because
    the August 12–18 evaluation week informed earlier design iterations.
    Unadjusted 95% cell-cluster bootstrap intervals (727 cells, 5,000 draws)
    reflect cross-cell spread conditional on fitted models, fixed masks, and
    evaluation week—not refitting, design-selection, or cross-region spread.

## Evaluation setting

| Item | Evaluation setting |
| --- | --- |
| Trace | 527,760 cell-hours from 736 cells in one anonymous region (July 20–August 18, 2024; 13.08% natural missingness) |
| Split | Fit Aug. 3–9 (5,115 windows), validate Aug. 10–11 (1,460), refit Aug. 3–11, evaluate Aug. 12–18 (5,110 windows, 727 evaluable cells, 106,248 observed targets/metric) |
| Request / Target | One cell: 336-hour history + binary mask → next 24 hours × 4 indicators |
| Primary model | WLCR-SEA five-model ensemble (seeds 42–46, raw-scale mean, `148.8 KiB` total) |
| Matched controls | DLinear-Aug, PatchTST-Aug, GRU-D-Direct-Aug, and Static-Aug share dates, seeds 42–46, and identical 15% mixed outage masks |
| Outage injection | Timelines masked before windowing across MCAR, contiguous block, deterministic timeline-tail, and asynchronous patterns (seeds 142–146). Because middle hours repeat across overlapping 336 h windows, 50% block loss removes 53.73% of window entries on top of 13.55% natural gaps (67.28% total window exposure). |

The [pinned public model release](../assets/local-demo/model.json)
reports the ensemble's complete-history **macro-cell WAPE 0.177612**, **pooled
WAPE 0.184915**, and **macro-indicator WAPE 0.195511**. These describe
different aggregations of the same evaluation workflow and are not
interchangeable.

## Complete history (clean regime)

$^\dagger$ marks single predictors; all other rows average five seeds (42–46).
Aug denotes 15% mixed history-loss training.

| Method | Macro-indicator WAPE ↓ | 95% CI | MASE ↓ | sMAPE ↓ | THS ↑ |
| --- | ---: | --- | ---: | ---: | ---: |
| Fixed seasonal mixture$^\dagger$ | 0.2368 | [0.2255, 0.2490] | 0.9408 | 0.2791 | 0.7095 |
| Learned indicator weights | 0.2048 | [0.1974, 0.2130] | 0.8473 | 0.2518 | 0.7627 |
| Learned step–indicator weights | 0.2020 | [0.1947, 0.2100] | 0.8255 | 0.2469 | 0.7688 |
| Standard-stat LightGBM (165D)$^\dagger$ | 0.2172 | [0.2115, 0.2232] | 0.8802 | 0.2605 | 0.7438 |
| Traffic-only LightGBM (73D)$^\dagger$ | 0.1951 | [0.1892, 0.2016] | 0.7848 | 0.2382 | 0.7822 |
| DLinear | **0.1854** | [0.1807, 0.1904] | **0.7719** | **0.2343** | 0.7884 |
| DLinear-Aug | 0.1907 | [0.1856, 0.1958] | 0.7877 | 0.2454 | 0.7789 |
| PatchTST | 0.1915 | [0.1856, 0.1978] | 0.7826 | 0.2369 | **0.7909** |
| PatchTST-Aug | 0.1960 | [0.1897, 0.2028] | 0.7999 | 0.2434 | 0.7855 |
| GRU-D-Direct-Aug | 0.2235 | [0.2176, 0.2299] | 0.9076 | 0.2675 | 0.7337 |
| **WLCR-SEA** | **0.1955** | [0.1891, 0.2021] | 0.7907 | 0.2401 | 0.7816 |

**Finding:** DLinear achieves the lowest clean macro-indicator WAPE (**0.1854** vs. **0.1955** for WLCR-SEA; $\Delta = +0.0101$ `[0.0070, 0.0140]`), while
WLCR-SEA ties 73D LightGBM ($\Delta = +0.00045$ `[-0.00312, 0.00366]`).

## Severe missingness and aligned WAPE selection

<figure class="paper-figure">
  <a href="../../images/paper_figure_comparison.png" target="_blank" rel="noopener">
    <img src="../../images/paper_figure_comparison.png" alt="Models under 50% evidence loss: macro-indicator WAPE, planning cost, and the clean versus severe-loss error trade-off">
  </a>
  <figcaption>Original models at 50% loss: (a) macro-indicator WAPE, (b) planning cost $C_3$, and (c) clean versus mean severe-loss macro-indicator WAPE. Hatched/hollow markers denote 73D LightGBM (no matched augmentation).</figcaption>
</figure>

<figure class="paper-figure">
  <a href="../../images/paper_figure_robustness.png" target="_blank" rel="noopener">
    <img src="../../images/paper_figure_robustness.png" alt="Matched missing-telemetry comparison under MCAR, block, timeline-tail, and asynchronous patterns">
  </a>
  <figcaption>Macro-indicator WAPE by requested loss rate across MCAR, contiguous block, timeline-tail, and asynchronous outage patterns.</figcaption>
</figure>

To rule out selection-metric mismatch, all three augmented neural controls and
a matched five-seed **Static-Aug** mixture (same 8 experts, hard masks, 15%
outage augmentation, and WAPE selection, but static weights per step and
metric) were reselected and refitted using WLCR-SEA's exact inner
macro-indicator WAPE criterion. Each $\Delta$ below is WLCR-SEA minus the
control (negative favors WLCR-SEA; **bold** marks paired 95% CIs strictly
below zero; *italic* marks CIs strictly above zero; unshaded spans zero):

| Condition | WLCR-SEA (macro-indicator WAPE) | $\Delta$ vs. DLinear-Aug (orig. / WAPE) | $\Delta$ vs. PatchTST-Aug (orig. / WAPE) | $\Delta$ vs. GRU-D-Aug (orig. / WAPE) | $\Delta$ vs. Static-Aug (WAPE) |
| --- | ---: | --- | --- | --- | --- |
| *Clean* | 0.1955 | *+0.00481* / *+0.00345* | -0.00054 / +0.00097 | **-0.02795** / **-0.01865** | **-0.00710** |
| 20% block | 0.2017 | -0.00030 / +0.00012 | -0.00030 / +0.00115 | **-0.03339** / **-0.02364** | **-0.00583** |
| 20% tail | 0.2048 | -0.00150 / -0.00196 | -0.00168 / -0.00049 | **-0.05270** / **-0.03798** | **-0.00663** |
| 30% async. | 0.2045 | -0.00175 / -0.00088 | -0.00162 / -0.00039 | **-0.02597** / **-0.01669** | **-0.00505** |
| **50% block** | **0.2196** | **-0.04022** / **-0.03859** | **-0.02050** / **-0.01932** | **-0.04953** / **-0.03616** | **-0.00242** |
| **50% tail** | **0.2460** | **-0.03451** / **-0.03398** | **-0.01569** / **-0.01353** | **-0.06970** / **-0.05086** | -0.00060 |
| **50% async.** | **0.2172** | **-0.02044** / **-0.01890** | **-0.01303** / **-0.01281** | **-0.03504** / **-0.02527** | -0.00013 |
| **50% MCAR** | **0.2169** | **-0.02077** / **-0.01925** | **-0.01457** / **-0.01458** | **-0.02242** / **-0.01599** | -0.00004 |

- **Moderate ties, decisive severe wins:** At 20–30% loss, all 6/6 intervals
  against DLinear-Aug and PatchTST-Aug span zero under both selection rules
  (20% block point estimates flip from `-0.0003` to `+0.0001` / `+0.0012` under
  WAPE selection). WAPE reselection improves GRU-D-Direct-Aug noticeably
  (clean `0.2235 → 0.2142`; 50% block `0.2691 → 0.2558`), yet WLCR-SEA still
  beats it across all 8/8 conditions. At **50% loss**, WLCR-SEA wins **12/12**
  macro-indicator WAPE intervals under original selection and **12/12** under
  aligned WAPE selection.
- **Why it works — static floor vs. dynamic routing:** Static-Aug supplies
  **87.5–99.8%** of the 50%-loss macro-indicator WAPE gain over WAPE-selected
  neural controls (WLCR-SEA wins 50% block at `-0.00242` and ties tail,
  asynchronous, and MCAR). On clean and moderate days, however, recent window
  trends remain intact and dynamic routing recovers **0.0051–0.0071**
  macro-indicator WAPE (all 4/4 CIs < 0; corroborated by zero-residual dynamic
  routing achieving 0.1967 macro-indicator WAPE vs. static 0.2020 on clean data). One deployed model
  thus avoids both Static-Aug's daily penalty and neural outage collapse.

### Observation age under 50% timeline-tail loss

Removing the final 240 of 480 distinct input hours causes observation age at
the first target hour to grow from 97–102 h (Aug. 12) to 241–246 h (Aug. 18).
WLCR-SEA degrades smoothly while beating all three original neural controls on
every day (note that observation age is confounded 1:1 with calendar date):

| Aug. date | Observation age (h) | WLCR-SEA (macro-indicator WAPE) | $\Delta$ vs. DLinear-Aug | $\Delta$ vs. PatchTST-Aug | $\Delta$ vs. GRU-D-Aug |
| :---: | :---: | ---: | ---: | ---: | ---: |
| 12 | 97–102 | **0.21338** | -0.01739 | -0.00714 | -0.07342 |
| 13 | 121–126 | 0.23127 | -0.01903 | -0.00441 | -0.06513 |
| 14 | 145–150 | 0.23600 | -0.02565 | -0.00803 | -0.07156 |
| 15 | 169–174 | 0.24788 | -0.04148 | -0.01588 | -0.06965 |
| 16 | 193–198 | 0.25156 | -0.04917 | -0.02770 | -0.07910 |
| 17 | 217–222 | 0.27135 | -0.03700 | -0.01799 | -0.05961 |
| 18 | 241–246 | 0.27357 | -0.05306 | -0.02992 | -0.06876 |

## Offline PRB planning-cost proxy

<figure class="paper-figure">
  <a href="../../images/paper_figure_planning.png" target="_blank" rel="noopener">
    <img src="../../images/paper_figure_planning.png" alt="Offline planning cost at a shortfall-to-surplus cost ratio of 3 and across assumed cost ratios under 50% missing inputs">
  </a>
  <figcaption>Offline constant-day PRB planning cost $C_\gamma$ under a shared quantile budget rule; lower is better.</figcaption>
</figure>

Choosing one constant 24-hour PRB budget per cell and direction from each
model's forecasts under shortfall-to-surplus ratio $\gamma \in \{1, 3, 9\}$,
WLCR-SEA beats all three neural controls across all **18/18** severe-loss
comparisons at $\gamma \in \{3, 9\}$ under both original and aligned WAPE
selection (below: WAPE-selected controls, 727 cells; **bold** = CI < 0,
*italic* = CI > 0):

| Condition ($\gamma$) | WLCR-SEA $C_\gamma$ ↓ | $\Delta$ vs. DLinear-Aug | $\Delta$ vs. PatchTST-Aug | $\Delta$ vs. GRU-D-Aug | $\Delta$ vs. Static-Aug |
| --- | ---: | ---: | ---: | ---: | ---: |
| *Clean* ($\gamma=3$) | 0.5087 | *+0.01965* | *+0.01160* | -0.00221 | **-0.00499** |
| **50% block** ($\gamma=3$) | 0.5215 | **-0.03609** | **-0.01842** | **-0.05300** | **-0.00715** |
| **50% tail** ($\gamma=3$) | 0.5615 | **-0.03181** | **-0.01240** | **-0.04846** | +0.00074 |
| **50% async.** ($\gamma=3$) | 0.5180 | **-0.02178** | **-0.01570** | **-0.04445** | **-0.00567** |
| *Clean* ($\gamma=9$) | 0.8475 | *+0.07299* | *+0.04247* | **-0.05721** | -0.00954 |
| **50% block** ($\gamma=9$) | 0.8699 | **-0.26743** | **-0.16525** | **-0.28711** | **-0.02149** |
| **50% tail** ($\gamma=9$) | 0.9961 | **-0.18852** | **-0.07958** | **-0.30321** | *+0.02347* |
| **50% async.** ($\gamma=9$) | 0.8493 | **-0.20019** | **-0.18113** | **-0.27866** | **-0.02698** |

Under aligned WAPE selection, WLCR-SEA cuts severe-loss $C_3$ by **4.0–6.5%**
vs. DLinear-Aug, **2.2–3.4%** vs. PatchTST-Aug, and **7.9–9.2%** vs.
GRU-D-Direct-Aug (and cuts $C_9$ by **15.9–23.5%**, **7.4–17.6%**, and
**23.3–24.8%**). Against Static-Aug, WLCR-SEA lowers $C_3$ on clean, 50% block,
and 50% async. inputs and $C_9$ on 50% block and 50% async., paying more only
on 50% tail at $\gamma=9$. This offline proxy uses mean used PRBs with no cell
capacity cap and does not prove live scheduler savings.

## Unseen cells and non-midnight start times

### Five-fold cell-disjoint generalization (seed 42)

Excluding every evaluation cell from training, priors, scalers, and weights
(5,110 Aug. 12–18 windows, 727 cells), WLCR-SEA reaches **0.1967** clean macro-indicator WAPE
and wins **16/16** severe neural intervals across both
temporal and WAPE configs, with modest prior reliance (1.83% clean; 5.20–6.74%
severe)—ruling out cell memorization while sharing the same August week:

| Condition | WLCR-SEA (macro-indicator WAPE) | Prior mass | $\Delta$ vs. DLinear-Aug (WAPE) | $\Delta$ vs. PatchTST-Aug (WAPE) | $\Delta$ vs. Static-Aug (1-seed) |
| --- | ---: | ---: | ---: | ---: | ---: |
| *Clean* | 0.1967 | 1.83% | -0.00065 | **-0.01279** | **-0.00698** |
| **50% block** | 0.2237 | 6.74% | **-0.03885** | **-0.03590** | +0.00041 |
| **50% tail** | 0.2509 | 6.43% | **-0.03369** | **-0.02258** | +0.00318 |
| **50% async.** | 0.2220 | 5.20% | **-0.02119** | **-0.02464** | *+0.00346* |
| **50% MCAR** | 0.2218 | 5.20% | **-0.01887** | **-0.02618** | *+0.00362* |

### Shifted forecast start times: 12:00 and 18:00

On 730 full-trace cells with leak-free splits (6,570 Aug. 3–11 refit / 4,380
Aug. 12–17 holdout windows, 727 cells), frozen midnight neural baselines
collapse from diurnal phase shift (DLinear-Aug `0.209–0.327`, PatchTST-Aug
`0.297–0.481`, GRU-D `0.385–0.547`). Because WLCR-SEA's relative lag indexing
stays aligned at any start time, frozen midnight WLCR-SEA tracks origin-specific
refits within `0.001–0.011` macro-indicator WAPE (**30/30** primary frozen
neural CIs < 0; rolling only the 24-row prior trims another `0.0001–0.0044`).
Origin-specific 5-seed refits mirror midnight (**15/16** severe neural CIs < 0;
win/tie Static-Aug 10/10):

| Origin & condition | Frozen midnight (macro-indicator WAPE) | 5-seed refit (macro-indicator WAPE) | Refit $\Delta$ vs. DLinear-Aug | Refit $\Delta$ vs. PatchTST-Aug | Refit $\Delta$ vs. Static-Aug |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12:00 *Clean* | 0.1997 | 0.1935 | *+0.00786* | +0.00168 | **-0.00767** |
| 12:00 **50% block** | 0.2248 | 0.2152 | **-0.03823** | **-0.00970** | **-0.00442** |
| 12:00 **50% tail** | 0.2535 | 0.2425 | **-0.03808** | **-0.01279** | **-0.00227** |
| 12:00 **50% async.** | 0.2224 | 0.2148 | **-0.02071** | **-0.01104** | -0.00088 |
| 12:00 **50% MCAR** | 0.2222 | 0.2147 | **-0.02066** | **-0.01284** | -0.00057 |
| 18:00 *Clean* | 0.1966 | 0.1939 | *+0.00454* | -0.00012 | **-0.00747** |
| 18:00 **50% block** | 0.2194 | 0.2171 | **-0.04058** | **-0.00856** | **-0.00286** |
| 18:00 **50% tail** | 0.2513 | 0.2476 | **-0.03373** | -0.00246 | -0.00010 |
| 18:00 **50% async.** | 0.2171 | 0.2160 | **-0.02181** | **-0.01135** | -0.00024 |
| 18:00 **50% MCAR** | 0.2167 | 0.2156 | **-0.02203** | **-0.01353** | -0.00020 |

## Auditability and single-reading replay

<figure class="paper-figure">
  <a href="../../images/paper_figure_audit.png" target="_blank" rel="noopener">
    <img src="../../images/paper_figure_audit.png" alt="Expert deletion audit: macro-indicator WAPE increases after deletion and mean expert weight versus deletion effect">
  </a>
  <figcaption>Deleting the highest-weight non-prior expert raises macro-indicator WAPE nearly 6× more than matched-random deletion, and weights track deletion impact (Spearman 0.693).</figcaption>
</figure>

| Audit check | Reported result |
| --- | ---: |
| Weight assigned to unavailable experts | 0 |
| Predictions outside the configured bounded envelope | 0 |
| Output changes when perturbing every other request (256 tests) | 0 (bitwise identical) |
| Mean active experts with positive weight (5-seed $t$-interval) | 5.223 [5.101, 5.345] |
| Residual share $\lvert\delta / b\rvert$ (median / 90th percentile) | 0.62% / 3.07% |
| Macro-indicator WAPE increase after top-weight expert deletion | +0.00595 [0.00441, 0.00757] |
| Macro-indicator WAPE increase after matched-random deletion | +0.00104 [0.00079, 0.00131] |
| Routing weight vs. measured deletion shift (Spearman) | 0.693 [0.678, 0.708] |
| Routing entropy vs. forecast error (Spearman; **not** uncertainty) | -0.0196 [-0.0407, +0.0016] |

### Single-reading deletion replay (window 94, lead 1 downlink PRBs)

Without inspecting targets, masking one unusually high last-week reading
($>1.5\times$ the 14-day same-hour median) immediately turns experts 2 and 6
off, shifts three medians, raises member-42 weight on yesterday's unchanged
reading (`0.2813 → 0.3176`), shifts member-42 correction (`0.01093 → 0.01174`),
and lowers the five-member forecast from **9.738 to 9.185 PRBs**—showing exact
sensitivity without claiming ground-truth anomaly labels:

| Expert | $v$ Before ($\log(1+x)$) | $v$ After ($\log(1+x)$) | $\alpha$ Before (seed 42) | $\alpha$ After (seed 42) |
| --- | ---: | ---: | ---: | ---: |
| **1. Last day** | 1.9726 | 1.9726 | 0.2813 | **0.3176** ↑ |
| *2. Last week* | 3.8627 | *disabled* | 0.0635 | *0.0000* |
| 3. Two weeks | 2.7185 | 2.7185 | 0.0112 | 0.0203 |
| 4. 7-day median | 2.3343 | 2.3269 ↓ | 0.3150 | 0.3151 |
| 5. 14-day median | 2.5785 | 2.5748 ↓ | 0.3291 | 0.3464 |
| *6. Weekly trend* | 4.3627 | *disabled* | 0.0000 | *0.0000* |
| 7. Window median | 3.2366 | 3.2287 ↓ | 0.0000 | 0.0006 |
| 8. Frozen prior | 2.6997 | 2.6997 | 0.0000 | 0.0000 |

## Low-compute CPU and GPU serving latency

All five WLCR-SEA checkpoints total **148.8 KiB** (`16.2 KiB` per single model)
versus `335.4 KiB` for DLinear-Aug (2.3×), `1,057.1 KiB` for PatchTST-Aug
(7.1×), and `9,316.8 KiB` for one 73D LightGBM (62.6×). Across 6,144 warm
batch-1 calls on an Intel Xeon E5-2686 v4 host and Tesla P40 GPUs, **five CPU
cores beat four GPUs** because GPU launch overhead outweighs tiny CPU math:

| Model (5 members) | Execution | Cores / GPUs | Pred-only P50 / P95 / P99 (ms) ↓ | Pred + JSON audit P50 / P95 / P99 (ms) ↓ |
| --- | --- | :---: | ---: | ---: |
| **WLCR-SEA** | CPU serial | 1 / 0 | 34.644 / 37.207 / 38.500 | 44.138 / 47.210 / 71.280 |
| **WLCR-SEA** | **CPU parallel** | **5 / 0** | **8.827 / 11.725 / 12.098** | **26.089 / 29.088 / 55.380** |
| **WLCR-SEA** | GPU serial | 1 / 1 | 51.814 / 59.291 / 61.692 | 62.033 / 70.684 / 87.401 |
| **WLCR-SEA** | GPU parallel | 4 / 4 | 22.406 / 25.539 / 26.137 | 32.505 / 35.924 / 59.305 |
| DLinear-Aug | CPU serial / parallel | 1/0; 5/0 | 2.396 / 2.477 / 2.538 (1c) | — |
| PatchTST-Aug | CPU serial / parallel | 1/0; 5/0 | 3.950 / 4.578 / 4.686 (5c) | — |

Audit timing covers capture, assembly, and JSON/UTF-8 encoding (assembly +
encoding alone: `9.028 / 9.810 / 34.514 ms` P50/P95/P99; avg. payload **210.7
KiB** `[162.6–231.9 KiB]`), excluding network transport, disk writes, and input
storage. Scoring all 736 cells daily takes **19.2 s/day** on five CPU cores
(`6.5 s` without audit; `32.5 s` on one core) and emits **151.4 MiB/day** of
audit JSON.

## Limitations

- **Exploratory evaluation & confirmation protocol:** the trace covers one
  anonymous region (July 20–August 18, 2024) and the August 12–18 evaluation
  week informed design iterations without a step-by-step causal edit log.
  Confirming accuracy claims requires freezing checkpoints, prior, schedule,
  masks, and analysis before testing a later unseen week and a new region.
- **Accuracy & component isolation:** DLinear leads on clean data, moderate
  missingness rankings against aligned DLinear-Aug and PatchTST-Aug stay
  unresolved, and isolating 50%-loss scoring functions separately from
  normalization, reliability, and bounded correction remains open.
- **Start times & sudden surges:** relative indexing supports direct transfer
  and refits at 12:00 and 18:00, yet midnight priors and step embeddings still
  bind step $h$ to clock hour $h-1$, leaving arbitrary start times open. Without
  external event feeds and with capped residuals, sudden unannounced demand
  surges (e.g., concerts or major outages) remain untested.
- **Auditability & uncertainty:** audit records prove downstream arithmetic
  consistency, not raw-input accuracy; routing entropy (-0.0196 correlation with
  error) and routing weights are not calibrated uncertainty estimates.
- **Privacy & operational scope:** shared weights can retain traces of training
  cells, so audit records and saved snapshots require traffic-grade access
  controls. Mean used PRBs hide unconstrained demand and capacity limits, so
  offline proxy costs and timings do not prove live savings or SLA guarantees.

Use this project for research and controlled evaluation. Revalidate the model,
data contract, security controls, and failure modes before operational use.
