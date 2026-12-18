<p align="center">
  <img src="docs/assets/brand/logo-horizontal.svg" width="540" alt="WLCR-SEA Predictor logo">
</p>

<p align="center">
  <strong>Auditable request-local cellular traffic forecasting under telemetry loss, built for low-compute CPU serving.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square" alt="License: Apache 2.0"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.8%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.8+"></a>
</p>


<p align="center">
  <a href="docs/index.md">Website</a> ·
  <a href="docs/local-demo.md">Local Demo</a> ·
  <a href="paper/main.pdf">Manuscript PDF</a> ·
  <a href="MODEL_CARD.md">Model Card</a> ·
  <a href="demo/checkpoints/">Pinned Weights</a> ·
  <a href="#research-dataset">Dataset</a> ·
  <a href="README_CN.md">中文</a>
</p>

WLCR-SEA reads one cell's previous **336 hours × 4 traffic indicators** and
forecasts its next **24 hours × 4 indicators**. Scoring is stateless and
request-local: it uses only the current cell's values and masks, a frozen
training prior, and shared parameters—never looking up neighboring cells or
cached requests. The public Demo runs the same five-model ensemble (`148.8 KiB`
total) used for the reported results.

## Why WLCR-SEA

- **Single-cell isolation.** The scorer never uses cell ID as a feature or
  lookup key and cannot query peer cells, topology, metadata, or cached
  requests. Altering every other request leaves outputs bitwise identical
  across 256 stratified tests.
- **Resilience to severe telemetry loss and schedule shifts.** Eight
  hand-auditable seasonal experts (three lags, two same-hour medians, a clipped
  weekly trend, a window median, and a frozen training prior) are hard-masked
  whenever supporting readings are missing. Relative lag indexing also allows
  frozen midnight checkpoints to transfer directly to 12:00 and 18:00 start
  times where frozen neural baselines collapse.
- **Replayable per-member audit records.** Every response can log per-member
  expert values, availability, sparse routing weights, bounded corrections,
  checkpoint hashes, and envelope checks. Like a store receipt, the record
  proves the logged numbers add up to the forecast; verifying individual
  summaries (such as the 14-day median) directly also requires the input
  history and masks. Routing weights explain internal allocation, not causal
  effects or calibrated uncertainty.

This is an exploratory research implementation for constrained data access and
missing telemetry—not a universally best clean-history forecaster and not a
privacy system on its own.

## Method

<p align="center">
  <a href="docs/images/paper_figure_framework.png">
    <img src="docs/images/paper_figure_framework.png" width="94%" alt="WLCR-SEA architecture: eight seasonal experts, hard availability masking, sparse routing, bounded residual, forecast, and audit record">
  </a>
</p>

First, WLCR-SEA builds eight named seasonal experts in `log1p` space from the
336-hour request and each checkpoint's frozen `(24, 4)` training prior. Second,
reliability-aware Entmax 1.5 routing operates exclusively over the available
expert set, forcing unavailable experts to exact zero weight. Finally, a small
bounded residual refines the routed baseline inside a hard checkable envelope,
and the five members are inverse-transformed, floored, and averaged in linear
traffic space.

The full expert definitions, availability rules, equations, and replay
verification boundary are on the [Method page](docs/guide/method.md).

## Evidence

Across 527,760 hourly records from 736 cells in one anonymous region (727
evaluable cells; **exploratory**, since the August 12–18 evaluation week
informed development):

| Question | Reported result |
| --- | --- |
| Clean history | DLinear achieves the lowest **macro-indicator WAPE** (**0.1854** vs. **0.1955** for WLCR-SEA); WLCR-SEA ties 73D LightGBM (0.1951). |
| Moderate loss (20–30%) | WLCR-SEA, DLinear-Aug, and PatchTST-Aug tie (all 6/6 intervals span zero under both original and aligned WAPE selection); WLCR-SEA beats GRU-D-Direct-Aug and Static-Aug. |
| Severe loss (50%, 4 patterns) | WLCR-SEA beats DLinear-Aug, PatchTST-Aug, and GRU-D-Direct-Aug across **12/12** macro-indicator WAPE intervals under both selection rules (**0.2196** block, **0.2460** tail, **0.2172** async., **0.2169** MCAR) and **18/18** PRB planning-cost ($C_3, C_9$) intervals (cutting $C_3$ by 2.2–9.2% and $C_9$ by 7.4–24.8% under aligned WAPE selection). |
| Why it works (Static-Aug) | Shared seasonal experts, hard masks, and outage training supply **87.5–99.8%** of the 50%-loss macro-indicator WAPE gain (three of four severe intervals span zero vs. Static-Aug), while dynamic routing recovers **0.0051–0.0071** macro-indicator WAPE on clean and moderate days and lowers $C_3/C_9$ on clean, 50% block, and 50% async. regimes. |
| Unseen cells & shifted starts | Five-fold cell-disjoint refits (seed 42) reach **0.1967** clean macro-indicator WAPE and win **16/16** severe neural intervals at 50% loss (prior mass 5.20–6.74%). Frozen midnight checkpoints transfer directly to **12:00 / 18:00** start times (**30/30** primary neural CIs < 0 where frozen neural baselines collapse); 5-seed refits win **15/16** severe neural CIs. |
| Auditability | **0** unavailable-expert weight, **0** envelope violations, top-weight expert deletion hurts nearly 6× more than random deletion (+0.00595 vs. +0.00104 macro-indicator WAPE), and masking a single weekly PRB spike shifts the 5-member forecast from **9.738 to 9.185 PRBs**. |
| Low-compute CPU serving | All five checkpoints total **148.8 KiB**. On **5 commodity CPU cores**, median batch-1 latency is **8.827 ms** prediction-only and **26.089 ms** with full JSON auditing (avg. 210.7 KiB)—faster than 1 CPU core (34.644 / 44.138 ms) and **faster than 4 Tesla P40 GPUs** (22.406 / 32.505 ms). Daily scoring of 736 cells takes **19.2 s/day** (**151.4 MiB/day**). |

See [Results and limitations](docs/research/evidence.md) for all complete
tables, confidence intervals, figures, and scope boundaries, or read the full
anonymous [Manuscript PDF](paper/main.pdf).

Metric labels are intentionally explicit. **Macro-indicator WAPE** computes
WAPE separately for the four indicators and averages those values;
**macro-cell WAPE** averages cell-level values, while **pooled WAPE** combines
the numerator and denominator over all evaluated points. Results from these
different aggregation schemes are not silently compared.

## Run

The [browser-local Demo](docs/local-demo.md) runs without installing model dependencies. See [REVIEW.md](REVIEW.md) to serve the bundled website on localhost. The five models run on your computer and CSV contents stay on your device. The former hosted Hugging Face experience is retired.

<details>
<summary>Optional: run the Python interface locally</summary>

```bash
cd /path/to/review-package
python -m pip install -r requirements-demo.txt
python demo/app.py
```

The app reads and verifies the five bundled model checkpoints and automatically
previews a synthetic 336-hour sample. Click **Run forecast** to create the
downloadable forecast CSV and versioned audit JSON. The local Python interface
accepts CSV files up to 5 MB.

</details>

## Research dataset

The experiments use the training CSV inside a
[Huawei-hosted online-stage archive](https://res-static.hc-cdn.cn/cloudbu-site/china/zh-cn/wuxian-gaoxiao2026/1780886490950118786.zip).
Extract `线上阶段数据集/AI数据集/train_data.csv` to `data/train_data.csv` and
verify SHA-256 `d274407a3db51ba4871851ab447bcc75202bb567337464d85ea280662f3bf1da`.
The source archive does not include a separate data-license file. This project
does not redistribute the data, and its Apache-2.0 code license does not grant
rights to the dataset; use it only under the source provider's applicable
terms. Exact download, archive hash, and extraction commands are in
[`REPRODUCTION.md`](REPRODUCTION.md#3-input-data).

## Reproduce, cite, and license

- **Reproduce:** follow [`REPRODUCTION.md`](REPRODUCTION.md) for inputs,
  installation, public-checkpoint verification, tests, training, supplementary
  evaluations, and evidence generation.
- **Cite:** author information is withheld during anonymous review. Refer to
  release `ensemble-v1` and the checksums in `demo/checkpoints/SHA256SUMS`.
  Machine-readable metadata is in [`CITATION.cff`](CITATION.cff).
- **License:** Apache License 2.0; see [`LICENSE`](LICENSE).
