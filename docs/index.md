---
hide:
  - toc
---

<section class="project-hero">
  <div class="project-copy">
    <h1>WLCR-SEA</h1>
    <p class="project-subtitle">Auditable request-local cellular forecasting under telemetry loss</p>
    <p class="project-lead">Predict one cell's next 24 hours from its own 336-hour history and mask without cross-cell lookups. Unavailable seasonal references are hard-masked, every request logs a replayable per-member audit record, and five commodity CPU cores serve scoring plus JSON auditing in 26.1 ms median latency.</p>
    <div class="project-actions">
      <a class="md-button md-button--primary" href="local-demo/">Run locally</a>
      <a class="md-button" href="guide/method/">Method</a>
      <a class="md-button" href="research/evidence/">Results</a>
      <a class="md-button" href="assets/local-demo/model.json" target="_blank" rel="noopener">Model weights</a>
    </div>
  </div>
  <div class="project-wordmark">
    <img class="wordmark-light" src="assets/brand/logo.svg" alt="WLCR-SEA Predictor">
    <img class="wordmark-dark" src="assets/brand/logo-dark.svg" alt="WLCR-SEA Predictor">
  </div>
</section>

## Research setting and method

<div class="setting-layout">
  <figure class="paper-figure">
    <a href="images/paper_figure_framework.png" target="_blank" rel="noopener">
      <img src="images/paper_figure_framework.png" alt="WLCR-SEA architecture from one-cell request to eight seasonal experts, hard-masked routing, bounded forecast, and audit record">
    </a>
    <figcaption>One cell's history and frozen shared assets produce a 24-hour forecast and replayable per-member audit record.</figcaption>
  </figure>
  <div>
    <p>WLCR-SEA is a stateless, request-local forecaster for cellular traffic under missing telemetry. The scorer reads only the target cell's values and masks, a frozen training prior, and shared parameters—never querying neighboring cells or cached requests.</p>
    <ul class="fact-list">
      <li><strong>Single-cell isolation</strong><span>Bitwise identical across 256 cross-request tests</span></li>
      <li><strong>336 h × 4</strong><span>History and binary observation mask</span></li>
      <li><strong>Eight seasonal experts</strong><span>Three lags, two medians, trend, window median, prior</span></li>
      <li><strong>24 h × 4</strong><span>Five-model ensemble (148.8 KiB total)</span></li>
      <li><strong>Replayable audit</strong><span>Per-member values, masks, weights, residuals, checks</span></li>
    </ul>
  </div>
</div>

## Main findings

| Question | Reported result (exploratory single-region trace, 727 evaluable cells) |
| --- | --- |
| Clean history | DLinear achieves lower **macro-indicator WAPE** (0.1854 vs. 0.1955 for WLCR-SEA); WLCR-SEA ties 73D LightGBM (0.1951). |
| Moderate loss (20–30%) | WLCR-SEA ties DLinear-Aug and PatchTST-Aug (6/6 intervals span zero under both original and aligned WAPE selection) while beating GRU-D-Direct-Aug and Static-Aug. |
| Severe loss (50%, 4 patterns) | WLCR-SEA beats all three neural controls across **12/12** macro-indicator WAPE intervals under both selection rules and **18/18** PRB planning-cost ($C_3, C_9$) intervals (cutting $C_3$ by 2.2–9.2% and $C_9$ by 7.4–24.8% under aligned WAPE selection). |
| Static floor vs. dynamic routing | Against matched 5-seed Static-Aug, the shared seasonal experts, hard masks, and outage training supply **87.5–99.8%** of the 50%-loss macro-indicator WAPE gain, while dynamic routing recovers **0.0051–0.0071** macro-indicator WAPE on clean and moderate days. |
| Unseen cells & 12:00 / 18:00 starts | Five-fold cell-disjoint refits win **16/16** severe neural intervals at 50% loss (macro-indicator WAPE 0.1967 clean; 0.2218–0.2509 severe). Frozen midnight WLCR-SEA transfers directly to 12:00 and 18:00 starts (**30/30** primary neural CIs < 0 where frozen neural baselines collapse). |
| Auditability | Unavailable-expert weight: **0**; envelope violations: **0**; top-weight deletion raises macro-indicator WAPE nearly 6× more than random deletion (+0.00595 vs. +0.00104); masking one weekly PRB spike drops the 5-member forecast from **9.738 to 9.185 PRBs**. |
| Low-compute CPU serving | On **5 CPU cores**, median batch-1 latency is **8.827 ms** prediction-only and **26.089 ms** with JSON auditing (210.7 KiB avg.)—faster than 1 CPU core (34.644 / 44.138 ms) and **4 Tesla P40 GPUs** (22.406 / 32.505 ms). Daily scoring of 736 cells takes **19.2 s/day** (**151.4 MiB/day**). |

[Read the full protocol, tables, intervals, and limitations →](research/evidence.md)

## Scope

<div class="scope-box">
  <ul>
    <li><strong>Exploratory accuracy claims:</strong> evaluated on one anonymous region (July 20–August 18, 2024) where the evaluation week informed development; confirming accuracy requires testing a frozen pipeline on a later unseen week.</li>
    <li><strong>Replay boundary:</strong> audit records prove logged expert values, weights, and corrections add up to the forecast; verifying a summary expert directly also requires retaining the raw input history and masks.</li>
    <li><strong>Uncertainty and surges:</strong> routing entropy correlates near zero with error (-0.0196) and is not a calibrated uncertainty score; sudden unannounced demand surges remain untested.</li>
    <li><strong>Privacy and operational scope:</strong> request-local scoring is not a privacy guarantee by itself, and offline PRB planning costs do not prove live scheduler savings or SLA guarantees.</li>
  </ul>
</div>
