# Method

WLCR-SEA maps a one-cell request $x \in \mathbb{R}^{336 \times 4}$ and its
binary observation mask $m \in \{0, 1\}^{336 \times 4}$ to a 24-hour forecast
$\hat{y} \in \mathbb{R}^{24 \times 4}$ back on the raw scale. An ingress layer
authorizes callers and builds windows, while the stateless scorer $F_\Theta$
reads only the target cell's values and masks, a frozen training prior, and
shared model parameters. It never uses cell ID as a feature or lookup key and
cannot access neighboring cells, topology, metadata, or cached requests.

## Terms

| Term | Meaning in this project |
| --- | --- |
| **Seasonal expert** | A hand-auditable candidate forecast derived from one historical pattern |
| **Availability mask** | Binary indicator $m_{h,q,j} \in \{0, 1\}$ of whether an expert's evidence is present |
| **Reliability support** | Support fraction $\rho_{h,q,j} \in [0, 1]$ (e.g., observed days $/ 14$ for the 14-day median) |
| **Routing weight** | Sparse $\operatorname{Entmax}_{1.5}$ weight over available experts |
| **Bounded residual** | A learned log-space correction capped within $[-\delta_{\max}, +\delta_{\max}]$ |
| **Audit record** | Per-member expert values, availability, weights, residuals, predictions, and bound checks |

These terms are used consistently across the website, Demo, exports, and code.

<figure class="paper-figure">
  <a href="../../images/paper_figure_framework.png" target="_blank" rel="noopener">
    <img src="../../images/paper_figure_framework.png" alt="WLCR-SEA candidate construction, availability masking, reliability-aware Entmax routing, bounded residual, forecast, and audit record">
  </a>
  <figcaption>Online request-local serving versus offline pooled training: eight seasonal experts are filtered, sparsely routed, and refined within a fixed bound.</figcaption>
</figure>

## 1. Relative lag indexing and eight seasonal experts

Observed readings enter in log space as $z = \log(1 + x)$ to preserve true
zeros while compressing traffic peaks. For future step $h \in \{1,\dots,24\}$,
the same clock hour $d$ days earlier sits at zero-based history index:

\[
i(h, d) = 335 + h - 24d, \qquad 1 \le h \le 24,\quad 1 \le d \le 14.
\]

Because this lookup uses relative offsets rather than fixed clock-hour input
slots, it works identically at any forecast start time $o$ (step $h$ maps to
clock hour $(o + h - 1) \bmod 24$), enabling zero-retraining transfer of frozen
midnight checkpoints to 12:00 and 18:00 start times.

For every step $h$ and indicator $q$, WLCR-SEA builds eight named seasonal
experts in $\log(1 + x)$ space ($\kappa = 0.5$):

| # | Seasonal expert | Value $v_{h,q,j}$ | Available ($m_{h,q,j}=1$) & reliability $\rho_{h,q,j}$ |
| --- | --- | --- | --- |
| 1 | Last day | $z_{t+h-24,q}$ | Observed point; $\rho = 1$ |
| 2 | Last week | $z_{t+h-168,q}$ | Observed point; $\rho = 1$ |
| 3 | Two weeks | $z_{t+h-336,q}$ | Observed point; $\rho = 1$ |
| 4 | 7-day same-hour median | $\operatorname{median}_{d=1}^{7} z_{t+h-24d,q}$ | Any observed day; observed count $/ 7$ |
| 5 | 14-day same-hour median | $\operatorname{median}_{d=1}^{14} z_{t+h-24d,q}$ | Any observed day; observed count $/ 14$ |
| 6 | Clipped weekly trend | $v_2 + \operatorname{clip}(v_2 - v_3, -\kappa, \kappa)$ | Both weekly points observed; $\min(\rho_2, \rho_3)$ |
| 7 | Window median | $\operatorname{median}_{u=t-335}^{t} z_{u,q}$ | Any observed hour; observed count $/ 336$ |
| 8 | Frozen training prior | $\mu^{\mathrm{train}}_{h,q}$ | Always available in a fitted checkpoint; $\rho = 1$ |

The observation mask is authoritative. Whenever missing readings are removed,
every summary expert is recomputed strictly from surviving observations;
placeholder values never leak into medians, trends, or the five-number window
context $\mathbf{s}_q = [\operatorname{mean}_q, \operatorname{median}_q, \operatorname{sd}_q, r_{\mathrm{miss},q}, r_{\mathrm{trend},q}]$.
Each of the five checkpoints stores its own frozen `(24, 4)` training prior
(median $\log(1+y)$ per step and indicator over training requests).

## 2. Hard-masked sparse routing

The router embeds forecast horizon, indicator, expert type, expert value,
fixed timescale $\boldsymbol{\Delta} = (24,168,336,96,180,252,168,0)/336$,
reliability support, and window context $\mathbf{s}_q$. It applies
reliability-aware **$\operatorname{Entmax}_{1.5}$** strictly over the
compacted available expert set $A_{h,q} = \{j : m_{h,q,j} = 1\}$, then restores
the eight-position layout:

- unavailable experts receive **exact zero weight** structurally;
- available weights are non-negative and sum to one;
- reliability terms adjust preference among available experts (with training
  penalty $\lambda_{\mathrm{rel}} = 10^{-3}$) but can never reactivate a
  missing expert;
- sparse support keeps the internal allocation human-inspectable (mean 5.223
  active experts).

Routing weight records internal allocation, not causal attribution. Deletion
audits verify whether high-weight experts carry larger empirical influence when
removed, without turning attention into a causal explanation.

## 3. Bounded residual

The routed expert average forms the log-space baseline $b_{h,q}$. A lightweight
MLP produces a correction passed through $\tanh$ and the checkpoint's fixed
bound $\delta_{\max}$ (`0.25` or `0.50` in log space):

\[
\hat{y}_{h,q}^{\log} = \sum_{j \in A_{h,q}} \alpha_{h,q,j}\, v_{h,q,j}
+ \delta_{\max}\,\tanh(r_{h,q}).
\]

Every member prediction therefore stays inside a hard checkable envelope:

\[
\left[\min_{j \in A_{h,q}} v_{h,q,j} - \delta_{\max},\;
      \max_{j \in A_{h,q}} v_{h,q,j} + \delta_{\max}\right].
\]

Across the evaluation trace, corrections remain small (median $|\delta / b|$ is
0.62%; 90th percentile is 3.07%) and zero predictions violate the envelope.

## 4. Five-model ensemble

The primary predictor combines seeds 42–46 (`148.8 KiB` total). Each member
constructs experts using its own frozen prior, inverse-transforms back to raw
traffic via $\exp(\hat{y}^{\log}) - 1$, applies the `1e-4` non-negative floor,
and then averages the five raw-scale `24 × 4` arrays arithmetically.

[Open the browser-local Demo](../local-demo.md){ .md-button .md-button--primary target="_blank" rel="noopener" }
[Inspect the pinned checkpoints](../assets/local-demo/model.json){ .md-button target="_blank" rel="noopener" }

## 5. Audit record and replay boundary

Every response can emit a per-member audit record (each member preserved
separately, because averaging log-space baselines would not reconstruct a
raw-scale ensemble mean after nonlinear inversion and flooring). The versioned
JSON export records source and runtime identifiers, input hash, missingness
seed and effective mask, model revision, checkpoint SHA-256 hashes, and
per-member expert values, availability, weights, residuals, envelopes, and
violation counts.

**What replay verifies.** Like a store receipt, the audit record proves that
the logged expert values, weights, and bounded corrections add up to the
returned forecast—yet a miscomputed summary (such as a corrupted 14-day median)
could still pass every downstream check. Directly verifying expert 5 requires
retaining the 14 timestamped same-hour readings and effective masks: list the
visible days $D$, check $\mathbf{1}\{|D|>0\}$ and $|D|/14$, and recompute the
median of $z_{t+h-24d,q}$ over $D$ (or verify the prior placeholder and zero
weight when $D = \varnothing$). Full end-to-end replay requires the $336 \times 4$
window, masks, versioned preprocessing, frozen priors, and five checkpoints;
verifying raw telemetry integrity requires an external data source.

In production-style serving benchmarks (`experiments/serving_audit_record.py`),
complete five-member JSON records average **210.7 KiB** (`162.6–231.9 KiB`),
amounting to **151.4 MiB/day** ($\approx 4.4$ GiB/month) across all 736 cells
(excluding transport, disk, and raw-input storage).
