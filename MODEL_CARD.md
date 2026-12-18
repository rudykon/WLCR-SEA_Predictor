---
license: apache-2.0
library_name: pytorch
pipeline_tag: time-series-forecasting
tags:
  - time-series
  - traffic-forecasting
  - cellular-networks
  - pytorch
---

# WLCR-SEA Predictor

WLCR-SEA (Window-Local Context Representation with Seasonal Expert Attention)
forecasts cellular traffic using only the target cell's request history and
frozen model assets. Each request contains an ordered 336-hour history and
observation mask. The model forecasts the next 24 hours for four indicators:

1. uplink active users;
2. downlink active users;
3. average used downlink PRBs;
4. average used uplink PRBs.

The two PRB fields are counts of average used physical resource blocks, not
utilization percentages. WLCR-SEA routes between eight named seasonal experts
with hard availability masking, reliability-aware Entmax 1.5 routing, and a
bounded residual, and emits a replayable per-member audit record.

## Public five-model predictor

The `checkpoints/` directory contains the five members used by the public
predictor (`148.8 KiB` total). Each checkpoint stores `schema_version`,
`experiment_version`, its seed, selected configuration and epoch, a frozen
`(24, 4)` training prior, and the CPU `state_dict`. `SHA256SUMS` records their
integrity hashes.

The artifact filenames retain the paper's internal experiment identifier so
that the release can be mapped exactly to research manifests:

| File | Seed | Selected configuration | Epoch |
| --- | ---: | --- | ---: |
| `A6_mixed_aug_seed42.pt` | 42 | `d16_h32_lr1e3_delta025` | 67 |
| `A6_mixed_aug_seed43.pt` | 43 | `d32_h64_lr5e4_delta050` | 40 |
| `A6_mixed_aug_seed44.pt` | 44 | `d16_h32_lr1e3_delta025` | 65 |
| `A6_mixed_aug_seed45.pt` | 45 | `d32_h64_lr5e4_delta050` | 56 |
| `A6_mixed_aug_seed46.pt` | 46 | `d32_h64_lr5e4_delta050` | 65 |

The reader-facing name is **WLCR-SEA five-model ensemble**. Its output is the
arithmetic mean of the five member forecasts after inverse transformation and
output flooring in linear traffic space.

## Load the same predictor as the Demo

Extract the
[anonymous review package](REVIEW.md),
install `requirements-demo.txt`, and use the verified ensemble loader:

```python
from demo.model_loader import load_ensemble
from demo.runtime import run_forecast

ensemble = load_ensemble()
result = run_forecast("request.csv", ensemble=ensemble)
forecast = result.prediction  # shape: (24, 4), linear traffic space
```

The local runtime pins bundled release
[`ensemble-v1`](demo/checkpoints/SHA256SUMS),
verifies every checkpoint SHA-256, and checks model metadata before loading.
Request parsing, observation-mask handling, five-member aggregation, and audit
export all use the same code path as the public Demo.

## Evaluation snapshot

All accuracy results come from one anonymous regional trace (736 cells,
527,760 cell-hours, July 20–August 18, 2024; 727 evaluable cells) and are
**exploratory**, because the August 12–18 evaluation week informed development:

- **Clean history:** macro-cell WAPE `0.177612`, pooled WAPE `0.184915`, and
  macro-indicator WAPE `0.195511` (DLinear achieves `0.1854` macro-indicator
  WAPE; 73D LightGBM achieves `0.1951`).
- **Moderate loss (20–30%):** ties WAPE-selected DLinear-Aug and PatchTST-Aug
  (6/6 intervals span zero) while beating GRU-D-Direct-Aug and Static-Aug.
- **Severe loss (50%, four patterns incl. MCAR):** beats DLinear-Aug,
  PatchTST-Aug, and GRU-D-Direct-Aug across all 12/12 macro-indicator WAPE
  intervals under both original and aligned WAPE selection (`0.2196` block,
  `0.2460` tail, `0.2172` async., `0.2169` MCAR) and 18/18 PRB planning-cost
  ($C_3, C_9$) intervals.
- **Static vs. dynamic attribution:** matched 5-seed Static-Aug supplies
  87.5–99.8% of the 50%-loss macro-indicator WAPE gain, while dynamic routing
  recovers 0.0051–0.0071 macro-indicator WAPE on clean and moderate days.
- **Unseen cells & shifted start times:** 5-fold cell-disjoint refits win 16/16
  severe neural intervals at 50% loss (`0.1967` clean); frozen midnight
  checkpoints transfer directly to 12:00 and 18:00 start times (30/30 primary
  neural intervals < 0).
- **Serving latency:** on 5 commodity CPU cores, median batch-1 latency is
  `8.827 ms` prediction-only and `26.089 ms` with full JSON audit encoding
  (`210.7 KiB` avg.)—faster than 4 Tesla P40 GPUs (`22.406 / 32.505 ms`).

## Intended use and limitations

This release supports exploratory research and reproducibility for
request-local cellular traffic forecasting. It is not a general-purpose
pretrained time-series model and should be validated on a frozen future week
and the target network before operational use. Training data is not included,
and the source dataset's terms are separate from this model release. PyTorch
`.pt` files use pickle-based serialization; load only trusted files and verify
their checksums.

Audit records prove downstream arithmetic consistency from logged expert
values, weights, and bounded corrections to the ensemble forecast; checking
summary experts (such as the 14-day median) against raw telemetry also requires
retaining the input history and effective masks. Routing weights describe
internal allocation—not causal effects, feature attributions, or calibrated
uncertainty estimates—and sudden unannounced demand surges remain untested.

## License

Apache License 2.0. See `LICENSE`.
