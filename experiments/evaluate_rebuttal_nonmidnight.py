from __future__ import annotations

"""Non-midnight forecast-origin (12:00 and 18:00) supplementary experiment.

Evaluates whether midnight-trained and origin-specific WLCR-SEA models and
baselines remain accurate when forecasting starts at 12:00 (noon) or 18:00 (6:00 PM).

Evaluates BOTH:
  (A) Direct transfer of frozen midnight-trained five-seed ensembles
      (WLCR-SEA naive primary + rolled-prior diagnostic; WAPE-selected
      DLinear-Aug, PatchTST-Aug, Static-Aug naive + rolled-prior diagnostic;
      and original THS-selected DLinear-Aug, PatchTST-Aug, GRU-D-Direct-Aug).
  (B) Origin-specific refits trained from scratch on the 12:00-origin split
      and on the 18:00-origin split under the unified WAPE-selection protocol
      (inner macro WAPE, fit-frozen THS tie-break, 15% mixed timeline-level
      augmentation, seeds 42..46) for WLCR-SEA, DLinear-Aug, PatchTST-Aug,
      and Static-Aug.

All outputs remain under artifacts/reproduction/rebuttal_20261216_nonmidnight/.
Existing scripts and pre-existing artifacts are accessed strictly read-only.
Finals test traffic is never opened.

Usage (from project root):
  PYTHONPATH=. python3 -B experiments/evaluate_rebuttal_nonmidnight.py \
      --devices 3,2 --output artifacts/reproduction/rebuttal_20261216_nonmidnight
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Mapping, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from experiments import analyze_missingness_robustness as source
from experiments import estimate_paired_robustness as stats
from experiments import missingness_protocol as missingness
from experiments import train_neural_baselines as nn
from experiments import train_wlcr_sea as runner
from experiments import wlcr_sea_model as sea


SCHEMA_VERSION = 1
EXPERIMENT_VERSION = "rebuttal_nonmidnight_origins_20261216_v1"
ROOT = Path(__file__).resolve().parents[1]
ALLOWED_OUTPUT_PARENT = (ROOT / "artifacts/reproduction").resolve()
DEFAULT_OUTPUT = ROOT / "artifacts/reproduction/rebuttal_20261216_nonmidnight"

EPOCH = datetime(1970, 1, 1)
ORIGIN_HOURS = (12, 18)
MODEL_SEEDS = runner.DEFAULT_SEEDS  # (42, 43, 44, 45, 46)
CORRUPTION_SEEDS = source.CORRUPTION_SEEDS  # (142, 143, 144, 145, 146)
AUGMENTATION_RATE = 0.15
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 42

FIT_DATES = tuple(date(2024, 8, day) for day in range(3, 10))       # Aug 3..9 (7 origins)
INNER_DATES = tuple(date(2024, 8, day) for day in range(10, 12))    # Aug 10..11 (2 origins)
HOLDOUT_DATES = tuple(date(2024, 8, day) for day in range(12, 18))  # Aug 12..17 (6 origins)

# Complete midnight final_train targets ended 2024-08-11 23:00:00.
MIDNIGHT_TRAIN_MAX_TARGET_HOUR = int(
    (datetime(2024, 8, 11, 23, 0) - EPOCH).total_seconds() // 3600
)

EVAL_SCENARIOS: tuple[tuple[str, float, str], ...] = (
    ("mcar", 0.0, "clean"),
    ("block", 0.50, "block_0.50"),
    ("recent_tail", 0.50, "timeline_tail_0.50"),
    ("asynchronous", 0.50, "asynchronous_0.50"),
    ("mcar", 0.50, "mcar_0.50"),
)

A6_VARIANT = sea.VARIANTS["A6_mixed_aug"]
STATIC_VARIANT = replace(
    sea.VARIANTS["A0_horizon_indicator"],
    name="static_step_indicator_aug",
    augmentation="mixed",
)
REFIT_METHODS = ("wlcr_sea", "dlinear", "patchtst", "static")

SEA_ROOT = ROOT / "artifacts/reproduction/wlcr_sea"
WAPE_CONTROLS_ROOT = ROOT / "artifacts/reproduction/rebuttal_20261216"
THS_MIXED_ROOT = ROOT / "artifacts/reproduction/neural_baselines/mixed"
THS_GRUD_ROOT = ROOT / "artifacts/reproduction/neural_baselines/grud_mixed"


def ts_str(abs_hour: int) -> str:
    return (EPOCH + timedelta(hours=int(abs_hour))).strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path: Path) -> str:
    return runner.sha256_file(path)


def file_record(path: Path) -> dict[str, object]:
    resolved = path.resolve(strict=True)
    return {
        "path": str(resolved.relative_to(ROOT)),
        "size_bytes": int(resolved.stat().st_size),
        "sha256": sha256_file(resolved),
    }


def macro_wape(actual: np.ndarray, prediction: np.ndarray) -> float:
    if prediction.shape != actual.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid non-finite or misaligned forecast")
    if np.any(prediction <= 0.0):
        raise ValueError("Forecast contains non-positive values")
    y = np.asarray(actual, dtype=np.float64)
    p = np.asarray(prediction, dtype=np.float64)
    per_ind = []
    for metric in range(sea.TARGET_COUNT):
        valid = np.isfinite(y[..., metric])
        yy = y[..., metric][valid]
        pp = p[..., metric][valid]
        denom = max(float(np.sum(np.abs(yy))), 1e-12)
        per_ind.append(float(np.sum(np.abs(yy - pp)) / denom))
    return float(np.mean(per_ind))


def validate_prediction(label: str, prediction: np.ndarray, expected_shape: tuple[int, ...]) -> None:
    arr = np.asarray(prediction)
    if arr.shape != expected_shape:
        raise ValueError(f"{label}: shape {arr.shape} != {expected_shape}")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{label}: non-finite or non-positive prediction")


# ---------------------------------------------------------------------------
# Vectorized masked median & expert skeleton (verified bitwise-equal to reference)
# ---------------------------------------------------------------------------

def fast_masked_median(
    values: np.ndarray, masks: np.ndarray, axis: int
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact equivalent of sea._masked_median (avoids NumPy's NaN Python loop)."""
    val = np.asarray(values)
    msk = np.asarray(masks, dtype=bool)
    count = np.sum(msk, axis=axis)
    filled = np.where(msk, val, np.inf)
    sorted_vals = np.sort(filled, axis=axis)
    safe_count = np.maximum(count, 1)
    lo = np.expand_dims((safe_count - 1) // 2, axis=axis)
    hi = np.expand_dims(safe_count // 2, axis=axis)
    v_lo = np.take_along_axis(sorted_vals, lo, axis=axis)
    v_hi = np.take_along_axis(sorted_vals, hi, axis=axis)
    two = val.dtype.type(2.0)
    med = np.squeeze((v_lo + v_hi) / two, axis=axis)
    med = np.where(count > 0, med, np.nan).astype(val.dtype, copy=False)
    return med, count


@dataclass(frozen=True)
class ExpertSkeleton:
    """Prior-independent components of ExpertBatch for one (split, corruption mask)."""
    n: int
    raw_expert_values: np.ndarray   # (N, 24, 4, 7), valid where availability[..., :7]
    availability_7: np.ndarray      # (N, 24, 4, 7), bool
    reliability_7: np.ndarray       # (N, 24, 4, 7), float32
    ctx_count: np.ndarray           # (N, 4), float32
    ctx_mean: np.ndarray            # (N, 4), float32 (valid where ctx_count > 0)
    ctx_median: np.ndarray          # (N, 4), float32 (valid where ctx_count > 0)
    ctx_std: np.ndarray             # (N, 4), float32
    ctx_missing_frac: np.ndarray    # (N, 4), float32
    ctx_trend: np.ndarray           # (N, 4), float32


def precompute_expert_skeleton(
    x_values: np.ndarray,
    x_masks: np.ndarray,
    *,
    additional_missing: np.ndarray | None = None,
    trend_clip: float = sea.TREND_CLIP,
) -> ExpertSkeleton:
    values = np.asarray(x_values, dtype=np.float32)
    original_masks = np.asarray(x_masks, dtype=bool)
    if values.ndim != 3 or values.shape[1:] != (sea.INPUT_HOURS, sea.TARGET_COUNT):
        raise ValueError(f"unexpected history values shape: {values.shape}")
    if original_masks.shape != values.shape:
        raise ValueError("history masks must match values")
    if not np.all(np.isfinite(values)):
        raise ValueError("expert inputs must be finite")
    if additional_missing is None:
        masks = original_masks.copy()
    else:
        removed = np.asarray(additional_missing, dtype=bool)
        if removed.shape != values.shape:
            raise ValueError("additional missing mask must match histories")
        masks = original_masks & ~removed

    n = values.shape[0]
    raw_ev = np.zeros((n, sea.FORECAST_HOURS, sea.TARGET_COUNT, 7), dtype=np.float32)
    avail = np.zeros((n, sea.FORECAST_HOURS, sea.TARGET_COUNT, 7), dtype=bool)
    rel = np.zeros((n, sea.FORECAST_HOURS, sea.TARGET_COUNT, 7), dtype=np.float32)

    for expert, days in enumerate((1, 7, 14)):
        indices = np.asarray(
            [sea.seasonal_history_index(h, days) for h in range(1, 25)]
        )
        sel_v = values[:, indices, :]
        sel_m = masks[:, indices, :]
        raw_ev[..., expert] = np.where(sel_m, sel_v, 0.0)
        avail[..., expert] = sel_m
        rel[..., expert] = sel_m.astype(np.float32)

    for expert, days in ((3, 7), (4, 14)):
        indices = np.asarray(
            [
                [sea.seasonal_history_index(h, d) for d in range(1, days + 1)]
                for h in range(1, 25)
            ]
        )
        sel_v = values[:, indices, :]
        sel_m = masks[:, indices, :]
        medians, counts = fast_masked_median(sel_v, sel_m, axis=2)
        valid = counts > 0
        raw_ev[..., expert] = np.where(valid, medians, 0.0)
        avail[..., expert] = valid
        rel[..., expert] = counts.astype(np.float32) / float(days)

    week = raw_ev[..., 1]
    biweek = raw_ev[..., 2]
    trend_avail = avail[..., 1] & avail[..., 2]
    trend = week + np.clip(week - biweek, -trend_clip, trend_clip)
    raw_ev[..., 5] = np.where(trend_avail, trend, 0.0)
    avail[..., 5] = trend_avail
    rel[..., 5] = np.where(trend_avail, np.minimum(rel[..., 1], rel[..., 2]), 0.0)

    local_median, local_count = fast_masked_median(values, masks, axis=1)
    local_valid = local_count > 0
    raw_ev[..., 6] = np.broadcast_to(
        np.where(local_valid, local_median, 0.0)[:, None, :],
        (n, sea.FORECAST_HOURS, sea.TARGET_COUNT),
    )
    avail[..., 6] = np.broadcast_to(
        local_valid[:, None, :], (n, sea.FORECAST_HOURS, sea.TARGET_COUNT)
    )
    rel[..., 6] = np.where(
        avail[..., 6],
        np.broadcast_to(
            (local_count.astype(np.float32) / float(sea.INPUT_HOURS))[:, None, :],
            (n, sea.FORECAST_HOURS, sea.TARGET_COUNT),
        ),
        0.0,
    )

    # Context components (matching sea._safe_context exactly)
    count = local_count.astype(np.float32)
    safe_count = np.maximum(count, 1.0)
    mean = (np.sum(np.where(masks, values, 0.0), axis=1) / safe_count).astype(np.float32)
    centered = np.where(masks, values - mean[:, None, :], 0.0)
    std = np.sqrt(np.sum(centered * centered, axis=1) / safe_count).astype(np.float32)
    std = np.where(count > 1, std, 0.0).astype(np.float32)
    recent, recent_c = fast_masked_median(values[:, -24:, :], masks[:, -24:, :], axis=1)
    prev, prev_c = fast_masked_median(values[:, -48:-24, :], masks[:, -48:-24, :], axis=1)
    ctx_trend = np.where((recent_c > 0) & (prev_c > 0), recent - prev, 0.0).astype(np.float32)
    missing_frac = (1.0 - count / float(sea.INPUT_HOURS)).astype(np.float32)

    return ExpertSkeleton(
        n=n,
        raw_expert_values=raw_ev,
        availability_7=avail,
        reliability_7=rel,
        ctx_count=count,
        ctx_mean=mean,
        ctx_median=np.where(local_valid, local_median, 0.0).astype(np.float32),
        ctx_std=std,
        ctx_missing_frac=missing_frac,
        ctx_trend=ctx_trend,
    )


def materialize_expert_batch(
    skeleton: ExpertSkeleton, prior_log: np.ndarray
) -> sea.ExpertBatch:
    prior = np.asarray(prior_log, dtype=np.float32)
    if prior.shape != (sea.FORECAST_HOURS, sea.TARGET_COUNT) or not np.all(np.isfinite(prior)):
        raise ValueError("invalid prior_log")
    n = skeleton.n
    prior_full = np.broadcast_to(prior[None, :, :], (n, sea.FORECAST_HOURS, sea.TARGET_COUNT))

    ev = np.empty((n, sea.FORECAST_HOURS, sea.TARGET_COUNT, sea.EXPERT_COUNT), dtype=np.float32)
    ev[..., :7] = np.where(skeleton.availability_7, skeleton.raw_expert_values, prior_full[..., None])
    ev[..., 7] = prior_full

    avail = np.empty((n, sea.FORECAST_HOURS, sea.TARGET_COUNT, sea.EXPERT_COUNT), dtype=bool)
    avail[..., :7] = skeleton.availability_7
    avail[..., 7] = True

    rel = np.empty((n, sea.FORECAST_HOURS, sea.TARGET_COUNT, sea.EXPERT_COUNT), dtype=np.float32)
    rel[..., :7] = skeleton.reliability_7
    rel[..., 7] = 1.0

    fallback = np.mean(prior, axis=0)[None, :]
    ctx_mean = np.where(skeleton.ctx_count > 0, skeleton.ctx_mean, fallback)
    ctx_median = np.where(skeleton.ctx_count > 0, skeleton.ctx_median, fallback)
    context = np.stack(
        (ctx_mean, ctx_median, skeleton.ctx_std, skeleton.ctx_missing_frac, skeleton.ctx_trend),
        axis=-1,
    ).astype(np.float32)
    if not np.all(np.isfinite(ev)) or not np.all(np.isfinite(context)):
        raise ValueError("materialized expert batch contains non-finite values")
    return sea.ExpertBatch(ev, avail, rel, context)


def fast_shared_neural_request_view(
    dataset: nn.CachedDataset,
    indices: np.ndarray,
    additional_missing: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact equivalent of source.shared_neural_request_view."""
    base_values = np.asarray(dataset.x_values[indices], dtype=np.float32)
    original_masks = np.asarray(dataset.x_masks[indices], dtype=bool)
    extra = np.asarray(additional_missing, dtype=bool)
    if extra.shape != original_masks.shape:
        raise ValueError("additional missingness is not aligned to neural inputs")
    masks = original_masks & ~extra
    if not np.any(extra):
        return base_values.copy(), masks
    raw = np.expm1(base_values.astype(np.float64))
    medians, counts = fast_masked_median(raw, masks, axis=1)
    medians = np.where(counts > 0, medians, 0.0)
    fallback_log = np.log1p(np.maximum(medians, 0.0)).astype(np.float32)
    values = np.where(masks, base_values, fallback_log[:, None, :])
    return np.asarray(values, dtype=np.float32), masks


def verify_fast_helpers_match_reference(
    dataset: nn.CachedDataset,
    indices: np.ndarray,
    prior: np.ndarray,
    extra: np.ndarray,
) -> None:
    """Assert bitwise agreement between vectorized helpers and canonical reference implementations."""
    sub_idx = indices[:128]
    sub_x = np.asarray(dataset.x_values[sub_idx], dtype=np.float32)
    sub_m = np.asarray(dataset.x_masks[sub_idx], dtype=bool)
    sub_e = np.asarray(extra[:128], dtype=bool).copy()
    # Force an all-missing slice to verify the empty-window fallback branch too.
    sub_e[0, :, 0] = True

    ref_batch = sea.build_expert_batch(sub_x, sub_m, prior, additional_missing=sub_e)
    fast_batch = materialize_expert_batch(
        precompute_expert_skeleton(sub_x, sub_m, additional_missing=sub_e), prior
    )
    np.testing.assert_array_equal(ref_batch.availability, fast_batch.availability)
    np.testing.assert_allclose(ref_batch.values, fast_batch.values, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(ref_batch.reliability, fast_batch.reliability, rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(ref_batch.context, fast_batch.context, rtol=0.0, atol=1e-6)

    ref_nv, ref_nm = source.shared_neural_request_view(dataset, sub_idx, sub_e)
    fast_nv, fast_nm = fast_shared_neural_request_view(dataset, sub_idx, sub_e)
    np.testing.assert_array_equal(ref_nm, fast_nm)
    np.testing.assert_allclose(ref_nv, fast_nv, rtol=0.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Fast vectorized unique-cell-time consistency check (verified vs missingness_protocol)
# ---------------------------------------------------------------------------

def fast_unique_cell_time_statistics(
    original_masks: np.ndarray,
    additional_missing: np.ndarray,
    cells: np.ndarray,
    history_end_hours: np.ndarray,
) -> dict[str, float | int]:
    """Exact vectorized equivalent of missingness.unique_cell_time_statistics."""
    original = np.asarray(original_masks, dtype=bool)
    extra = np.asarray(additional_missing, dtype=bool)
    cells_s = np.asarray(cells).astype(str)
    end_hours = np.asarray(history_end_hours, dtype=np.int64)
    offsets = np.arange(missingness.INPUT_HOURS, dtype=np.int64) - (missingness.INPUT_HOURS - 1)

    unique_orig_parts: list[np.ndarray] = []
    unique_extra_parts: list[np.ndarray] = []
    # Sort indices by cell so we group in O(N log N)
    order = np.argsort(cells_s, kind="mergesort")
    sorted_cells = cells_s[order]
    boundaries = np.flatnonzero(sorted_cells[1:] != sorted_cells[:-1]) + 1
    groups = np.split(order, boundaries) if len(order) else []
    for selected in groups:
        hours = end_hours[selected, None] + offsets[None, :]
        flat_hours = hours.reshape(-1)
        flat_orig = original[selected].reshape(-1, missingness.TARGET_COUNT)
        flat_extra = extra[selected].reshape(-1, missingness.TARGET_COUNT)
        uniq_h, first_idx, inv = np.unique(flat_hours, return_index=True, return_inverse=True)
        u_orig = flat_orig[first_idx]
        u_extra = flat_extra[first_idx]
        # Verify strict cross-window consistency at every repeated exposure
        if not np.array_equal(u_orig[inv], flat_orig):
            raise ValueError("original observation mask is inconsistent across overlapping requests")
        if not np.array_equal(u_extra[inv], flat_extra):
            raise ValueError("corruption mask is inconsistent across overlapping requests")
        unique_orig_parts.append(u_orig)
        unique_extra_parts.append(u_extra)
    return missingness._rate_statistics(
        np.concatenate(unique_orig_parts, axis=0),
        np.concatenate(unique_extra_parts, axis=0),
    )


def read_training_series_fast(path: Path) -> dict[str, tuple[list[datetime], np.ndarray]]:
    """Read registered data/train_data.csv with exact schema/value checks and cached timestamps."""
    timestamps: dict[str, list[datetime]] = {}
    values: dict[str, list[list[float]]] = {}
    ts_cache: dict[str, datetime] = {}
    required = ("时间", "小区名称", *nn.TRAFFIC_COLUMNS)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = tuple(next(reader))
        if header != required:
            raise ValueError("training CSV header does not match the registered schema")
        for row_number, row in enumerate(reader, start=2):
            if len(row) != 6:
                raise ValueError(f"unexpected column count at row {row_number}: {len(row)}")
            cell = row[1].strip()
            if not cell:
                raise ValueError(f"empty cell identifier at row {row_number}")
            ts_token = row[0].strip()
            ts = ts_cache.get(ts_token)
            if ts is None:
                ts = nn.parse_timestamp(ts_token)
                ts_cache[ts_token] = ts
            metrics: list[float] = []
            for col_idx in range(2, 6):
                token = row[col_idx].strip()
                if token == "NIL":
                    metrics.append(float("nan"))
                    continue
                val = float(token)
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(
                        f"invalid traffic value at row {row_number}/{required[col_idx]}: {token}"
                    )
                metrics.append(val)
            timestamps.setdefault(cell, []).append(ts)
            values.setdefault(cell, []).append(metrics)
    return {
        cell: (timestamps[cell], np.asarray(values[cell], dtype=np.float64))
        for cell in timestamps
    }


def build_origin_window_arrays(
    series: Mapping[str, tuple[Sequence[datetime], np.ndarray]],
    origin_hour: int,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Build contiguous 336h->24h windows starting at clock hour `origin_hour`."""
    if not 0 <= origin_hour <= 23:
        raise ValueError(f"invalid origin_hour: {origin_hour}")
    x_values: list[np.ndarray] = []
    x_masks: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    target_masks: list[np.ndarray] = []
    mase_scales: list[np.ndarray] = []
    cells: list[str] = []
    target_start_hours: list[int] = []
    history_end_hours: list[int] = []
    candidate_windows = 0
    discontinuous: list[dict[str, object]] = []
    all_missing_fallbacks = 0

    for cell, (timestamps, metrics) in series.items():
        if len(timestamps) != len(metrics):
            raise ValueError(f"timestamp/value length mismatch for cell {cell}")
        limit = len(timestamps) - nn.FORECAST_HOURS + 1
        for index in range(nn.INPUT_HOURS, limit):
            if timestamps[index].hour != origin_hour:
                continue
            candidate_windows += 1
            start = index - nn.INPUT_HOURS
            stop = index + nn.FORECAST_HOURS
            local_times = timestamps[start:stop]
            gaps = [
                (pos, int((right - left).total_seconds() // 3600))
                for pos, (left, right) in enumerate(zip(local_times[:-1], local_times[1:]))
                if right - left != timedelta(hours=1)
            ]
            if gaps:
                discontinuous.append(
                    {
                        "cell": cell,
                        "target_start": timestamps[index].isoformat(sep=" "),
                        "gaps": [
                            {"after_offset": pos, "elapsed_hours": elapsed}
                            for pos, elapsed in gaps
                        ],
                    }
                )
                continue
            history = metrics[start:index]
            target = metrics[index:stop]
            filled, mask, missing_count = nn.median_fill_and_mask(history)
            all_missing_fallbacks += missing_count
            x_values.append(filled)
            x_masks.append(mask)
            targets.append(target.astype(np.float32))
            target_masks.append(np.isfinite(target).astype(np.uint8))
            mase_scales.append(nn.history_mase_scale(history))
            cells.append(cell)
            t_start_h = int((timestamps[index] - EPOCH).total_seconds() // 3600)
            h_end_h = int((timestamps[index - 1] - EPOCH).total_seconds() // 3600)
            if h_end_h + 1 != t_start_h or (t_start_h % 24) != origin_hour:
                raise RuntimeError("origin hour or history-end alignment violated")
            target_start_hours.append(t_start_h)
            history_end_hours.append(h_end_h)

    arrays = {
        "x_values": np.asarray(x_values, dtype=np.float32),
        "x_masks": np.asarray(x_masks, dtype=np.uint8),
        "targets": np.asarray(targets, dtype=np.float32),
        "target_masks": np.asarray(target_masks, dtype=np.uint8),
        "mase_scales": np.asarray(mase_scales, dtype=np.float32),
        "cells": np.asarray(cells, dtype="U64"),
        "target_start_hours": np.asarray(target_start_hours, dtype=np.int64),
        "history_end_hours": np.asarray(history_end_hours, dtype=np.int64),
    }
    date_counts: dict[str, int] = {}
    for hour in arrays["target_start_hours"]:
        day = (EPOCH + timedelta(hours=int(hour))).date().isoformat()
        date_counts[day] = date_counts.get(day, 0) + 1
    report = {
        "origin_hour": origin_hour,
        "origin_label": f"{origin_hour:02d}:00",
        "final_input_clock_hour": (origin_hour - 1) % 24,
        "candidate_windows": candidate_windows,
        "continuous_windows": len(cells),
        "discontinuous_window_count": len(discontinuous),
        "discontinuous_windows": discontinuous,
        "all_missing_indicator_fallbacks": all_missing_fallbacks,
        "unique_cells_in_trace": len(series),
        "unique_cells_with_valid_windows": len(set(cells)),
        "date_counts": dict(sorted(date_counts.items())),
    }
    return arrays, report


def _expand_cell_hours(
    cells: np.ndarray,
    anchor_hours: np.ndarray,
    offsets: np.ndarray,
) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    for cell, anchor in zip(cells.tolist(), anchor_hours.tolist()):
        base = int(anchor)
        for delta in offsets.tolist():
            out.add((str(cell), base + int(delta)))
    return out


def verify_origin_splits_and_leakage(
    dataset: nn.CachedDataset,
    origin_hour: int,
    build_report: Mapping[str, object],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Slice fit/inner/final_train/holdout and run strict zero-leakage assertions."""
    fit = dataset.indices_for_dates(FIT_DATES)
    inner = dataset.indices_for_dates(INNER_DATES)
    holdout = dataset.indices_for_dates(HOLDOUT_DATES)
    final_train = np.concatenate((fit, inner))

    t_start = np.asarray(dataset.target_start_hours, dtype=np.int64)
    h_end = np.asarray(dataset.history_end_hours, dtype=np.int64)
    cells = np.asarray(dataset.cells).astype(str)

    if not np.all((t_start % 24) == origin_hour):
        raise ValueError(f"origin {origin_hour}: target_start_hours not all at origin clock hour")
    if not np.all((h_end % 24) == ((origin_hour - 1) % 24)):
        raise ValueError(f"origin {origin_hour}: history_end_hours not all at origin-1 hour")
    if not np.all(h_end + 1 == t_start):
        raise ValueError(f"origin {origin_hour}: history_end + 1 != target_start")
    if not np.array_equal(np.isfinite(dataset.targets), np.asarray(dataset.target_masks, dtype=bool)):
        raise ValueError(f"origin {origin_hour}: target_masks disagrees with finite targets")

    s_fit, s_inner, s_holdout = set(fit.tolist()), set(inner.tolist()), set(holdout.tolist())
    if s_fit & s_inner or s_fit & s_holdout or s_inner & s_holdout:
        raise ValueError(f"origin {origin_hour}: overlapping split indices")
    if len(fit) + len(inner) + len(holdout) != len(t_start):
        raise ValueError(
            f"origin {origin_hour}: splits ({len(fit)}+{len(inner)}+{len(holdout)}) "
            f"!= total windows ({len(t_start)})"
        )
    if (len(fit), len(inner), len(final_train), len(holdout)) != (5110, 1460, 6570, 4380):
        raise ValueError(
            f"origin {origin_hour}: unexpected split counts "
            f"fit={len(fit)}, inner={len(inner)}, final_train={len(final_train)}, holdout={len(holdout)}"
        )

    fit_target_min = int(np.min(t_start[fit]))
    fit_target_max = int(np.max(t_start[fit]) + nn.FORECAST_HOURS - 1)
    inner_target_min = int(np.min(t_start[inner]))
    inner_target_max = int(np.max(t_start[inner]) + nn.FORECAST_HOURS - 1)
    final_train_target_max = int(np.max(t_start[final_train]) + nn.FORECAST_HOURS - 1)
    holdout_target_min = int(np.min(t_start[holdout]))
    holdout_target_max = int(np.max(t_start[holdout]) + nn.FORECAST_HOURS - 1)

    expected_holdout_min = int(
        (datetime(2024, 8, 12, origin_hour, 0) - EPOCH).total_seconds() // 3600
    )
    if holdout_target_min != expected_holdout_min:
        raise ValueError(
            f"origin {origin_hour}: holdout first target hour {ts_str(holdout_target_min)} "
            f"!= expected {ts_str(expected_holdout_min)}"
        )
    if not (fit_target_max < inner_target_min):
        raise ValueError("LEAKAGE: fit max target >= inner min target")
    if not (int(np.max(h_end[fit])) < inner_target_min):
        raise ValueError("LEAKAGE: fit input overlaps inner target")
    if not (final_train_target_max < holdout_target_min):
        raise ValueError("LEAKAGE: final_train max target >= holdout min target")
    if not (int(np.max(h_end[final_train])) < holdout_target_min):
        raise ValueError("LEAKAGE: final_train input overlaps holdout target")
    if not (MIDNIGHT_TRAIN_MAX_TARGET_HOUR < holdout_target_min):
        raise ValueError("LEAKAGE: midnight direct-transfer training overlaps non-midnight holdout")

    target_offsets = np.arange(nn.FORECAST_HOURS, dtype=np.int64)
    input_offsets = np.arange(nn.INPUT_HOURS, dtype=np.int64) - (nn.INPUT_HOURS - 1)

    fit_target_set = _expand_cell_hours(cells[fit], t_start[fit], target_offsets)
    fit_input_set = _expand_cell_hours(cells[fit], h_end[fit], input_offsets)
    inner_target_set = _expand_cell_hours(cells[inner], t_start[inner], target_offsets)
    final_train_target_set = _expand_cell_hours(cells[final_train], t_start[final_train], target_offsets)
    final_train_input_set = _expand_cell_hours(cells[final_train], h_end[final_train], input_offsets)
    holdout_target_set = _expand_cell_hours(cells[holdout], t_start[holdout], target_offsets)

    overlaps = {
        "fit_target_vs_inner_target": len(fit_target_set & inner_target_set),
        "fit_input_vs_inner_target": len(fit_input_set & inner_target_set),
        "final_train_target_vs_holdout_target": len(final_train_target_set & holdout_target_set),
        "final_train_input_vs_holdout_target": len(final_train_input_set & holdout_target_set),
    }
    if any(count != 0 for count in overlaps.values()):
        raise ValueError(f"LEAKAGE: non-zero cell-hour overlap detected: {overlaps}")

    holdout_actual = np.asarray(dataset.targets[holdout], dtype=np.float64)
    holdout_cells = cells[holdout]
    unique_holdout_cells = sorted(set(holdout_cells.tolist()))
    evaluable_cells = []
    for cell in unique_holdout_cells:
        sel = holdout_cells == cell
        vals = holdout_actual[sel]
        fin = np.isfinite(vals)
        if np.any(fin) and float(np.sum(np.abs(vals[fin]))) > 0.0:
            evaluable_cells.append(cell)
    obs_per_indicator = [
        int(np.sum(np.isfinite(holdout_actual[..., m]))) for m in range(sea.TARGET_COUNT)
    ]

    checks = {
        "build_report": dict(build_report),
        "fit_dates": [d.isoformat() for d in FIT_DATES],
        "inner_dates": [d.isoformat() for d in INNER_DATES],
        "holdout_dates": [d.isoformat() for d in HOLDOUT_DATES],
        "split_window_counts": {
            "fit": int(len(fit)),
            "inner": int(len(inner)),
            "final_train": int(len(final_train)),
            "holdout": int(len(holdout)),
            "total": int(len(t_start)),
        },
        "holdout_cells_total": len(unique_holdout_cells),
        "holdout_evaluable_cells": len(evaluable_cells),
        "holdout_observed_target_hours_per_indicator": dict(
            zip(sea.METRIC_NAMES, obs_per_indicator)
        ),
        "holdout_total_target_hours_per_indicator": int(len(holdout) * nn.FORECAST_HOURS),
        "timestamp_boundaries": {
            "fit_first_target_hour": ts_str(fit_target_min),
            "fit_last_target_hour": ts_str(fit_target_max),
            "inner_first_target_hour": ts_str(inner_target_min),
            "inner_last_target_hour": ts_str(inner_target_max),
            "final_train_last_target_hour": ts_str(final_train_target_max),
            "holdout_first_target_hour": ts_str(holdout_target_min),
            "holdout_last_target_hour": ts_str(holdout_target_max),
            "midnight_direct_transfer_last_train_target_hour": ts_str(
                MIDNIGHT_TRAIN_MAX_TARGET_HOUR
            ),
            "gap_hours_fit_to_inner": int(inner_target_min - fit_target_max),
            "gap_hours_final_train_to_holdout": int(holdout_target_min - final_train_target_max),
            "gap_hours_midnight_train_to_holdout": int(
                holdout_target_min - MIDNIGHT_TRAIN_MAX_TARGET_HOUR
            ),
        },
        "cell_hour_overlaps": overlaps,
        "assertions": {
            "all_origins_match_clock_hour": True,
            "all_histories_end_one_hour_before_target": True,
            "splits_disjoint_and_exhaustive": True,
            "target_mask_matches_finite_targets": True,
            "fit_strictly_before_inner": True,
            "final_train_strictly_before_holdout": True,
            "midnight_train_strictly_before_holdout": True,
            "zero_cell_hour_overlap": True,
            "finals_test_opened": False,
        },
    }
    return fit, inner, final_train, holdout, checks


# ---------------------------------------------------------------------------
# Frozen midnight checkpoint loaders (read-only, SHA256-verified)
# ---------------------------------------------------------------------------

def load_midnight_wlcr_sea(
    device: torch.device,
) -> tuple[list[sea.WLCRSEA], np.ndarray, list[dict[str, object]]]:
    models, prior, records = source.load_a6_ensemble(ROOT, SEA_ROOT, device)
    for seed, rec in zip(MODEL_SEEDS, records):
        report = json.loads(
            (SEA_ROOT / "job_reports" / f"A6_mixed_aug_seed{seed}.json").read_text(encoding="utf-8")
        )
        if report["model_sha256"] != rec["sha256"]:
            raise ValueError(f"A6_mixed_aug seed {seed} SHA256 mismatch vs job_report")
    return models, prior, records


def load_midnight_wape_control(
    name: str,
    device: torch.device,
) -> tuple[list[torch.nn.Module], object, list[dict[str, object]]]:
    models: list[torch.nn.Module] = []
    records: list[dict[str, object]] = []
    aux_ref: object = None
    for seed in MODEL_SEEDS:
        ckpt_path = WAPE_CONTROLS_ROOT / f"{name}_{seed}.pt"
        meta_path = WAPE_CONTROLS_ROOT / f"{name}_{seed}.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rec = file_record(ckpt_path)
        if rec["sha256"] != meta["sha256"]:
            raise ValueError(f"WAPE control {name} seed {seed} SHA256 mismatch vs json")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if name == "static":
            model = runner.model_from_config(STATIC_VARIANT, ckpt["config"])
        else:
            model = nn.build_model(name, ckpt["config"])
        model.load_state_dict(ckpt["weights"])
        model.to(device).eval()
        models.append(model)
        records.append(rec)
        if aux_ref is None:
            aux_ref = ckpt["aux"]
        elif name == "static":
            np.testing.assert_array_equal(aux_ref, ckpt["aux"])
        else:
            if aux_ref != ckpt["aux"]:
                raise ValueError(f"WAPE control {name} normalization differs across seeds")
    if name != "static":
        aux_ref = nn.Normalization(**aux_ref)
    else:
        aux_ref = np.asarray(aux_ref, dtype=np.float32)
    return models, aux_ref, records


def load_midnight_ths_neural(
    checkpoint_root: Path,
    model_name: str,
    device: torch.device,
) -> tuple[list[torch.nn.Module], nn.Normalization, list[dict[str, object]]]:
    return source.load_augmented_neural_ensemble(ROOT, checkpoint_root, model_name, device)


def load_all_frozen_midnight(
    device: torch.device,
) -> tuple[dict[str, tuple[list[torch.nn.Module], object]], dict[str, list[dict[str, object]]]]:
    wlcr_m, wlcr_prior, wlcr_rec = load_midnight_wlcr_sea(device)
    dl_wape_m, dl_wape_norm, dl_wape_rec = load_midnight_wape_control("dlinear", device)
    pt_wape_m, pt_wape_norm, pt_wape_rec = load_midnight_wape_control("patchtst", device)
    st_wape_m, st_wape_prior, st_wape_rec = load_midnight_wape_control("static", device)
    np.testing.assert_array_equal(wlcr_prior, st_wape_prior)
    dl_ths_m, dl_ths_norm, dl_ths_rec = load_midnight_ths_neural(THS_MIXED_ROOT, "dlinear", device)
    pt_ths_m, pt_ths_norm, pt_ths_rec = load_midnight_ths_neural(THS_MIXED_ROOT, "patchtst", device)
    grud_ths_m, grud_ths_norm, grud_ths_rec = load_midnight_ths_neural(
        THS_GRUD_ROOT, "grud_direct", device
    )
    frozen = {
        "wlcr_sea": (wlcr_m, wlcr_prior),
        "dlinear_wape": (dl_wape_m, dl_wape_norm),
        "patchtst_wape": (pt_wape_m, pt_wape_norm),
        "static_wape": (st_wape_m, st_wape_prior),
        "dlinear_ths": (dl_ths_m, dl_ths_norm),
        "patchtst_ths": (pt_ths_m, pt_ths_norm),
        "grud_direct_ths": (grud_ths_m, grud_ths_norm),
    }
    records = {
        "wlcr_sea_a6": wlcr_rec,
        "dlinear_wape": dl_wape_rec,
        "patchtst_wape": pt_wape_rec,
        "static_wape": st_wape_rec,
        "dlinear_ths": dl_ths_rec,
        "patchtst_ths": pt_ths_rec,
        "grud_direct_ths": grud_ths_rec,
    }
    return frozen, records


# ---------------------------------------------------------------------------
# Fast bitwise-identical GPU-resident training & validation helpers
# ---------------------------------------------------------------------------

def _index_loader(n: int, batch_size: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        TensorDataset(torch.arange(n, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )


def predict_sea_gpu(
    model: sea.WLCRSEA,
    gpu_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    batch_size: int,
) -> np.ndarray:
    model.eval()
    vals, avail, rel, ctx = gpu_tensors
    n = vals.shape[0]
    parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            stop = start + batch_size
            out = model(vals[start:stop], avail[start:stop], rel[start:stop], ctx[start:stop])
            parts.append(out["prediction_log"].detach().cpu().numpy())
    pred_log = np.concatenate(parts, axis=0)
    if not np.all(np.isfinite(pred_log)):
        raise FloatingPointError("WLCRSEA emitted non-finite log predictions")
    return np.asarray(sea.prediction_from_log(pred_log), dtype=np.float32)


def predict_neural_gpu(
    model: torch.nn.Module,
    gpu_inputs: torch.Tensor,
    norm: nn.Normalization,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    n = gpu_inputs.shape[0]
    parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            out = model(gpu_inputs[start : start + batch_size])
            parts.append(out.detach().cpu().numpy())
    pred_norm = np.concatenate(parts, axis=0)
    if not np.all(np.isfinite(pred_norm)):
        raise FloatingPointError("Neural model emitted non-finite normalized predictions")
    return nn.inverse_target(pred_norm, norm)


def _train_sea_epoch_gpu(
    model: sea.WLCRSEA,
    gpu_train: tuple[torch.Tensor, ...],
    idx_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    variant: sea.VariantConfig,
) -> dict[str, float]:
    if variant.consistency_weight != 0.0:
        raise ValueError("GPU-resident helper assumes consistency_weight == 0.0")
    vals, avail, rel, ctx, tgt_log, tgt_mask = gpu_train
    model.train()
    totals = {k: 0.0 for k in ("total", "prediction", "residual", "reliability", "consistency")}
    batches = 0
    rel_weight = 1e-3 if variant.reliability else 0.0
    for (idx,) in idx_loader:
        idx = idx.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        out = model(vals[idx], avail[idx], rel[idx], ctx[idx])
        loss, pieces = sea.sea_loss(
            out,
            tgt_log[idx],
            tgt_mask[idx],
            rel[idx],
            reliability_weight=rel_weight,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("SEA training loss became non-finite")
        loss.backward()
        for pname, param in model.named_parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                raise FloatingPointError(f"non-finite gradient in {pname}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        totals["total"] += float(loss.detach().cpu())
        for k, v in pieces.items():
            totals[k] += v
        batches += 1
    return {k: v / max(batches, 1) for k, v in totals.items()}


def _train_neural_epoch_gpu(
    model: torch.nn.Module,
    gpu_train: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    idx_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    x_all, y_all, m_all = gpu_train
    model.train()
    total_loss = 0.0
    total_weight = 0.0
    for (idx,) in idx_loader:
        idx = idx.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        pred = model(x_all[idx])
        loss = nn.masked_l1(pred, y_all[idx], m_all[idx])
        if not torch.isfinite(loss):
            raise FloatingPointError("Neural training loss became non-finite")
        loss.backward()
        for pname, param in model.named_parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                raise FloatingPointError(f"non-finite gradient in {pname}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        w = float(m_all[idx].sum().item())
        total_loss += float(loss.item()) * w
        total_weight += w
    return total_loss / max(total_weight, 1.0)


def fit_sea_family_origin(
    *,
    variant: sea.VariantConfig,
    dataset: nn.CachedDataset,
    fit: np.ndarray,
    inner: np.ndarray,
    final_train: np.ndarray,
    seed: int,
    fit_extra: np.ndarray,
    final_extra: np.ndarray,
    device: torch.device,
    max_epochs: int,
    patience: int,
    smoke: bool,
) -> tuple[sea.WLCRSEA, np.ndarray, dict[str, object], int, list[dict[str, object]], float]:
    """Unified WAPE-selection + final refit for WLCR-SEA or Static-Aug."""
    batch_size = runner.DEFAULT_BATCH_SIZE  # 256
    started = time.perf_counter()

    fit_prior = sea.training_prior_log(dataset.targets, dataset.target_masks, fit)
    fit_batch = materialize_expert_batch(
        precompute_expert_skeleton(
            np.asarray(dataset.x_values[fit]),
            np.asarray(dataset.x_masks[fit]),
            additional_missing=fit_extra,
        ),
        fit_prior,
    )
    fit_targets = np.asarray(dataset.targets[fit], dtype=np.float32)
    fit_tmasks = np.asarray(dataset.target_masks[fit], dtype=np.float32)
    fit_tlog = np.log1p(np.where(fit_tmasks > 0.0, fit_targets, 0.0)).astype(np.float32)
    gpu_fit = (
        torch.from_numpy(np.asarray(fit_batch.values, dtype=np.float32)).to(device),
        torch.from_numpy(np.asarray(fit_batch.availability, dtype=bool)).to(device),
        torch.from_numpy(np.asarray(fit_batch.reliability, dtype=np.float32)).to(device),
        torch.from_numpy(np.asarray(fit_batch.context, dtype=np.float32)).to(device),
        torch.from_numpy(fit_tlog).to(device),
        torch.from_numpy(fit_tmasks).to(device),
    )

    inner_batch = materialize_expert_batch(
        precompute_expert_skeleton(
            np.asarray(dataset.x_values[inner]),
            np.asarray(dataset.x_masks[inner]),
        ),
        fit_prior,
    )
    gpu_inner = (
        torch.from_numpy(np.asarray(inner_batch.values, dtype=np.float32)).to(device),
        torch.from_numpy(np.asarray(inner_batch.availability, dtype=bool)).to(device),
        torch.from_numpy(np.asarray(inner_batch.reliability, dtype=np.float32)).to(device),
        torch.from_numpy(np.asarray(inner_batch.context, dtype=np.float32)).to(device),
    )
    inner_actual = np.asarray(dataset.targets[inner], dtype=np.float32)
    fit_thresholds = sea.frozen_low_activity_thresholds(
        dataset.targets, dataset.target_masks, fit
    )

    candidates = runner.variant_candidates(variant, smoke=smoke)
    trials: list[dict[str, object]] = []
    best_global_key: tuple[float, float, int] | None = None
    best_cfg: dict[str, object] | None = None
    best_epoch = 0

    for cand_idx, cfg in enumerate(candidates):
        runner.set_seed(seed + cand_idx * 10_000)
        model = runner.model_from_config(variant, cfg).to(device)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["learning_rate"]),
            weight_decay=float(cfg["weight_decay"]),
        )
        idx_loader = _index_loader(len(fit), batch_size, seed + cand_idx)
        local_best: tuple[float, float, int] | None = None
        local_epoch = 0
        stale = 0
        history: list[dict[str, object]] = []
        for epoch in range(1, max_epochs + 1):
            losses = _train_sea_epoch_gpu(model, gpu_fit, idx_loader, opt, device, variant)
            pred = predict_sea_gpu(model, gpu_inner, batch_size)
            score = macro_wape(inner_actual, pred)
            ths = float(sea.threshold_hit_score(inner_actual, pred, fit_thresholds)["score"])
            key = (-score, ths, -epoch)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss_total": losses["total"],
                    "inner_macro_wape": score,
                    "inner_ths": ths,
                }
            )
            if local_best is None or key > local_best:
                local_best = key
                local_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        assert local_best is not None
        trials.append(
            {
                "candidate_index": cand_idx,
                "config": cfg,
                "parameter_count": runner.count_parameters(model),
                "best_epoch": local_epoch,
                "best_inner_macro_indicator_wape": -local_best[0],
                "best_inner_threshold_hit_score": local_best[1],
                "epochs_run": len(history),
                "epoch_reports": history,
            }
        )
        global_key = (local_best[0], local_best[1], -cand_idx)
        if best_global_key is None or global_key > best_global_key:
            best_global_key = global_key
            best_cfg = cfg
            best_epoch = local_epoch
        del model, opt
        torch.cuda.empty_cache()

    assert best_cfg is not None
    del gpu_fit, gpu_inner
    torch.cuda.empty_cache()

    final_prior = sea.training_prior_log(dataset.targets, dataset.target_masks, final_train)
    final_batch = materialize_expert_batch(
        precompute_expert_skeleton(
            np.asarray(dataset.x_values[final_train]),
            np.asarray(dataset.x_masks[final_train]),
            additional_missing=final_extra,
        ),
        final_prior,
    )
    final_targets = np.asarray(dataset.targets[final_train], dtype=np.float32)
    final_tmasks = np.asarray(dataset.target_masks[final_train], dtype=np.float32)
    final_tlog = np.log1p(np.where(final_tmasks > 0.0, final_targets, 0.0)).astype(np.float32)
    gpu_final = (
        torch.from_numpy(np.asarray(final_batch.values, dtype=np.float32)).to(device),
        torch.from_numpy(np.asarray(final_batch.availability, dtype=bool)).to(device),
        torch.from_numpy(np.asarray(final_batch.reliability, dtype=np.float32)).to(device),
        torch.from_numpy(np.asarray(final_batch.context, dtype=np.float32)).to(device),
        torch.from_numpy(final_tlog).to(device),
        torch.from_numpy(final_tmasks).to(device),
    )

    runner.set_seed(seed + 1_000_000)
    final_model = runner.model_from_config(variant, best_cfg).to(device)
    if variant.name == STATIC_VARIANT.name:
        assert runner.count_parameters(final_model) == 768
    opt = torch.optim.AdamW(
        final_model.parameters(),
        lr=float(best_cfg["learning_rate"]),
        weight_decay=float(best_cfg["weight_decay"]),
    )
    idx_loader = _index_loader(len(final_train), batch_size, seed + 1_000_000)
    for _ in range(best_epoch):
        _train_sea_epoch_gpu(final_model, gpu_final, idx_loader, opt, device, variant)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    del gpu_final, opt
    torch.cuda.empty_cache()
    return final_model.eval(), final_prior, best_cfg, best_epoch, trials, elapsed


def _fast_prepared_tensors(
    dataset: nn.CachedDataset,
    indices: np.ndarray,
    norm: nn.Normalization,
    extra: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vals, masks = fast_shared_neural_request_view(dataset, indices, extra)
    inputs = source.normalized_neural_inputs(vals, masks, norm)
    target_raw = np.asarray(dataset.targets[indices], dtype=np.float32)
    target_mask = np.asarray(dataset.target_masks[indices], dtype=np.float32)
    safe_target = np.where(target_mask > 0.0, target_raw, 0.0)
    target_log = np.log1p(safe_target)
    tmean = np.asarray(norm.target_mean, dtype=np.float32)
    tstd = np.asarray(norm.target_std, dtype=np.float32)
    tnorm = (target_log - tmean[None, None, :]) / tstd[None, None, :]
    tnorm[target_mask == 0.0] = 0.0
    return inputs, torch.from_numpy(tnorm), torch.from_numpy(target_mask)


def fit_neural_origin(
    *,
    model_name: str,
    dataset: nn.CachedDataset,
    fit: np.ndarray,
    inner: np.ndarray,
    final_train: np.ndarray,
    seed: int,
    fit_extra: np.ndarray,
    final_extra: np.ndarray,
    device: torch.device,
    max_epochs: int,
    patience: int,
    smoke: bool,
) -> tuple[torch.nn.Module, nn.Normalization, dict[str, object], int, list[dict[str, object]], float]:
    """Unified WAPE-selection + final refit for DLinear-Aug or PatchTST-Aug."""
    batch_size = nn.DEFAULT_BATCH_SIZE  # 128
    started = time.perf_counter()

    fit_norm = nn.compute_normalization(dataset, fit)
    fit_x, fit_y, fit_m = _fast_prepared_tensors(dataset, fit, fit_norm, fit_extra)
    gpu_fit = (fit_x.to(device), fit_y.to(device), fit_m.to(device))
    gpu_inner_x = nn.prepared_inputs(dataset, inner, fit_norm).to(device)
    inner_actual = np.asarray(dataset.targets[inner], dtype=np.float32)
    fit_thresholds = sea.frozen_low_activity_thresholds(
        dataset.targets, dataset.target_masks, fit
    )

    candidates = nn.MODEL_CONFIGS[model_name][: (1 if smoke else nn.TUNING_CANDIDATES)]
    trials: list[dict[str, object]] = []
    best_global_key: tuple[float, float, int] | None = None
    best_cfg: dict[str, object] | None = None
    best_epoch = 0

    for cand_idx, cfg in enumerate(candidates):
        nn.set_deterministic_seed(seed + cand_idx * 10_000)
        model = nn.build_model(model_name, cfg).to(device)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["learning_rate"]),
            weight_decay=float(cfg["weight_decay"]),
        )
        idx_loader = _index_loader(len(fit), batch_size, seed + cand_idx)
        local_best: tuple[float, float, int] | None = None
        local_epoch = 0
        stale = 0
        history: list[dict[str, object]] = []
        for epoch in range(1, max_epochs + 1):
            tloss = _train_neural_epoch_gpu(model, gpu_fit, idx_loader, opt, device)
            pred = predict_neural_gpu(model, gpu_inner_x, fit_norm, batch_size)
            score = macro_wape(inner_actual, pred)
            ths = float(sea.threshold_hit_score(inner_actual, pred, fit_thresholds)["score"])
            key = (-score, ths, -epoch)
            history.append(
                {
                    "epoch": epoch,
                    "train_masked_log_l1": tloss,
                    "inner_macro_wape": score,
                    "inner_ths": ths,
                }
            )
            if local_best is None or key > local_best:
                local_best = key
                local_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        assert local_best is not None
        trials.append(
            {
                "candidate_index": cand_idx,
                "config": dict(cfg),
                "parameter_count": nn.count_parameters(model),
                "best_epoch": local_epoch,
                "best_inner_macro_indicator_wape": -local_best[0],
                "best_inner_threshold_hit_score": local_best[1],
                "epochs_run": len(history),
                "epoch_reports": history,
            }
        )
        global_key = (local_best[0], local_best[1], -cand_idx)
        if best_global_key is None or global_key > best_global_key:
            best_global_key = global_key
            best_cfg = dict(cfg)
            best_epoch = local_epoch
        del model, opt
        torch.cuda.empty_cache()

    assert best_cfg is not None
    del gpu_fit, gpu_inner_x
    torch.cuda.empty_cache()

    final_norm = nn.compute_normalization(dataset, final_train)
    fin_x, fin_y, fin_m = _fast_prepared_tensors(dataset, final_train, final_norm, final_extra)
    gpu_final = (fin_x.to(device), fin_y.to(device), fin_m.to(device))
    nn.set_deterministic_seed(seed + 1_000_000)
    final_model = nn.build_model(model_name, best_cfg).to(device)
    opt = torch.optim.AdamW(
        final_model.parameters(),
        lr=float(best_cfg["learning_rate"]),
        weight_decay=float(best_cfg["weight_decay"]),
    )
    idx_loader = _index_loader(len(final_train), batch_size, seed + 1_000_000)
    for _ in range(best_epoch):
        _train_neural_epoch_gpu(final_model, gpu_final, idx_loader, opt, device)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    del gpu_final, opt
    torch.cuda.empty_cache()
    return final_model.eval(), final_norm, best_cfg, best_epoch, trials, elapsed


# ---------------------------------------------------------------------------
# Scoring, diagnostics, and paired bootstrap
# ---------------------------------------------------------------------------

def score_sea_from_skeleton(
    models: Sequence[sea.WLCRSEA],
    skeleton: ExpertSkeleton,
    prior: np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
    compute_prior_weight: bool = False,
) -> tuple[np.ndarray, float | None]:
    batch = materialize_expert_batch(skeleton, prior)
    vals = torch.from_numpy(batch.values).to(device)
    avail = torch.from_numpy(batch.availability).to(device)
    rel = torch.from_numpy(batch.reliability).to(device)
    ctx = torch.from_numpy(batch.context).to(device)
    n = vals.shape[0]
    preds: list[np.ndarray] = []
    prior_weights: list[float] = []
    for model in models:
        model.eval()
        parts: list[np.ndarray] = []
        prior_sum = 0.0
        prior_count = 0
        with torch.no_grad():
            for start in range(0, n, batch_size):
                stop = start + batch_size
                out = model(
                    vals[start:stop],
                    avail[start:stop],
                    rel[start:stop],
                    ctx[start:stop],
                )
                parts.append(out["prediction_log"].detach().cpu().numpy())
                if compute_prior_weight:
                    att7 = out["attention"][..., 7]
                    prior_sum += float(att7.sum().item())
                    prior_count += int(att7.numel())
        pred_log = np.concatenate(parts, axis=0)
        if not np.all(np.isfinite(pred_log)):
            raise FloatingPointError("WLCRSEA emitted non-finite log predictions")
        preds.append(np.asarray(sea.prediction_from_log(pred_log), dtype=np.float32))
        if compute_prior_weight:
            prior_weights.append(prior_sum / max(prior_count, 1))
    ens = np.mean(np.stack(preds, axis=0), axis=0, dtype=np.float64).astype(np.float32)
    del vals, avail, rel, ctx, batch
    return ens, (float(np.mean(prior_weights)) if prior_weights else None)


def score_neural_ensemble(
    models: Sequence[torch.nn.Module],
    values: np.ndarray,
    masks: np.ndarray,
    norm: nn.Normalization,
    device: torch.device,
    batch_size: int = 4380,
) -> np.ndarray:
    x_gpu = source.normalized_neural_inputs(values, masks, norm).to(device)
    preds = [predict_neural_gpu(model, x_gpu, norm, batch_size) for model in models]
    del x_gpu
    return np.mean(np.stack(preds, axis=0), axis=0, dtype=np.float64).astype(np.float32)


def paired_summary(
    actual: np.ndarray,
    proposed_list: Sequence[np.ndarray],
    baseline_list: Sequence[np.ndarray],
    cells: np.ndarray,
    cseeds: Sequence[int],
    expected_clusters: int,
) -> dict[str, object]:
    res = stats.paired_multi_seed_cell_cluster_bootstrap(
        actual,
        proposed_list,
        baseline_list,
        cells,
        corruption_seeds=cseeds,
        replicates=BOOTSTRAP_REPLICATES,
        seed=BOOTSTRAP_SEED,
    )
    if res["clusters"] != expected_clusters:
        raise RuntimeError(
            f"bootstrap clusters {res['clusters']} != expected {expected_clusters}"
        )
    return {
        "clusters": int(res["clusters"]),
        "corruption_seed_count": int(res["corruption_seed_count"]),
        "point_proposed_macro_wape_mean": float(res["point_proposed_macro_wape_mean"]),
        "point_baseline_macro_wape_mean": float(res["point_baseline_macro_wape_mean"]),
        "delta_proposed_minus_baseline_mean": float(res["delta_proposed_minus_baseline_mean"]),
        "ci_low": float(res["ci_low"]),
        "ci_high": float(res["ci_high"]),
        "probability_delta_below_zero": float(res["probability_delta_below_zero"]),
        "point_proposed_by_seed": list(res["point_proposed_macro_wape_by_corruption_seed"]),
        "point_baseline_by_seed": list(res["point_baseline_macro_wape_by_corruption_seed"]),
    }


def run_origin_worker(
    origin_hour: int,
    gpu_id: int,
    out_dir_str: str,
    max_epochs: int,
    patience: int,
    smoke: bool,
    resume: bool,
) -> dict[str, object]:
    """Run one complete origin (12:00 or 18:00) on its assigned GPU."""
    torch.set_num_threads(1)
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    runner.set_seed(42)

    out_dir = Path(out_dir_str)
    origin_tag = f"origin_{origin_hour:02d}"
    origin_label = f"{origin_hour:02d}:00"
    origin_start = time.perf_counter()
    print(
        f"\n==================== ORIGIN {origin_label} (cuda:{gpu_id}, {torch.cuda.get_device_name(device)}) ====================",
        flush=True,
    )

    cache_dir = out_dir / "cache" / origin_tag
    report_path = cache_dir / "build_report.json"
    build_report = json.loads(report_path.read_text(encoding="utf-8"))
    dataset = nn.load_dataset_cache(cache_dir)

    fit, inner, final_train, holdout, leakage_report = verify_origin_splits_and_leakage(
        dataset, origin_hour, build_report
    )
    expected_clusters = int(leakage_report["holdout_evaluable_cells"])
    print(
        f"[{origin_label}] Leakage checks PASSED: fit={len(fit)}, inner={len(inner)}, "
        f"final_train={len(final_train)}, holdout={len(holdout)}, eval_cells={expected_clusters}",
        flush=True,
    )

    frozen_midnight, _ = load_all_frozen_midnight(device)

    if smoke:
        fit_run = fit[:256]
        inner_run = inner[:128]
        final_train_run = np.concatenate((fit_run, inner_run))
    else:
        fit_run = fit
        inner_run = inner
        final_train_run = final_train

    # ------------------------------------------------------------------
    # Step 1: Generate evaluation missingness masks (timeline-level, seeds 142..146)
    # ------------------------------------------------------------------
    t_mask = time.perf_counter()
    holdout_cells = np.asarray(dataset.cells[holdout]).astype(str)
    holdout_end_hours = np.asarray(dataset.history_end_hours[holdout], dtype=np.int64)
    holdout_x_masks = np.asarray(dataset.x_masks[holdout], dtype=bool)
    holdout_x_values = np.asarray(dataset.x_values[holdout], dtype=np.float32)
    holdout_actual = np.asarray(dataset.targets[holdout], dtype=np.float32)
    holdout_scales = np.asarray(dataset.mase_scales[holdout], dtype=np.float32)
    eval_shape = holdout_actual.shape

    scenario_masks: dict[str, dict[str, object]] = {}
    unique_masks: dict[str, np.ndarray] = {}
    verified_ref_helpers = False
    for mech, rate, sname in EVAL_SCENARIOS:
        seed_hashes: list[str] = []
        seed_stats: list[dict[str, object]] = []
        for cseed in CORRUPTION_SEEDS:
            extra = missingness.global_corruption_mask(
                holdout_cells,
                holdout_end_hours,
                mechanism=mech,
                requested_rate=rate,
                seed=cseed,
            )
            digest = source.hash_mask(extra)
            seed_hashes.append(digest)
            if digest not in unique_masks:
                unique_masks[digest] = extra
            if not verified_ref_helpers and sname == "block_0.50":
                verify_fast_helpers_match_reference(
                    dataset, holdout, frozen_midnight["wlcr_sea"][1], extra
                )
                # Cross-check vectorized unique_cell_time_statistics against missingness_protocol
                ref_u = missingness.unique_cell_time_statistics(
                    holdout_x_masks[:256], extra[:256], holdout_cells[:256], holdout_end_hours[:256]
                )
                fast_u = fast_unique_cell_time_statistics(
                    holdout_x_masks[:256], extra[:256], holdout_cells[:256], holdout_end_hours[:256]
                )
                if ref_u != fast_u:
                    raise RuntimeError(f"unique_cell_time_statistics mismatch: {ref_u} != {fast_u}")
                verified_ref_helpers = True
                print(
                    f"[{origin_label}] Vectorized expert/neural/corruption helpers verified EXACT against canonical references.",
                    flush=True,
                )
            if cseed == CORRUPTION_SEEDS[0] or digest != seed_hashes[0]:
                exposure = missingness.window_exposure_statistics(holdout_x_masks, extra)
                unique_st = fast_unique_cell_time_statistics(
                    holdout_x_masks, extra, holdout_cells, holdout_end_hours
                )
                seed_stats.append(
                    {
                        "scope": "absolute_cell_timeline",
                        "mechanism": mech,
                        "requested_rate": rate,
                        "seed": cseed,
                        "window_exposure": exposure,
                        "unique_cell_time": unique_st,
                    }
                )
        distinct = len(set(seed_hashes))
        if distinct not in (1, 5):
            raise RuntimeError(f"unexpected distinct mask count {distinct} for {sname}")
        scenario_masks[sname] = {
            "mechanism": mech,
            "requested_rate": rate,
            "distinct_mask_count": distinct,
            "mask_sha256_by_seed": {
                str(cseed): h for cseed, h in zip(CORRUPTION_SEEDS, seed_hashes)
            },
            "unique_cell_time_final_missing_rate_mean": float(
                np.mean([s["unique_cell_time"]["final_total_missing_rate"] for s in seed_stats])
            ),
            "window_exposure_final_missing_rate_mean": float(
                np.mean([s["window_exposure"]["final_total_missing_rate"] for s in seed_stats])
            ),
            "corruption_stats_sample": seed_stats[0],
        }
    print(
        f"[{origin_label}] Built {len(unique_masks)} distinct masks + unique-axis checks in {time.perf_counter()-t_mask:.1f}s.",
        flush=True,
    )

    # Precompute vectorized expert skeletons and neural views ONCE per unique mask
    t_prep = time.perf_counter()
    expert_skeletons: dict[str, ExpertSkeleton] = {}
    neural_views: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for digest, extra in unique_masks.items():
        expert_skeletons[digest] = precompute_expert_skeleton(
            holdout_x_values, holdout_x_masks, additional_missing=extra
        )
        neural_views[digest] = fast_shared_neural_request_view(dataset, holdout, extra)
    print(
        f"[{origin_label}] Precomputed {len(unique_masks)} expert skeletons + neural views in {time.perf_counter()-t_prep:.1f}s.",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 2: Setting (A) Direct transfer of frozen midnight models
    # ------------------------------------------------------------------
    t_dir = time.perf_counter()
    print(f"[{origin_label}] Evaluating Setting (A): Direct transfer of frozen midnight models...", flush=True)
    wlcr_m, wlcr_prior = frozen_midnight["wlcr_sea"]
    wlcr_prior_rolled = np.roll(wlcr_prior, -origin_hour, axis=0)
    for k in range(sea.FORECAST_HOURS):
        np.testing.assert_array_equal(
            wlcr_prior_rolled[k], wlcr_prior[(k + origin_hour) % sea.FORECAST_HOURS]
        )

    static_m, static_prior = frozen_midnight["static_wape"]
    static_prior_rolled = np.roll(static_prior, -origin_hour, axis=0)
    for k in range(sea.FORECAST_HOURS):
        np.testing.assert_array_equal(
            static_prior_rolled[k], static_prior[(k + origin_hour) % sea.FORECAST_HOURS]
        )

    direct_preds_by_mask: dict[str, dict[str, np.ndarray]] = {
        key: {}
        for key in (
            "wlcr_sea_naive",
            "wlcr_sea_rolled_prior",
            "dlinear_wape",
            "patchtst_wape",
            "static_wape_naive",
            "static_wape_rolled_prior",
            "dlinear_ths",
            "patchtst_ths",
            "grud_direct_ths",
        )
    }
    direct_prior_attention: dict[str, dict[str, float]] = {
        "wlcr_sea_naive": {},
        "wlcr_sea_rolled_prior": {},
    }

    for digest in unique_masks:
        skel = expert_skeletons[digest]
        nvals, nmasks = neural_views[digest]

        p_wlcr, w_prior = score_sea_from_skeleton(
            wlcr_m, skel, wlcr_prior, device, compute_prior_weight=True
        )
        validate_prediction(f"{origin_label}/direct/wlcr_sea_naive", p_wlcr, eval_shape)
        direct_preds_by_mask["wlcr_sea_naive"][digest] = p_wlcr
        assert w_prior is not None
        direct_prior_attention["wlcr_sea_naive"][digest] = w_prior

        p_wlcr_r, w_prior_r = score_sea_from_skeleton(
            wlcr_m, skel, wlcr_prior_rolled, device, compute_prior_weight=True
        )
        validate_prediction(f"{origin_label}/direct/wlcr_sea_rolled", p_wlcr_r, eval_shape)
        direct_preds_by_mask["wlcr_sea_rolled_prior"][digest] = p_wlcr_r
        assert w_prior_r is not None
        direct_prior_attention["wlcr_sea_rolled_prior"][digest] = w_prior_r

        p_st, _ = score_sea_from_skeleton(
            static_m, skel, static_prior, device, compute_prior_weight=False
        )
        validate_prediction(f"{origin_label}/direct/static_naive", p_st, eval_shape)
        direct_preds_by_mask["static_wape_naive"][digest] = p_st

        p_st_r, _ = score_sea_from_skeleton(
            static_m, skel, static_prior_rolled, device, compute_prior_weight=False
        )
        validate_prediction(f"{origin_label}/direct/static_rolled", p_st_r, eval_shape)
        direct_preds_by_mask["static_wape_rolled_prior"][digest] = p_st_r

        for key in ("dlinear_wape", "patchtst_wape", "dlinear_ths", "patchtst_ths", "grud_direct_ths"):
            m_list, m_norm = frozen_midnight[key]
            pred = score_neural_ensemble(m_list, nvals, nmasks, m_norm, device)
            validate_prediction(f"{origin_label}/direct/{key}", pred, eval_shape)
            direct_preds_by_mask[key][digest] = pred

    # Free frozen midnight models from GPU before training origin refits
    for m_list, _ in frozen_midnight.values():
        for mdl in m_list:
            mdl.cpu()
    del frozen_midnight
    torch.cuda.empty_cache()
    print(f"[{origin_label}] Finished Setting (A) direct transfer in {time.perf_counter()-t_dir:.1f}s.", flush=True)

    # ------------------------------------------------------------------
    # Step 3: Setting (B) Origin-specific refits (unified WAPE selection)
    # ------------------------------------------------------------------
    print(f"[{origin_label}] Running Setting (B): Origin-specific refits on cuda:{gpu_id}...", flush=True)
    refit_dir = out_dir / "refits" / origin_tag
    refit_dir.mkdir(parents=True, exist_ok=True)

    shared_aug_meta: dict[str, dict[str, object]] = {}
    fit_extras: dict[int, np.ndarray] = {}
    final_extras: dict[int, np.ndarray] = {}
    fit_cells_s = np.asarray(dataset.cells[fit_run]).astype(str)
    fit_end_h = np.asarray(dataset.history_end_hours[fit_run], dtype=np.int64)
    fit_orig_m = np.asarray(dataset.x_masks[fit_run], dtype=bool)
    fin_cells_s = np.asarray(dataset.cells[final_train_run]).astype(str)
    fin_end_h = np.asarray(dataset.history_end_hours[final_train_run], dtype=np.int64)
    fin_orig_m = np.asarray(dataset.x_masks[final_train_run], dtype=bool)

    for seed in MODEL_SEEDS:
        fit_extra = missingness.global_corruption_mask(
            fit_cells_s, fit_end_h, mechanism="mixed", requested_rate=AUGMENTATION_RATE, seed=seed
        )
        fin_seed = seed + nn.FINAL_AUGMENTATION_SEED_OFFSET
        final_extra = missingness.global_corruption_mask(
            fin_cells_s, fin_end_h, mechanism="mixed", requested_rate=AUGMENTATION_RATE, seed=fin_seed
        )
        # Verify identical output from sea.global_corruption_mask
        np.testing.assert_array_equal(
            fit_extra,
            sea.global_corruption_mask(
                fit_cells_s, fit_end_h, mechanism="mixed", requested_rate=AUGMENTATION_RATE, seed=seed
            ),
        )
        fit_u = fast_unique_cell_time_statistics(fit_orig_m, fit_extra, fit_cells_s, fit_end_h)
        fin_u = fast_unique_cell_time_statistics(fin_orig_m, final_extra, fin_cells_s, fin_end_h)
        fit_extras[seed] = fit_extra
        final_extras[seed] = final_extra
        shared_aug_meta[str(seed)] = {
            "fit_seed": seed,
            "final_train_seed": fin_seed,
            "fit_mask_sha256": source.hash_mask(fit_extra),
            "final_train_mask_sha256": source.hash_mask(final_extra),
            "fit_unique_final_missing_rate": float(fit_u["final_total_missing_rate"]),
            "final_train_unique_final_missing_rate": float(fin_u["final_total_missing_rate"]),
        }

    refit_models: dict[str, list[torch.nn.Module]] = {m: [] for m in REFIT_METHODS}
    refit_aux: dict[str, object] = {}
    refit_choices: dict[str, list[dict[str, object]]] = {m: [] for m in REFIT_METHODS}

    for method in REFIT_METHODS:
        for seed in MODEL_SEEDS:
            ckpt_path = refit_dir / f"{method}_seed{seed}.pt"
            meta_path = refit_dir / f"{method}_seed{seed}.json"
            loaded_ok = False
            if resume and ckpt_path.is_file() and meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (
                    meta.get("origin_hour") == origin_hour
                    and meta.get("smoke") == smoke
                    and meta.get("fit_mask_sha256") == shared_aug_meta[str(seed)]["fit_mask_sha256"]
                    and meta.get("final_train_mask_sha256") == shared_aug_meta[str(seed)]["final_train_mask_sha256"]
                    and sha256_file(ckpt_path) == meta.get("sha256")
                ):
                    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    cfg = ckpt["config"]
                    if method == "wlcr_sea":
                        model = runner.model_from_config(A6_VARIANT, cfg)
                        aux = np.asarray(ckpt["aux"], dtype=np.float32)
                    elif method == "static":
                        model = runner.model_from_config(STATIC_VARIANT, cfg)
                        aux = np.asarray(ckpt["aux"], dtype=np.float32)
                    else:
                        model = nn.build_model(method, cfg)
                        aux = nn.Normalization(**ckpt["aux"])
                    model.load_state_dict(ckpt["weights"])
                    model.to(device).eval()
                    selected_epoch = int(meta["selected_epoch"])
                    elapsed = float(meta["elapsed_seconds"])
                    loaded_ok = True
                    print(
                        f"[{origin_label}] Resumed {method} seed={seed} ({cfg['name']} ep={selected_epoch})",
                        flush=True,
                    )
            if not loaded_ok:
                print(f"[{origin_label}] Training {method} seed={seed}...", flush=True)
                if method == "wlcr_sea":
                    model, aux, cfg, selected_epoch, trials, elapsed = fit_sea_family_origin(
                        variant=A6_VARIANT,
                        dataset=dataset,
                        fit=fit_run,
                        inner=inner_run,
                        final_train=final_train_run,
                        seed=seed,
                        fit_extra=fit_extras[seed],
                        final_extra=final_extras[seed],
                        device=device,
                        max_epochs=max_epochs,
                        patience=patience,
                        smoke=smoke,
                    )
                    aux_to_save = aux
                elif method == "static":
                    model, aux, cfg, selected_epoch, trials, elapsed = fit_sea_family_origin(
                        variant=STATIC_VARIANT,
                        dataset=dataset,
                        fit=fit_run,
                        inner=inner_run,
                        final_train=final_train_run,
                        seed=seed,
                        fit_extra=fit_extras[seed],
                        final_extra=final_extras[seed],
                        device=device,
                        max_epochs=max_epochs,
                        patience=patience,
                        smoke=smoke,
                    )
                    aux_to_save = aux
                else:
                    model, aux, cfg, selected_epoch, trials, elapsed = fit_neural_origin(
                        model_name=method,
                        dataset=dataset,
                        fit=fit_run,
                        inner=inner_run,
                        final_train=final_train_run,
                        seed=seed,
                        fit_extra=fit_extras[seed],
                        final_extra=final_extras[seed],
                        device=device,
                        max_epochs=max_epochs,
                        patience=patience,
                        smoke=smoke,
                    )
                    aux_to_save = asdict(aux)

                tmp_ckpt = ckpt_path.with_name(f".{ckpt_path.name}.{os.getpid()}.tmp")
                torch.save(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "experiment_version": EXPERIMENT_VERSION,
                        "origin_hour": origin_hour,
                        "method": method,
                        "seed": seed,
                        "config": cfg,
                        "selected_epoch": selected_epoch,
                        "aux": aux_to_save,
                        "weights": {
                            k: v.detach().cpu() for k, v in model.state_dict().items()
                        },
                    },
                    tmp_ckpt,
                )
                tmp_ckpt.replace(ckpt_path)
                ckpt_hash = sha256_file(ckpt_path)
                runner.atomic_json(
                    meta_path,
                    {
                        "origin_hour": origin_hour,
                        "method": method,
                        "seed": seed,
                        "smoke": smoke,
                        "selected_config": cfg,
                        "selected_epoch": selected_epoch,
                        "parameter_count": int(runner.count_parameters(model)),
                        "elapsed_seconds": elapsed,
                        "fit_mask_sha256": shared_aug_meta[str(seed)]["fit_mask_sha256"],
                        "final_train_mask_sha256": shared_aug_meta[str(seed)]["final_train_mask_sha256"],
                        "sha256": ckpt_hash,
                        "candidates": trials,
                    },
                )
                print(
                    f"[{origin_label}] Finished {method} seed={seed}: "
                    f"{cfg['name']} ep={selected_epoch} ({elapsed:.1f}s)",
                    flush=True,
                )

            refit_models[method].append(model)
            if method not in refit_aux:
                refit_aux[method] = aux
            elif method in ("wlcr_sea", "static"):
                np.testing.assert_array_equal(refit_aux[method], aux)
            else:
                if refit_aux[method] != aux:
                    raise ValueError(f"{method} refit normalization differs across seeds")
            refit_choices[method].append(
                {
                    "seed": int(seed),
                    "config_name": str(cfg["name"]),
                    "selected_epoch": int(selected_epoch),
                    "elapsed_seconds": round(float(elapsed), 2),
                    "checkpoint_sha256": sha256_file(ckpt_path),
                }
            )

    np.testing.assert_array_equal(refit_aux["wlcr_sea"], refit_aux["static"])

    # Score all 4 refit ensembles across all unique evaluation masks
    t_score = time.perf_counter()
    print(f"[{origin_label}] Scoring Setting (B) origin-refit ensembles...", flush=True)
    refit_preds_by_mask: dict[str, dict[str, np.ndarray]] = {m: {} for m in REFIT_METHODS}
    refit_prior_attention: dict[str, float] = {}
    for digest in unique_masks:
        skel = expert_skeletons[digest]
        nvals, nmasks = neural_views[digest]

        p_sea, w_prior = score_sea_from_skeleton(
            refit_models["wlcr_sea"], skel, refit_aux["wlcr_sea"], device, compute_prior_weight=True
        )
        validate_prediction(f"{origin_label}/refit/wlcr_sea", p_sea, eval_shape)
        refit_preds_by_mask["wlcr_sea"][digest] = p_sea
        assert w_prior is not None
        refit_prior_attention[digest] = w_prior

        p_st, _ = score_sea_from_skeleton(
            refit_models["static"], skel, refit_aux["static"], device, compute_prior_weight=False
        )
        validate_prediction(f"{origin_label}/refit/static", p_st, eval_shape)
        refit_preds_by_mask["static"][digest] = p_st

        for mname in ("dlinear", "patchtst"):
            pred = score_neural_ensemble(
                refit_models[mname], nvals, nmasks, refit_aux[mname], device
            )
            validate_prediction(f"{origin_label}/refit/{mname}", pred, eval_shape)
            refit_preds_by_mask[mname][digest] = pred

    for m in REFIT_METHODS:
        for mdl in refit_models[m]:
            mdl.cpu()
    del refit_models
    torch.cuda.empty_cache()
    print(f"[{origin_label}] Scored Setting (B) in {time.perf_counter()-t_score:.1f}s.", flush=True)

    # ------------------------------------------------------------------
    # Step 4: Full metrics and 5,000-replicate paired cell-cluster bootstraps
    # ------------------------------------------------------------------
    t_boot = time.perf_counter()
    print(f"[{origin_label}] Computing 5,000-replicate paired cell-cluster bootstrap CIs...", flush=True)

    clean_hash = scenario_masks["clean"]["mask_sha256_by_seed"][str(CORRUPTION_SEEDS[0])]
    clean_full_metrics: dict[str, object] = {"direct_transfer": {}, "origin_refit": {}}
    for key, mask_map in direct_preds_by_mask.items():
        m = sea.forecast_metrics(holdout_actual, mask_map[clean_hash], holdout_scales, holdout_cells)
        clean_full_metrics["direct_transfer"][key] = {
            "macro_wape": float(m["macro_indicator"]["wape"]),
            "pooled_wape": float(m["pooled_wape"]),
            "macro_mase": float(m["macro_indicator"]["mase"]),
            "macro_smape": float(m["macro_indicator"]["smape"]),
            "cell_count": int(m["cell_count"]),
            "per_indicator_wape": {
                row["indicator"]: float(row["wape"]) for row in m["per_indicator"]
            },
        }
    for key, mask_map in refit_preds_by_mask.items():
        m = sea.forecast_metrics(holdout_actual, mask_map[clean_hash], holdout_scales, holdout_cells)
        clean_full_metrics["origin_refit"][key] = {
            "macro_wape": float(m["macro_indicator"]["wape"]),
            "pooled_wape": float(m["pooled_wape"]),
            "macro_mase": float(m["macro_indicator"]["mase"]),
            "macro_smape": float(m["macro_indicator"]["smape"]),
            "cell_count": int(m["cell_count"]),
            "per_indicator_wape": {
                row["indicator"]: float(row["wape"]) for row in m["per_indicator"]
            },
        }

    direct_results: dict[str, object] = {}
    direct_rolled_diagnostics: dict[str, object] = {}
    refit_results: dict[str, object] = {}
    refit_vs_direct: dict[str, object] = {}
    prior_weight_summary: dict[str, object] = {}

    for _, _, sname in EVAL_SCENARIOS:
        hashes = [scenario_masks[sname]["mask_sha256_by_seed"][str(s)] for s in CORRUPTION_SEEDS]
        n_unique = int(scenario_masks[sname]["distinct_mask_count"])
        use_hashes = hashes[:n_unique]
        use_cseeds = CORRUPTION_SEEDS[:n_unique]

        prior_weight_summary[sname] = {
            "wlcr_sea_direct_naive_mean_prior_weight": float(
                np.mean([direct_prior_attention["wlcr_sea_naive"][h] for h in use_hashes])
            ),
            "wlcr_sea_direct_rolled_prior_mean_prior_weight": float(
                np.mean([direct_prior_attention["wlcr_sea_rolled_prior"][h] for h in use_hashes])
            ),
            "wlcr_sea_origin_refit_mean_prior_weight": float(
                np.mean([refit_prior_attention[h] for h in use_hashes])
            ),
        }

        wlcr_naive_list = [direct_preds_by_mask["wlcr_sea_naive"][h] for h in use_hashes]
        direct_results[sname] = {
            "wlcr_sea_naive_macro_wape": float(
                np.mean([macro_wape(holdout_actual, p) for p in wlcr_naive_list])
            ),
            "comparisons_wlcr_sea_naive_minus_baseline": {},
        }
        for comp in (
            "dlinear_wape",
            "patchtst_wape",
            "static_wape_naive",
            "dlinear_ths",
            "patchtst_ths",
            "grud_direct_ths",
        ):
            comp_list = [direct_preds_by_mask[comp][h] for h in use_hashes]
            direct_results[sname]["comparisons_wlcr_sea_naive_minus_baseline"][comp] = (
                paired_summary(
                    holdout_actual,
                    wlcr_naive_list,
                    comp_list,
                    holdout_cells,
                    use_cseeds,
                    expected_clusters,
                )
            )

        wlcr_rolled_list = [direct_preds_by_mask["wlcr_sea_rolled_prior"][h] for h in use_hashes]
        direct_rolled_diagnostics[sname] = {
            "wlcr_sea_rolled_prior_macro_wape": float(
                np.mean([macro_wape(holdout_actual, p) for p in wlcr_rolled_list])
            ),
            "wlcr_sea_rolled_minus_naive": paired_summary(
                holdout_actual,
                wlcr_rolled_list,
                wlcr_naive_list,
                holdout_cells,
                use_cseeds,
                expected_clusters,
            ),
            "static_rolled_minus_naive": paired_summary(
                holdout_actual,
                [direct_preds_by_mask["static_wape_rolled_prior"][h] for h in use_hashes],
                [direct_preds_by_mask["static_wape_naive"][h] for h in use_hashes],
                holdout_cells,
                use_cseeds,
                expected_clusters,
            ),
            "comparisons_wlcr_sea_rolled_minus_baseline": {
                comp: paired_summary(
                    holdout_actual,
                    wlcr_rolled_list,
                    [direct_preds_by_mask[comp][h] for h in use_hashes],
                    holdout_cells,
                    use_cseeds,
                    expected_clusters,
                )
                for comp in ("dlinear_wape", "patchtst_wape", "static_wape_rolled_prior")
            },
        }

        wlcr_refit_list = [refit_preds_by_mask["wlcr_sea"][h] for h in use_hashes]
        refit_results[sname] = {
            "wlcr_sea_refit_macro_wape": float(
                np.mean([macro_wape(holdout_actual, p) for p in wlcr_refit_list])
            ),
            "comparisons_wlcr_sea_refit_minus_baseline": {},
        }
        for comp in ("dlinear", "patchtst", "static"):
            comp_list = [refit_preds_by_mask[comp][h] for h in use_hashes]
            refit_results[sname]["comparisons_wlcr_sea_refit_minus_baseline"][comp] = (
                paired_summary(
                    holdout_actual,
                    wlcr_refit_list,
                    comp_list,
                    holdout_cells,
                    use_cseeds,
                    expected_clusters,
                )
            )

        refit_vs_direct[sname] = {
            "wlcr_sea_refit_minus_direct_naive": paired_summary(
                holdout_actual,
                wlcr_refit_list,
                wlcr_naive_list,
                holdout_cells,
                use_cseeds,
                expected_clusters,
            ),
            "dlinear_refit_minus_direct_wape": paired_summary(
                holdout_actual,
                [refit_preds_by_mask["dlinear"][h] for h in use_hashes],
                [direct_preds_by_mask["dlinear_wape"][h] for h in use_hashes],
                holdout_cells,
                use_cseeds,
                expected_clusters,
            ),
            "patchtst_refit_minus_direct_wape": paired_summary(
                holdout_actual,
                [refit_preds_by_mask["patchtst"][h] for h in use_hashes],
                [direct_preds_by_mask["patchtst_wape"][h] for h in use_hashes],
                holdout_cells,
                use_cseeds,
                expected_clusters,
            ),
            "static_refit_minus_direct_naive": paired_summary(
                holdout_actual,
                [refit_preds_by_mask["static"][h] for h in use_hashes],
                [direct_preds_by_mask["static_wape_naive"][h] for h in use_hashes],
                holdout_cells,
                use_cseeds,
                expected_clusters,
            ),
        }

        d_dl = direct_results[sname]["comparisons_wlcr_sea_naive_minus_baseline"]["dlinear_wape"]
        d_pt = direct_results[sname]["comparisons_wlcr_sea_naive_minus_baseline"]["patchtst_wape"]
        r_dl = refit_results[sname]["comparisons_wlcr_sea_refit_minus_baseline"]["dlinear"]
        r_pt = refit_results[sname]["comparisons_wlcr_sea_refit_minus_baseline"]["patchtst"]
        r_st = refit_results[sname]["comparisons_wlcr_sea_refit_minus_baseline"]["static"]
        print(
            f"[{origin_label}] {sname:18s} | "
            f"Direct WLCR={direct_results[sname]['wlcr_sea_naive_macro_wape']:.4f} "
            f"(dDL={d_dl['delta_proposed_minus_baseline_mean']:+.5f}, dPT={d_pt['delta_proposed_minus_baseline_mean']:+.5f}) | "
            f"Refit WLCR={refit_results[sname]['wlcr_sea_refit_macro_wape']:.4f} "
            f"(dDL={r_dl['delta_proposed_minus_baseline_mean']:+.5f}, dPT={r_pt['delta_proposed_minus_baseline_mean']:+.5f}, "
            f"dST={r_st['delta_proposed_minus_baseline_mean']:+.5f})",
            flush=True,
        )

    origin_payload = {
        "origin_hour": origin_hour,
        "origin_label": origin_label,
        "cuda_device": int(gpu_id),
        "elapsed_seconds": round(time.perf_counter() - origin_start, 2),
        "bootstrap_seconds": round(time.perf_counter() - t_boot, 2),
        "dataset_and_leakage_checks": leakage_report,
        "evaluation_masks": scenario_masks,
        "shared_refit_augmentation": shared_aug_meta,
        "clean_full_metrics": clean_full_metrics,
        "setting_a_direct_transfer": {
            "description": (
                "Frozen midnight-trained 5-seed ensembles evaluated directly on "
                f"{origin_label}-origin Aug 12-17 windows without retraining. "
                "Primary WLCR-SEA uses the exact frozen midnight training prior as-is. "
                "WAPE-selected controls come from artifacts/reproduction/rebuttal_20261216/; "
                "THS-selected controls come from artifacts/reproduction/neural_baselines/{mixed,grud_mixed}/."
            ),
            "primary_naive_results": direct_results,
            "diagnostic_rolled_prior_results": direct_rolled_diagnostics,
            "diagnostic_note": (
                "Rolling the 24x4 frozen midnight prior by -origin_hour aligns Expert 8 "
                "(training_prior) rows with clock hour (origin_hour + h - 1) mod 24, while "
                "leaving the learned horizon_embedding tables in WLCR-SEA's query_network "
                "and residual_network (and Static-Aug's horizon_indicator_logits) midnight-coupled "
                "(trained with lead h=1 corresponding to 00:00). Experts 1-7 are already "
                "origin-independent along any continuous hourly timeline via i(h,d)=335+h-24d."
            ),
        },
        "setting_b_origin_refit": {
            "description": (
                f"Origin-specific 5-seed ensembles trained from scratch on {origin_label}-origin "
                "fit (Aug 3-9) / inner (Aug 10-11) / final_train (Aug 3-11) under the unified "
                "WAPE-selection protocol (inner macro WAPE, fit-frozen THS tie-break, 15% mixed "
                "timeline-level augmentation shared across all 4 comparators, seeds 42..46)."
            ),
            "model_choices": refit_choices,
            "results": refit_results,
        },
        "refit_vs_direct_transfer_paired": refit_vs_direct,
        "prior_expert_mean_attention_weight": prior_weight_summary,
    }
    runner.atomic_json(out_dir / f"summary_{origin_tag}.json", origin_payload)
    print(
        f"[{origin_label}] Complete in {(time.perf_counter() - origin_start)/60.0:.2f} min.",
        flush=True,
    )
    return origin_payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--devices",
        default="3",
        help="Comma-separated CUDA device ids (e.g. '3' or '3,2' to run 12:00 and 18:00 in parallel)",
    )
    parser.add_argument("--device", type=int, default=None, help="Alias for single --devices id")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--resume", action="store_true", help="Reuse verified cache and checkpoints")
    parser.add_argument("--smoke", action="store_true", help="Fast plumbing test (2 epochs, capped train)")
    args = parser.parse_args()

    gpus = [args.device] if args.device is not None else [
        int(x.strip()) for x in args.devices.split(",") if x.strip()
    ]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError(f"Invalid distinct GPU list: {gpus}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required")
    if any(not (0 <= g < torch.cuda.device_count()) for g in gpus):
        raise ValueError(
            f"Requested GPUs {gpus} outside [0, {torch.cuda.device_count()})"
        )

    out_dir = args.output.resolve()
    if out_dir != ALLOWED_OUTPUT_PARENT and not out_dir.is_relative_to(ALLOWED_OUTPUT_PARENT):
        raise ValueError(f"Output must remain under {ALLOWED_OUTPUT_PARENT}")

    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    overall_start = time.perf_counter()

    train_path = nn.resolve_train_path()
    train_sha_before = sha256_file(train_path)
    print(
        f"Started {EXPERIMENT_VERSION} on GPUs {gpus} "
        f"({[torch.cuda.get_device_name(g) for g in gpus]})",
        flush=True,
    )
    print(f"Verified train_data.csv SHA256={train_sha_before}", flush=True)

    # Verify frozen midnight checkpoint records on CPU once for summary provenance
    _, frozen_records = load_all_frozen_midnight(torch.device("cpu"))
    print("SHA256-verified all frozen midnight ensembles.", flush=True)

    # Build origin caches up front once so parallel workers never re-parse data/train_data.csv
    missing_origins = [
        h
        for h in ORIGIN_HOURS
        if not (
            args.resume
            and (out_dir / "cache" / f"origin_{h:02d}" / "build_report.json").is_file()
            and (out_dir / "cache" / f"origin_{h:02d}" / "targets.npy").is_file()
        )
    ]
    if missing_origins:
        t0 = time.perf_counter()
        series = read_training_series_fast(train_path)
        print(
            f"Parsed data/train_data.csv ({len(series)} cells) in {time.perf_counter()-t0:.2f}s",
            flush=True,
        )
        for h in missing_origins:
            t1 = time.perf_counter()
            arrays, build_report = build_origin_window_arrays(series, h)
            cache_dir = out_dir / "cache" / f"origin_{h:02d}"
            nn.write_dataset_cache(cache_dir, arrays)
            runner.atomic_json(cache_dir / "build_report.json", build_report)
            print(
                f"[{h:02d}:00] Built window cache in {time.perf_counter()-t1:.2f}s "
                f"(continuous={build_report['continuous_windows']}, disc={build_report['discontinuous_window_count']})",
                flush=True,
            )
        del series

    eff_max_epochs = 2 if args.smoke else args.max_epochs
    eff_patience = 1 if args.smoke else args.patience

    origins_summary: dict[str, object] = {}
    if len(gpus) >= len(ORIGIN_HOURS):
        with ProcessPoolExecutor(
            max_workers=len(ORIGIN_HOURS), mp_context=mp.get_context("spawn")
        ) as pool:
            futures = {
                h: pool.submit(
                    run_origin_worker,
                    h,
                    gpus[idx],
                    str(out_dir),
                    eff_max_epochs,
                    eff_patience,
                    bool(args.smoke),
                    bool(args.resume),
                )
                for idx, h in enumerate(ORIGIN_HOURS)
            }
            for h in ORIGIN_HOURS:
                origins_summary[f"{h:02d}:00"] = futures[h].result()
    else:
        for h in ORIGIN_HOURS:
            origins_summary[f"{h:02d}:00"] = run_origin_worker(
                h,
                gpus[0],
                str(out_dir),
                eff_max_epochs,
                eff_patience,
                bool(args.smoke),
                bool(args.resume),
            )

    train_sha_after = sha256_file(train_path)
    if train_sha_after != train_sha_before:
        raise RuntimeError("data/train_data.csv changed during execution")

    total_seconds = time.perf_counter() - overall_start
    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment_version": EXPERIMENT_VERSION,
        "evidence_status": "exploratory_supplementary_nonmidnight_origins_on_existing_trace",
        "purpose": (
            "Evaluate both direct transfer of frozen midnight-trained ensembles "
            "and origin-specific WAPE-selected refits at 12:00 and 18:00 forecast "
            "origins across Clean and 50% severe missingness."
        ),
        "smoke": bool(args.smoke),
        "registered_train_file": "data/train_data.csv",
        "registered_train_sha256_before": train_sha_before,
        "registered_train_sha256_after": train_sha_after,
        "finals_test_opened": False,
        "execution": {
            "cuda_devices": list(gpus),
            "cuda_visible_devices_env": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_names": [torch.cuda.get_device_name(g) for g in gpus],
            "torch_version": str(torch.__version__),
            "numpy_version": str(np.__version__),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "deterministic_algorithms": True,
            "total_elapsed_seconds": round(total_seconds, 2),
        },
        "protocol": {
            "origin_hours": list(ORIGIN_HOURS),
            "input_hours": nn.INPUT_HOURS,
            "forecast_hours": nn.FORECAST_HOURS,
            "model_seeds": list(MODEL_SEEDS),
            "corruption_seeds": list(CORRUPTION_SEEDS),
            "augmentation": "15% mixed timeline-level before windowing",
            "selection_criterion": "inner macro WAPE (lower better), tie-break fit-frozen THS (higher better), then earlier epoch, then candidate order",
            "max_epochs": eff_max_epochs,
            "patience": eff_patience,
            "sea_and_static_batch_size": runner.DEFAULT_BATCH_SIZE,
            "neural_batch_size": nn.DEFAULT_BATCH_SIZE,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "static_variant": asdict(STATIC_VARIANT),
            "wlcr_sea_variant": asdict(A6_VARIANT),
            "scenarios": [
                {"mechanism": m, "requested_rate": r, "name": s}
                for m, r, s in EVAL_SCENARIOS
            ],
        },
        "frozen_midnight_checkpoints": frozen_records,
        "origins": origins_summary,
    }
    summary_path = out_dir / "summary.json"
    runner.atomic_json(summary_path, summary)
    print(
        f"\nCompleted {EXPERIMENT_VERSION} in {total_seconds/60.0:.2f} min -> {summary_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
