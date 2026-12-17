from __future__ import annotations

"""Cell-disjoint 50% severe-missingness supplementary experiment.

Extends the existing five-fold cell-disjoint audit (seed 42, augmentation seed 100042, fold-excluded
priors, normalizations, and weights; zero cell overlap across all 5,110
August 12-18 evaluation windows) from clean inputs to all four 50% severe
missingness conditions: block_0.50, timeline_tail_0.50, asynchronous_0.50,
and mcar_0.50.

Protocol & provenance:
- Reuses and SHA256-verifies the archived five-fold checkpoints under
  artifacts/reproduction/cell_disjoint_protocol_matched/worker/ for the
  original temporally selected seed-42 models (WLCR-SEA, DLinear-Aug,
  PatchTST-Aug), verifying exact clean-input replay against
  paper/rq4_evidence.tex (0.1967, 0.1945, 0.2171) before severe-loss scoring.
- Cleanly refits five-fold cell-disjoint models (seed 42, 15% mixed
  augmentation seed 100042, identical fold training views and fold-excluded
  priors/normalizations) for the WAPE-selected seed-42 controls from
  artifacts/reproduction/rebuttal_20261216/:
  * Static-Aug (static_step_indicator_aug, 768 params, epoch 87)
  * DLinear-Aug (WAPE-selected seed-42 config dlinear_k25_lr1e3, epoch 50)
  * PatchTST-Aug (WAPE-selected seed-42 config patchtst_d32_l1, epoch 64)
- Also scores the zero-parameter fold-excluded baselines
  (fixed_seasonal_mixture, same_hour_median_7d) for completeness.
- Evaluates stitched five-fold held-out-cell predictions under exact archived
  masks (corruption seeds 142..146, SHA256-verified against protocol/manifests)
  and computes 5,000-replicate paired cell-cluster bootstrap intervals
  (727 evaluable cell clusters, bootstrap seed 42).
- Never modifies any pre-existing artifacts and never opens finals test data.

Usage:
  PYTHONPATH=. python3 -B experiments/evaluate_rebuttal_cell_disjoint_loss.py \
    --device 2 \
    --output artifacts/reproduction/rebuttal_20261216_cell_disjoint_loss
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping, Sequence


def _configure_cuda_visibility(argv: Sequence[str]) -> tuple[int, int]:
    """Pin CUDA_VISIBLE_DEVICES before importing torch so only one GPU is touched."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--device", type=int, default=2)
    known, _ = pre.parse_known_args(argv)
    physical_device = int(known.device)
    if physical_device < 0:
        raise ValueError(f"--device must be non-negative, got {physical_device}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or not visible.strip():
        os.environ["CUDA_VISIBLE_DEVICES"] = str(physical_device)
        return physical_device, 0
    visible_items = [item.strip() for item in visible.split(",") if item.strip()]
    if len(visible_items) == 1 and visible_items[0] == str(physical_device):
        return physical_device, 0
    if str(physical_device) in visible_items:
        return physical_device, visible_items.index(str(physical_device))
    if physical_device < len(visible_items):
        return int(visible_items[physical_device]), physical_device
    raise ValueError(
        f"requested --device {physical_device} is not compatible with "
        f"CUDA_VISIBLE_DEVICES={visible!r}"
    )


os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

if __name__ == "__main__":
    _PHYSICAL_GPU, _LOCAL_CUDA_INDEX = _configure_cuda_visibility(sys.argv[1:])
else:
    _PHYSICAL_GPU, _LOCAL_CUDA_INDEX = 2, 0

import numpy as np
import torch

from experiments import analyze_missingness_robustness as source
from experiments import cache_downstream_predictions as cache
from experiments import estimate_paired_robustness as stats
from experiments import evaluate_cell_disjoint_generalization as cd
from experiments import missingness_protocol as missingness
from experiments import train_neural_baselines as neural
from experiments import train_wlcr_sea as runner
from experiments import wlcr_sea_model as sea


SCHEMA_VERSION = 1
FOLDS = cd.FOLDS
MODEL_SEED = cd.MODEL_SEED
BOOTSTRAP_SEED = cd.BOOTSTRAP_SEED
BOOTSTRAP_REPLICATES = 5000
AUGMENTATION_RATE = cd.AUGMENTATION_RATE
FINAL_AUGMENTATION_SEED = cd.FINAL_AUGMENTATION_SEED
WLCR_BATCH_SIZE = cd.DEFAULT_WLCR_BATCH_SIZE
NEURAL_BATCH_SIZE = cd.DEFAULT_NEURAL_BATCH_SIZE

CELL_DISJOINT_SOURCE = cache.ROOT / "artifacts/reproduction/cell_disjoint_protocol_matched"
REBUTTAL_CONTROLS_SOURCE = cache.ROOT / "artifacts/reproduction/rebuttal_20261216"
DEFAULT_OUTPUT = cache.ROOT / "artifacts/reproduction/rebuttal_20261216_cell_disjoint_loss"

STATIC_VARIANT = replace(
    sea.VARIANTS["A0_horizon_indicator"],
    name="static_step_indicator_aug",
    augmentation="mixed",
)

SCENARIOS: tuple[tuple[str, str, float], ...] = (
    ("clean", "mcar", 0.0),
    ("block_0.50", "block", 0.50),
    ("timeline_tail_0.50", "recent_tail", 0.50),
    ("asynchronous_0.50", "asynchronous", 0.50),
    ("mcar_0.50", "mcar", 0.50),
)

AUGMENTATION_SIGNATURE_FIELDS = (
    "mechanism",
    "requested_rate",
    "seed",
    "scope",
    "newly_removed_rate",
    "final_total_missing_rate",
    "unique_cell_time",
    "window_exposure",
)

PAPER_RQ4_EXPECTED_ROUNDED = {
    "wlcr_sea": 0.1967,
    "dlinear_aug_temporal": 0.1945,
    "patchtst_aug_temporal": 0.2171,
    "same_hour_median_7d": 0.2096,
    "fixed_seasonal_mixture": 0.2368,
}

ARCHIVED_UNSEEN_NAMES = {
    "wlcr_sea": "wlcr_sea",
    "dlinear_aug_temporal": "dlinear_aug",
    "patchtst_aug_temporal": "patchtst_aug",
    "same_hour_median_7d": "same_hour_median_7d",
    "fixed_seasonal_mixture": "fixed_seasonal_mixture",
}

COMPARATORS: tuple[str, ...] = (
    "dlinear_aug_temporal",
    "patchtst_aug_temporal",
    "dlinear_aug_wape",
    "patchtst_aug_wape",
    "static_aug",
    "same_hour_median_7d",
    "fixed_seasonal_mixture",
)

ALL_MODELS: tuple[str, ...] = ("wlcr_sea", *COMPARATORS)


def _log(event: str, **fields: Any) -> None:
    payload = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": event, **fields}
    print(json.dumps(payload, sort_keys=True), flush=True)


def _load_manifest_map(manifest_path: Path) -> dict[str, dict[str, Any]]:
    entries = cache.read_json(manifest_path)
    if not isinstance(entries, list):
        raise TypeError(f"unexpected manifest format at {manifest_path}")
    return {str(item["path"]): dict(item) for item in entries}


def _verify_manifest_file(root: Path, manifest_map: Mapping[str, Mapping[str, Any]], rel_path: str) -> dict[str, Any]:
    if rel_path not in manifest_map:
        raise KeyError(f"{rel_path} missing from manifest under {root}")
    expected = manifest_map[rel_path]
    path = (root / rel_path).resolve(strict=True)
    if not path.is_relative_to(root.resolve(strict=True)):
        raise ValueError(f"path escapes source root: {path}")
    actual_size = int(path.stat().st_size)
    actual_sha = runner.sha256_file(path)
    if actual_size != int(expected["size_bytes"]) or actual_sha != str(expected["sha256"]):
        raise ValueError(
            f"manifest verification failed for {path}: "
            f"size {actual_size} vs {expected['size_bytes']}, sha {actual_sha} vs {expected['sha256']}"
        )
    return {
        "path": str(path.relative_to(cache.ROOT)),
        "size_bytes": actual_size,
        "sha256": actual_sha,
    }


def _augmentation_signature(report: Mapping[str, Any]) -> dict[str, Any]:
    return {field: report[field] for field in AUGMENTATION_SIGNATURE_FIELDS}


def _validate_prediction_array(label: str, prediction: np.ndarray, expected_shape: tuple[int, ...]) -> None:
    arr = np.asarray(prediction)
    if arr.shape != expected_shape or arr.dtype != np.float32:
        raise ValueError(f"{label}: expected float32 {expected_shape}, got {arr.dtype} {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label}: prediction contains NaN or Inf")
    if np.any(arr <= 0.0):
        raise ValueError(f"{label}: prediction contains non-positive values")


def _per_indicator_wape(actual: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    y = np.asarray(actual, dtype=np.float64)
    p = np.asarray(prediction, dtype=np.float64)
    out: dict[str, float] = {}
    for q, name in enumerate(sea.METRIC_NAMES):
        valid = np.isfinite(y[..., q]) & np.isfinite(p[..., q])
        yy = y[..., q][valid]
        pp = p[..., q][valid]
        denom = float(np.sum(np.abs(yy)))
        if denom <= 0.0:
            raise ValueError(f"zero WAPE denominator for {name}")
        out[name] = float(np.sum(np.abs(yy - pp)) / denom)
    return out


def _macro_wape(actual: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean(list(_per_indicator_wape(actual, prediction).values())))


def _load_verified_masks(
    protocol: Mapping[str, Any],
    holdout_x_masks: np.ndarray,
    holdout_cells: np.ndarray,
    holdout_history_end_hours: np.ndarray,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, np.ndarray], dict[str, Any]]:
    """Load and SHA256-verify all archived masks for Clean + the four 50% conditions."""
    tree_mask_rows = {
        (row["scenario"], int(row["corruption_seed"])): row
        for row in cache.csv_rows(cache.TREE / "mask_hashes.csv")
    }

    old_manifest = _load_manifest_map(cache.OLD / "manifest.json")
    old_table_name = "comparative_missingness_by_seed.csv"
    _verify_manifest_file(cache.OLD, old_manifest, old_table_name)
    old_a6_rows = {
        (row["scenario"], int(row["corruption_seed"])): row
        for row in cache.csv_rows(cache.OLD / old_table_name)
        if row["method"] == "A6_mixed_aug"
    }

    proto_mask_lookup = {
        (item["scenario"], int(item["corruption_seed"])): item
        for item in protocol["masks"]
    }

    rebuttal_summary = cache.read_json(REBUTTAL_CONTROLS_SOURCE / "summary.json")
    expected_mcar_hashes = list(rebuttal_summary["mcar_mask_sha256"])
    if len(expected_mcar_hashes) != len(cache.SEEDS):
        raise ValueError("unexpected mcar_mask_sha256 length in rebuttal_20261216/summary.json")

    scenario_items: dict[str, list[dict[str, Any]]] = {}
    unique_masks: dict[str, np.ndarray] = {}
    mask_audit: dict[str, Any] = {}

    for scenario, mechanism, rate in SCENARIOS:
        items: list[dict[str, Any]] = []
        distinct_hashes: list[str] = []
        for seed_idx, corruption_seed in enumerate(cache.SEEDS):
            tree_row = tree_mask_rows[(scenario, corruption_seed)]
            old_row = old_a6_rows[(scenario, corruption_seed)]
            expected_digest = str(tree_row["mask_sha256"])
            if expected_digest != str(old_row["mask_sha256"]):
                raise ValueError(f"mask hash mismatch between 73d and missingness CSV: {scenario}/{corruption_seed}")
            if scenario == "mcar_0.50" and expected_digest != str(expected_mcar_hashes[seed_idx]):
                raise ValueError(f"mcar_0.50 mask hash mismatch against rebuttal_20261216: seed {corruption_seed}")

            tree_mask_path = (cache.TREE / str(tree_row["mask_file"])).resolve(strict=True)
            mask_arr = np.load(tree_mask_path, allow_pickle=False)
            if mask_arr.shape != (5110, 336, 4):
                raise ValueError(f"unexpected mask shape for {scenario}/{corruption_seed}: {mask_arr.shape}")
            mask_bool = mask_arr.astype(bool)
            actual_digest = source.hash_mask(mask_bool)
            if actual_digest != expected_digest:
                raise ValueError(f"loaded mask digest mismatch: {scenario}/{corruption_seed}")

            verified_against = [
                "artifacts/reproduction/analysis/traffic_only_73d_missingness/mask_hashes.csv",
                "artifacts/reproduction/analysis/missingness/comparative_missingness_by_seed.csv",
            ]
            if scenario == "mcar_0.50":
                verified_against.append("artifacts/reproduction/rebuttal_20261216/summary.json")
            else:
                proto_item = proto_mask_lookup[(scenario, corruption_seed)]
                if str(proto_item["mask_sha256"]) != expected_digest:
                    raise ValueError(f"protocol mask digest mismatch: {scenario}/{corruption_seed}")
                cache_mask_path = cache.verify_record(proto_item["cache"])
                cache.verify_record(proto_item["reference"])
                cache_mask_bool = np.load(cache_mask_path, allow_pickle=False).astype(bool)
                if not np.array_equal(mask_bool, cache_mask_bool):
                    raise ValueError(f"cache vs reference mask array mismatch: {scenario}/{corruption_seed}")
                verified_against.append("artifacts/reproduction/analysis/downstream_prb_20261019/prediction_cache/protocol.json")

            if actual_digest not in unique_masks:
                unique_masks[actual_digest] = mask_bool
            if actual_digest not in distinct_hashes:
                distinct_hashes.append(actual_digest)

            stats_report = missingness.corruption_statistics(
                holdout_x_masks,
                mask_bool,
                cells=holdout_cells,
                history_end_hours=holdout_history_end_hours,
                mechanism=mechanism,
                requested_rate=rate,
                seed=corruption_seed,
            )
            items.append(
                {
                    "scenario": scenario,
                    "mechanism": mechanism,
                    "requested_rate": rate,
                    "corruption_seed": int(corruption_seed),
                    "mask_sha256": actual_digest,
                    "mask_file": str(tree_mask_path.relative_to(cache.ROOT)),
                    "mask_file_sha256": runner.sha256_file(tree_mask_path),
                    "verified_against": verified_against,
                    "unique_cell_time_final_missing_rate": float(
                        stats_report["unique_cell_time"]["final_total_missing_rate"]
                    ),
                    "window_exposure_final_missing_rate": float(
                        stats_report["window_exposure"]["final_total_missing_rate"]
                    ),
                    "window_exposure_newly_removed_rate": float(
                        stats_report["window_exposure"]["newly_removed_rate"]
                    ),
                }
            )
        scenario_items[scenario] = items
        mask_audit[scenario] = {
            "mechanism": mechanism,
            "requested_rate": rate,
            "distinct_mask_count": len(distinct_hashes),
            "all_seeds_verified": True,
            "mean_unique_cell_time_final_missing_rate": float(
                np.mean([x["unique_cell_time_final_missing_rate"] for x in items])
            ),
            "mean_window_exposure_final_missing_rate": float(
                np.mean([x["window_exposure_final_missing_rate"] for x in items])
            ),
            "seeds": items,
        }
    return scenario_items, unique_masks, mask_audit


def _load_wape_control_specs() -> dict[str, dict[str, Any]]:
    """Read frozen WAPE-selected seed-42 configs/epochs from rebuttal_20261216."""
    summary = cache.read_json(REBUTTAL_CONTROLS_SOURCE / "summary.json")
    specs: dict[str, dict[str, Any]] = {}
    for key, src_name, model_type, batch_size in (
        ("static_aug", "static", "static", WLCR_BATCH_SIZE),
        ("dlinear_aug_wape", "dlinear", "dlinear", NEURAL_BATCH_SIZE),
        ("patchtst_aug_wape", "patchtst", "patchtst", NEURAL_BATCH_SIZE),
    ):
        json_path = (REBUTTAL_CONTROLS_SOURCE / f"{src_name}_{MODEL_SEED}.json").resolve(strict=True)
        pt_path = (REBUTTAL_CONTROLS_SOURCE / f"{src_name}_{MODEL_SEED}.pt").resolve(strict=True)
        meta = cache.read_json(json_path)
        if int(meta["seed"]) != MODEL_SEED or str(meta["model"]) != src_name:
            raise ValueError(f"unexpected rebuttal control metadata: {json_path}")
        if runner.sha256_file(pt_path) != str(meta["sha256"]):
            raise ValueError(f"rebuttal control checkpoint hash mismatch: {pt_path}")
        summary_row = summary["model_choices"][src_name][0]
        if (
            int(summary_row[0]) != MODEL_SEED
            or str(summary_row[1]) != str(meta["selected_config"]["name"])
            or int(summary_row[2]) != int(meta["selected_epoch"])
        ):
            raise ValueError(f"summary.json mismatch for {src_name} seed {MODEL_SEED}")
        specs[key] = {
            "source_json": str(json_path.relative_to(cache.ROOT)),
            "source_json_sha256": runner.sha256_file(json_path),
            "model_type": model_type,
            "config": dict(meta["selected_config"]),
            "selected_epoch": int(meta["selected_epoch"]),
            "batch_size": int(batch_size),
            "selection_criterion": str(summary["selection"]),
        }
    return specs


def _build_fold_splits(
    ds: neural.CachedDataset,
    holdout_raw: np.ndarray,
    cd_manifest: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """Reconstruct and strictly audit the exact 5-fold cell-disjoint partition."""
    fit = ds.indices_for_dates(neural.FIT_DATES)
    inner = ds.indices_for_dates(neural.INNER_DATES)
    final_raw = np.concatenate((fit, inner))
    if (len(final_raw), len(holdout_raw)) != (6575, 5110):
        raise ValueError(f"unexpected split sizes: final={len(final_raw)}, holdout={len(holdout_raw)}")

    # Match build_training_backtests ordering: sorted by (cell, target_start_hour)
    final_order = np.asarray(
        sorted(final_raw.tolist(), key=lambda i: (str(ds.cells[i]), int(ds.target_start_hours[i]))),
        dtype=np.int64,
    )
    holdout_order = np.asarray(
        sorted(holdout_raw.tolist(), key=lambda i: (str(ds.cells[i]), int(ds.target_start_hours[i]))),
        dtype=np.int64,
    )
    all_cells = np.concatenate((ds.cells[final_order], ds.cells[holdout_order])).astype(str).tolist()
    mapping = cd.fold_mapping(all_cells)
    holdout_pos = {int(idx): off for off, idx in enumerate(holdout_raw.tolist())}

    folds: list[dict[str, Any]] = []
    seen_offsets: set[int] = set()
    for fold in range(FOLDS):
        train_mask = np.asarray([mapping[str(ds.cells[i])] != fold for i in final_order], dtype=bool)
        eval_mask = np.asarray([mapping[str(ds.cells[i])] == fold for i in holdout_order], dtype=bool)
        train_idx = np.asarray(final_order[train_mask], dtype=np.int64)
        eval_idx = np.asarray(holdout_order[eval_mask], dtype=np.int64)
        train_cells = set(str(ds.cells[i]) for i in train_idx.tolist())
        eval_cells = set(str(ds.cells[i]) for i in eval_idx.tolist())
        overlap = train_cells.intersection(eval_cells)
        if overlap:
            raise ValueError(f"CELL LEAKAGE in fold {fold}: {sorted(overlap)[:5]}")

        # Verify against archived fold worker files
        _verify_manifest_file(CELL_DISJOINT_SOURCE, cd_manifest, f"worker/fold{fold}.json")
        _verify_manifest_file(CELL_DISJOINT_SOURCE, cd_manifest, f"worker/fold{fold}_predictions.npz")
        fold_report = cache.read_json(CELL_DISJOINT_SOURCE / "worker" / f"fold{fold}.json")
        with np.load(CELL_DISJOINT_SOURCE / "worker" / f"fold{fold}_predictions.npz", allow_pickle=False) as npz:
            archived_eval_idx = np.asarray(npz["indices"], dtype=np.int64)
        if not np.array_equal(eval_idx, archived_eval_idx):
            raise ValueError(f"fold {fold} evaluation indices do not match archived fold{fold}_predictions.npz")
        if int(fold_report["train_windows"]) != len(train_idx) or int(fold_report["evaluation_windows"]) != len(eval_idx):
            raise ValueError(f"fold {fold} window count mismatch against archived fold{fold}.json")
        if int(fold_report["train_cells"]) != len(train_cells) or int(fold_report["evaluation_cells"]) != len(eval_cells):
            raise ValueError(f"fold {fold} cell count mismatch against archived fold{fold}.json")

        prior_log = sea.training_prior_log(ds.targets, ds.target_masks, train_idx)
        norm = neural.compute_normalization(ds, train_idx)
        eval_offsets = np.asarray([holdout_pos[int(i)] for i in eval_idx.tolist()], dtype=np.int64)
        if seen_offsets.intersection(eval_offsets.tolist()):
            raise ValueError(f"fold {fold} evaluation offsets overlap with earlier folds")
        seen_offsets.update(eval_offsets.tolist())

        # Verify archived checkpoints & their fold-excluded priors/normalizations
        ckpt_records: dict[str, dict[str, Any]] = {}
        for short_name, fname in (
            ("wlcr_sea", f"worker/fold{fold}_wlcr_sea.pt"),
            ("dlinear_aug_temporal", f"worker/fold{fold}_dlinear.pt"),
            ("patchtst_aug_temporal", f"worker/fold{fold}_patchtst.pt"),
        ):
            ckpt_records[short_name] = _verify_manifest_file(CELL_DISJOINT_SOURCE, cd_manifest, fname)

        ckpt_sea = torch.load(CELL_DISJOINT_SOURCE / f"worker/fold{fold}_wlcr_sea.pt", map_location="cpu", weights_only=False)
        if not np.array_equal(prior_log, np.asarray(ckpt_sea["prior_log"], dtype=np.float32)):
            raise ValueError(f"fold {fold} computed prior_log diverges from archived fold{fold}_wlcr_sea.pt")
        for model_key, fname in (
            ("dlinear_aug_temporal", f"worker/fold{fold}_dlinear.pt"),
            ("patchtst_aug_temporal", f"worker/fold{fold}_patchtst.pt"),
        ):
            ckpt_nn = torch.load(CELL_DISJOINT_SOURCE / fname, map_location="cpu", weights_only=False)
            if norm.__dict__ != ckpt_nn["normalization"]:
                raise ValueError(f"fold {fold} computed normalization diverges from archived {fname}")

        folds.append(
            {
                "fold": fold,
                "train_idx": train_idx,
                "eval_idx": eval_idx,
                "eval_offsets": eval_offsets,
                "train_cells": len(train_cells),
                "eval_cells": len(eval_cells),
                "cell_overlap": 0,
                "prior_log": prior_log,
                "normalization": norm,
                "archived_fold_report": fold_report,
                "archived_checkpoints": ckpt_records,
                "expected_aug_signature": _augmentation_signature(
                    fold_report["training_reports"]["wlcr_sea"]["augmentation"]
                ),
            }
        )

    if len(seen_offsets) != len(holdout_raw) or seen_offsets != set(range(len(holdout_raw))):
        raise ValueError(f"folds do not form an exact partition of 0..{len(holdout_raw) - 1}")
    return folds, holdout_pos


def _train_or_load_refits(
    ds: neural.CachedDataset,
    folds: list[dict[str, Any]],
    wape_specs: Mapping[str, Mapping[str, Any]],
    output: Path,
    device: torch.device,
    score_only: bool,
) -> dict[str, list[dict[str, Any]]]:
    """Train (or hash-verify & load if --score-only) the 5-fold WAPE-selected controls."""
    ckpt_dir = output / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    refit_records: dict[str, list[dict[str, Any]]] = {key: [] for key in wape_specs}

    for fold_info in folds:
        fold = int(fold_info["fold"])
        train_idx = fold_info["train_idx"]
        eval_idx = fold_info["eval_idx"]
        prior_log = fold_info["prior_log"]
        norm = fold_info["normalization"]
        expected_aug = fold_info["expected_aug_signature"]

        # Precompute shared neural fold training augmentation & tensors if training needed
        neural_train_tensors = None
        neural_aug_report = None

        for key, spec in wape_specs.items():
            ckpt_path = ckpt_dir / f"fold{fold}_{key}.pt"
            meta_path = ckpt_dir / f"fold{fold}_{key}.json"
            if score_only:
                if not ckpt_path.exists() or not meta_path.exists():
                    raise FileNotFoundError(f"--score-only requires existing {ckpt_path} and {meta_path}")
                meta = cache.read_json(meta_path)
                actual_sha = runner.sha256_file(ckpt_path)
                if actual_sha != str(meta["sha256"]):
                    raise ValueError(f"checkpoint hash mismatch for {ckpt_path}")
                if int(meta["fold"]) != fold or int(meta["cell_overlap"]) != 0:
                    raise ValueError(f"checkpoint fold audit mismatch for {meta_path}")
                refit_records[key].append(meta)
                continue

            if ckpt_path.exists() or meta_path.exists():
                raise FileExistsError(
                    f"refusing to overwrite existing refit checkpoint: {ckpt_path}; "
                    "use --score-only or a fresh --output directory"
                )

            t0 = time.perf_counter()
            if spec["model_type"] == "static":
                train_tensors, aug_report = runner.make_training_tensors(
                    ds,
                    train_idx,
                    prior_log,
                    STATIC_VARIANT,
                    seed=FINAL_AUGMENTATION_SEED,
                )
                if _augmentation_signature(aug_report) != expected_aug:
                    raise ValueError(f"fold {fold} {key} augmentation view diverges from archived WLCR-SEA view")
                _, eval_tensors = runner.make_eval_tensors(ds, eval_idx, prior_log)
                model, _, train_report = runner.train_final(
                    variant=STATIC_VARIANT,
                    config=spec["config"],
                    seed=MODEL_SEED,
                    epochs=int(spec["selected_epoch"]),
                    train_tensors=train_tensors,
                    holdout_tensors=eval_tensors,
                    device=device,
                    batch_size=int(spec["batch_size"]),
                    include_audit=False,
                )
                param_count = runner.count_parameters(model)
                if param_count != 768:
                    raise ValueError(f"Static-Aug parameter count {param_count} != 768")
                payload = {
                    "schema_version": SCHEMA_VERSION,
                    "fold": fold,
                    "model": key,
                    "variant": asdict(STATIC_VARIANT),
                    "seed": MODEL_SEED,
                    "batch_size": int(spec["batch_size"]),
                    "config": spec["config"],
                    "selected_epoch": int(spec["selected_epoch"]),
                    "augmentation": "mixed",
                    "augmentation_rate": AUGMENTATION_RATE,
                    "augmentation_seed": FINAL_AUGMENTATION_SEED,
                    "prior_log": prior_log,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                }
                del model, train_tensors, eval_tensors
                torch.cuda.empty_cache()
            else:
                model_name = str(spec["model_type"])
                if neural_train_tensors is None:
                    extra, neural_aug_report = neural.training_augmentation(
                        ds,
                        train_idx,
                        augmentation="mixed",
                        requested_rate=AUGMENTATION_RATE,
                        seed=FINAL_AUGMENTATION_SEED,
                    )
                    if _augmentation_signature(neural_aug_report) != expected_aug:
                        raise ValueError(
                            f"fold {fold} {key} augmentation view diverges from archived WLCR-SEA view"
                        )
                    neural_train_tensors = neural.prepared_tensors(
                        ds, train_idx, norm, additional_missing=extra
                    )
                aug_report = neural_aug_report
                eval_inputs = neural.prepared_inputs(ds, eval_idx, norm)
                model, _, train_report = neural.train_final_model(
                    model_name=model_name,
                    config=spec["config"],
                    seed=MODEL_SEED,
                    epochs=int(spec["selected_epoch"]),
                    train_tensors=neural_train_tensors,
                    holdout_inputs=eval_inputs,
                    normalization=norm,
                    device=device,
                    batch_size=int(spec["batch_size"]),
                )
                param_count = int(train_report["parameter_count"])
                payload = {
                    "schema_version": SCHEMA_VERSION,
                    "fold": fold,
                    "model": model_name,
                    "refit_key": key,
                    "seed": MODEL_SEED,
                    "batch_size": int(spec["batch_size"]),
                    "config": spec["config"],
                    "selected_epoch": int(spec["selected_epoch"]),
                    "augmentation": "mixed",
                    "augmentation_rate": AUGMENTATION_RATE,
                    "augmentation_seed": FINAL_AUGMENTATION_SEED,
                    "normalization": norm.__dict__,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                }
                del model, eval_inputs
                torch.cuda.empty_cache()

            torch.save(payload, ckpt_path)
            elapsed = time.perf_counter() - t0
            record = {
                "schema_version": SCHEMA_VERSION,
                "fold": fold,
                "model_key": key,
                "checkpoint_path": str(ckpt_path.relative_to(cache.ROOT)),
                "sha256": runner.sha256_file(ckpt_path),
                "size_bytes": int(ckpt_path.stat().st_size),
                "seed": MODEL_SEED,
                "batch_size": int(spec["batch_size"]),
                "augmentation_seed": FINAL_AUGMENTATION_SEED,
                "augmentation_rate": AUGMENTATION_RATE,
                "augmentation_view_matches_archived": True,
                "config": spec["config"],
                "selected_epoch": int(spec["selected_epoch"]),
                "parameter_count": param_count,
                "train_windows": int(len(train_idx)),
                "eval_windows": int(len(eval_idx)),
                "train_cells": int(fold_info["train_cells"]),
                "eval_cells": int(fold_info["eval_cells"]),
                "cell_overlap": 0,
                "training_seconds": float(train_report["training_seconds"]),
                "wall_seconds": float(elapsed),
                "augmentation": aug_report,
            }
            runner.atomic_json(meta_path, record)
            refit_records[key].append(record)
            _log(
                "fold_refit_complete",
                fold=fold,
                model=key,
                config=spec["config"]["name"],
                epochs=int(spec["selected_epoch"]),
                parameter_count=param_count,
                training_seconds=round(float(train_report["training_seconds"]), 2),
                wall_seconds=round(elapsed, 2),
            )
    return refit_records


def _load_fold_models(
    fold: int,
    fold_info: Mapping[str, Any],
    output: Path,
    device: torch.device,
) -> dict[str, torch.nn.Module]:
    """Load all 6 trained models + fixed seasonal mixture for one fold."""
    models: dict[str, torch.nn.Module] = {}

    ckpt_sea = torch.load(CELL_DISJOINT_SOURCE / f"worker/fold{fold}_wlcr_sea.pt", map_location="cpu", weights_only=False)
    variant_sea = sea.VariantConfig(**ckpt_sea["variant"])
    if variant_sea.name != runner.PRIMARY_VARIANT:
        raise ValueError(f"fold {fold} archived WLCR-SEA variant mismatch: {variant_sea.name}")
    m_sea = runner.model_from_config(variant_sea, ckpt_sea["config"])
    m_sea.load_state_dict(ckpt_sea["state_dict"])
    models["wlcr_sea"] = m_sea.to(device).eval()

    for key, fname, model_name in (
        ("dlinear_aug_temporal", f"worker/fold{fold}_dlinear.pt", "dlinear"),
        ("patchtst_aug_temporal", f"worker/fold{fold}_patchtst.pt", "patchtst"),
    ):
        ckpt = torch.load(CELL_DISJOINT_SOURCE / fname, map_location="cpu", weights_only=False)
        if ckpt["normalization"] != fold_info["normalization"].__dict__:
            raise ValueError(f"fold {fold} {key} normalization mismatch on load")
        m = neural.build_model(model_name, ckpt["config"])
        m.load_state_dict(ckpt["state_dict"])
        models[key] = m.to(device).eval()

    ckpt_static = torch.load(output / "checkpoints" / f"fold{fold}_static_aug.pt", map_location="cpu", weights_only=False)
    if not np.array_equal(fold_info["prior_log"], np.asarray(ckpt_static["prior_log"], dtype=np.float32)):
        raise ValueError(f"fold {fold} static_aug prior_log mismatch on load")
    variant_static = sea.VariantConfig(**ckpt_static["variant"])
    m_static = runner.model_from_config(variant_static, ckpt_static["config"])
    m_static.load_state_dict(ckpt_static["state_dict"])
    models["static_aug"] = m_static.to(device).eval()

    for key, model_name in (
        ("dlinear_aug_wape", "dlinear"),
        ("patchtst_aug_wape", "patchtst"),
    ):
        ckpt = torch.load(output / "checkpoints" / f"fold{fold}_{key}.pt", map_location="cpu", weights_only=False)
        if ckpt["normalization"] != fold_info["normalization"].__dict__:
            raise ValueError(f"fold {fold} {key} normalization mismatch on load")
        m = neural.build_model(model_name, ckpt["config"])
        m.load_state_dict(ckpt["state_dict"])
        models[key] = m.to(device).eval()

    models["fixed_seasonal_mixture"] = sea.WLCRSEA(
        sea.VARIANTS["A0_fixed"], token_dim=16, hidden_dim=32
    ).eval()
    return models


def _score_all_unique_masks(
    ds: neural.CachedDataset,
    folds: list[dict[str, Any]],
    unique_masks: Mapping[str, np.ndarray],
    output: Path,
    device: torch.device,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, float]]:
    """Score every model on every unique archived mask using strictly fold-isolated models."""
    runner.set_seed(MODEL_SEED)
    n_holdout = sum(len(f["eval_idx"]) for f in folds)
    if n_holdout != 5110:
        raise ValueError(f"expected 5110 total evaluation windows, got {n_holdout}")

    stitched: dict[str, dict[str, np.ndarray]] = {
        model_key: {
            digest: np.full((n_holdout, sea.FORECAST_HOURS, sea.TARGET_COUNT), np.nan, dtype=np.float32)
            for digest in unique_masks
        }
        for model_key in ALL_MODELS
    }
    prior_mass_sums: dict[str, float] = {digest: 0.0 for digest in unique_masks}
    prior_mass_counts: dict[str, int] = {digest: 0 for digest in unique_masks}

    digest_list = list(unique_masks.keys())
    for fold_info in folds:
        fold = int(fold_info["fold"])
        eval_idx = fold_info["eval_idx"]
        eval_offsets = fold_info["eval_offsets"]
        prior_log = fold_info["prior_log"]
        norm = fold_info["normalization"]

        t_fold = time.perf_counter()
        models = _load_fold_models(fold, fold_info, output, device)
        for digest in digest_list:
            extra_fold = unique_masks[digest][eval_offsets]

            # 1. SEA-family shared expert batch (uses ONLY fold-excluded prior_log)
            expert_batch, sea_tensors = runner.make_eval_tensors(
                ds, eval_idx, prior_log, additional_missing=extra_fold
            )
            sea_out = runner.predict(
                models["wlcr_sea"],
                sea_tensors,
                device=device,
                batch_size=WLCR_BATCH_SIZE,
                include_audit=True,
            )
            stitched["wlcr_sea"][digest][eval_offsets] = sea_out["prediction"]
            attn_prior = sea_out["attention"][..., -1]
            prior_mass_sums[digest] += float(np.sum(attn_prior, dtype=np.float64))
            prior_mass_counts[digest] += int(attn_prior.size)

            static_out = runner.predict(
                models["static_aug"],
                sea_tensors,
                device=device,
                batch_size=WLCR_BATCH_SIZE,
                include_audit=False,
            )
            stitched["static_aug"][digest][eval_offsets] = static_out["prediction"]

            fixed_out = runner.predict(
                models["fixed_seasonal_mixture"],
                sea_tensors,
                device=torch.device("cpu"),
                batch_size=WLCR_BATCH_SIZE,
                include_audit=False,
            )
            stitched["fixed_seasonal_mixture"][digest][eval_offsets] = fixed_out["prediction"]

            same_hour_pred = np.asarray(
                sea.prediction_from_log(expert_batch.values[..., 3]), dtype=np.float32
            )
            stitched["same_hour_median_7d"][digest][eval_offsets] = same_hour_pred

            # 2. Neural baselines shared normalized inputs (uses ONLY fold-excluded normalization)
            x_ev = neural.prepared_inputs(ds, eval_idx, norm, additional_missing=extra_fold)
            for key in (
                "dlinear_aug_temporal",
                "patchtst_aug_temporal",
                "dlinear_aug_wape",
                "patchtst_aug_wape",
            ):
                p_norm = neural.predict_normalized(
                    models[key], x_ev, batch_size=NEURAL_BATCH_SIZE, device=device
                )
                stitched[key][digest][eval_offsets] = neural.inverse_target(p_norm, norm)

        del models
        torch.cuda.empty_cache()
        _log(
            "fold_inference_complete",
            fold=fold,
            eval_windows=len(eval_idx),
            distinct_masks=len(digest_list),
            seconds=round(time.perf_counter() - t_fold, 2),
        )

    expected_shape = (n_holdout, sea.FORECAST_HOURS, sea.TARGET_COUNT)
    for model_key in ALL_MODELS:
        for digest in digest_list:
            _validate_prediction_array(f"{model_key}/{digest[:12]}", stitched[model_key][digest], expected_shape)

    mean_prior_mass = {
        digest: float(prior_mass_sums[digest] / prior_mass_counts[digest])
        for digest in digest_list
    }
    return stitched, mean_prior_mass


def _verify_clean_protocol(
    actual: np.ndarray,
    scales: np.ndarray,
    cells: np.ndarray,
    clean_digest: str,
    stitched: Mapping[str, Mapping[str, np.ndarray]],
    mean_prior_mass: Mapping[str, float],
    cd_manifest: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify clean stitched 5-fold predictions match archived results & paper/rq4_evidence.tex."""
    _verify_manifest_file(CELL_DISJOINT_SOURCE, cd_manifest, "summary.json")
    archived_summary = cache.read_json(CELL_DISJOINT_SOURCE / "summary.json")

    checks: dict[str, Any] = {}
    for model_key, archived_name in ARCHIVED_UNSEEN_NAMES.items():
        rel_npy = f"unseen_{archived_name}.npy"
        _verify_manifest_file(CELL_DISJOINT_SOURCE, cd_manifest, rel_npy)
        ref_arr = np.load(CELL_DISJOINT_SOURCE / rel_npy, allow_pickle=False)
        pred_arr = stitched[model_key][clean_digest]
        max_abs_diff = float(np.max(np.abs(pred_arr.astype(np.float64) - ref_arr.astype(np.float64))))
        if max_abs_diff > source.CLEAN_REPLAY_ABS_TOLERANCE:
            raise RuntimeError(
                f"clean replay mismatch for {model_key}: max_abs_diff={max_abs_diff:.6e} > "
                f"{source.CLEAN_REPLAY_ABS_TOLERANCE}"
            )
        replayed_metrics = sea.forecast_metrics(actual, pred_arr, scales, cells)
        replayed_wape = float(replayed_metrics["macro_indicator"]["wape"])
        archived_wape = float(archived_summary["metrics"][archived_name]["macro_indicator"]["wape"])
        abs_wape_diff = abs(replayed_wape - archived_wape)
        if abs_wape_diff > 1e-5:
            raise RuntimeError(
                f"clean macro WAPE mismatch for {model_key}: {replayed_wape:.8f} vs {archived_wape:.8f}"
            )
        expected_rounded = PAPER_RQ4_EXPECTED_ROUNDED[model_key]
        if round(replayed_wape, 4) != expected_rounded:
            raise RuntimeError(
                f"clean rounded WAPE mismatch vs paper/rq4_evidence.tex for {model_key}: "
                f"{round(replayed_wape, 4)} != {expected_rounded}"
            )
        checks[model_key] = {
            "archived_method_name": archived_name,
            "replayed_macro_wape": replayed_wape,
            "archived_macro_wape": archived_wape,
            "paper_rq4_expected_rounded": expected_rounded,
            "max_abs_prediction_diff": max_abs_diff,
            "abs_wape_diff": abs_wape_diff,
            "passed": True,
        }

    # Verify paired bootstrap deltas & CIs on clean inputs against archived summary.json
    bootstrap_checks: dict[str, Any] = {}
    for model_key, archived_name in (
        ("dlinear_aug_temporal", "dlinear_aug"),
        ("patchtst_aug_temporal", "patchtst_aug"),
        ("same_hour_median_7d", "same_hour_median_7d"),
        ("fixed_seasonal_mixture", "fixed_seasonal_mixture"),
    ):
        direct_boot = sea.cell_cluster_bootstrap_wape_delta(
            actual,
            stitched["wlcr_sea"][clean_digest],
            stitched[model_key][clean_digest],
            cells,
            replicates=BOOTSTRAP_REPLICATES,
            seed=BOOTSTRAP_SEED,
        )
        archived_boot = archived_summary["paired_cell_cluster_bootstrap"][f"wlcr_sea_minus_{archived_name}"]
        delta_diff = abs(
            float(direct_boot["delta_proposed_minus_baseline"])
            - float(archived_boot["delta_proposed_minus_baseline"])
        )
        ci_low_diff = abs(float(direct_boot["ci_low"]) - float(archived_boot["ci_low"]))
        ci_high_diff = abs(float(direct_boot["ci_high"]) - float(archived_boot["ci_high"]))
        if max(delta_diff, ci_low_diff, ci_high_diff) > 1e-5:
            raise RuntimeError(
                f"clean bootstrap check failed for {model_key}: "
                f"diffs=({delta_diff:.3e}, {ci_low_diff:.3e}, {ci_high_diff:.3e})"
            )
        bootstrap_checks[model_key] = {
            "replayed_delta": float(direct_boot["delta_proposed_minus_baseline"]),
            "archived_delta": float(archived_boot["delta_proposed_minus_baseline"]),
            "replayed_ci_low": float(direct_boot["ci_low"]),
            "archived_ci_low": float(archived_boot["ci_low"]),
            "replayed_ci_high": float(direct_boot["ci_high"]),
            "archived_ci_high": float(archived_boot["ci_high"]),
            "max_abs_diff": float(max(delta_diff, ci_low_diff, ci_high_diff)),
            "passed": True,
        }

    archived_prior_mass = float(archived_summary["unseen_mean_prior_mass"])
    replayed_prior_mass = float(mean_prior_mass[clean_digest])
    prior_mass_diff = abs(replayed_prior_mass - archived_prior_mass)
    if prior_mass_diff > 1e-4:
        raise RuntimeError(
            f"clean unseen mean prior mass mismatch: {replayed_prior_mass:.6f} vs {archived_prior_mass:.6f}"
        )

    return {
        "all_checks_passed": True,
        "clean_replay_abs_tolerance": float(source.CLEAN_REPLAY_ABS_TOLERANCE),
        "models": checks,
        "paired_bootstrap_vs_archived": bootstrap_checks,
        "wlcr_sea_mean_prior_mass": {
            "replayed": replayed_prior_mass,
            "archived_fold_mean": archived_prior_mass,
            "abs_diff": prior_mass_diff,
            "paper_rq4_expected_percent": 1.83,
            "passed": True,
        },
    }


def _compute_results_and_bootstraps(
    actual: np.ndarray,
    cells: np.ndarray,
    folds: Sequence[Mapping[str, Any]],
    scenario_items: Mapping[str, list[dict[str, Any]]],
    stitched: Mapping[str, Mapping[str, np.ndarray]],
    mean_prior_mass: Mapping[str, float],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute macro WAPEs, per-indicator WAPEs, and 5,000-rep paired cell-cluster CIs."""
    results: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for scenario, mechanism, rate in SCENARIOS:
        items = scenario_items[scenario]
        digests = [item["mask_sha256"] for item in items]
        distinct_count = len(set(digests))
        if distinct_count not in (1, 5):
            raise ValueError(f"unexpected distinct mask count {distinct_count} for {scenario}")
        n_boot = distinct_count

        sea_preds_all = [stitched["wlcr_sea"][d] for d in digests]
        sea_wapes_all = [_macro_wape(actual, p) for p in sea_preds_all]
        sea_ind_all = [_per_indicator_wape(actual, p) for p in sea_preds_all]
        sea_ind_mean = {
            name: float(np.mean([row[name] for row in sea_ind_all])) for name in sea.METRIC_NAMES
        }
        sea_fold_wapes = [
            float(
                np.mean(
                    [_macro_wape(actual[f["eval_offsets"]], p[f["eval_offsets"]]) for p in sea_preds_all]
                )
            )
            for f in folds
        ]
        sea_prior_mass_mean = float(np.mean([mean_prior_mass[d] for d in digests]))

        comparators_out: dict[str, Any] = {}
        for comp in COMPARATORS:
            comp_preds_all = [stitched[comp][d] for d in digests]
            comp_wapes_all = [_macro_wape(actual, p) for p in comp_preds_all]
            comp_ind_all = [_per_indicator_wape(actual, p) for p in comp_preds_all]
            comp_ind_mean = {
                name: float(np.mean([row[name] for row in comp_ind_all])) for name in sea.METRIC_NAMES
            }
            comp_fold_wapes = [
                float(
                    np.mean(
                        [
                            _macro_wape(actual[f["eval_offsets"]], p[f["eval_offsets"]])
                            for p in comp_preds_all
                        ]
                    )
                )
                for f in folds
            ]

            pair = stats.paired_multi_seed_cell_cluster_bootstrap(
                actual,
                sea_preds_all[:n_boot],
                comp_preds_all[:n_boot],
                cells,
                corruption_seeds=cache.SEEDS[:n_boot],
                replicates=BOOTSTRAP_REPLICATES,
                seed=BOOTSTRAP_SEED,
            )
            if int(pair["clusters"]) != 727:
                raise RuntimeError(f"expected 727 evaluable cell clusters, got {pair['clusters']}")
            direct_sea = float(np.mean(sea_wapes_all))
            direct_comp = float(np.mean(comp_wapes_all))
            direct_delta = direct_sea - direct_comp
            if not np.isclose(float(pair["point_proposed_macro_wape_mean"]), direct_sea, atol=1e-12):
                raise RuntimeError(f"WLCR-SEA bootstrap point mismatch on {scenario}/{comp}")
            if not np.isclose(float(pair["point_baseline_macro_wape_mean"]), direct_comp, atol=1e-12):
                raise RuntimeError(f"baseline bootstrap point mismatch on {scenario}/{comp}")
            if not np.isclose(float(pair["delta_proposed_minus_baseline_mean"]), direct_delta, atol=1e-12):
                raise RuntimeError(f"delta bootstrap point mismatch on {scenario}/{comp}")
            if not (
                np.isfinite(float(pair["ci_low"]))
                and np.isfinite(float(pair["ci_high"]))
                and float(pair["ci_low"]) < float(pair["ci_high"])
            ):
                raise RuntimeError(f"invalid bootstrap CI on {scenario}/{comp}")

            # On clean, also verify exact equivalence with single-mask sea.cell_cluster_bootstrap_wape_delta
            if scenario == "clean":
                single = sea.cell_cluster_bootstrap_wape_delta(
                    actual,
                    sea_preds_all[0],
                    comp_preds_all[0],
                    cells,
                    replicates=BOOTSTRAP_REPLICATES,
                    seed=BOOTSTRAP_SEED,
                )
                if (
                    abs(float(single["ci_low"]) - float(pair["ci_low"])) > 1e-12
                    or abs(float(single["ci_high"]) - float(pair["ci_high"])) > 1e-12
                ):
                    raise RuntimeError(f"clean single vs multi-seed bootstrap mismatch for {comp}")

            delta_by_seed = [a - b for a, b in zip(sea_wapes_all, comp_wapes_all)]
            entry = {
                "point_proposed_macro_wape_mean": direct_sea,
                "point_baseline_macro_wape_mean": direct_comp,
                "delta_proposed_minus_baseline_mean": direct_delta,
                "ci_low": float(pair["ci_low"]),
                "ci_high": float(pair["ci_high"]),
                "probability_delta_below_zero": float(pair["probability_delta_below_zero"]),
                "clusters": int(pair["clusters"]),
                "replicates": int(pair["replicates"]),
                "bootstrap_seed": int(pair["bootstrap_seed"]),
                "distinct_masks_used_in_bootstrap": int(n_boot),
                "corruption_seeds": [int(s) for s in cache.SEEDS],
                "point_proposed_macro_wape_by_corruption_seed": sea_wapes_all,
                "point_baseline_macro_wape_by_corruption_seed": comp_wapes_all,
                "delta_proposed_minus_baseline_by_corruption_seed": delta_by_seed,
                "baseline_per_indicator_wape_mean": comp_ind_mean,
                "baseline_per_fold_wape_mean": comp_fold_wapes,
            }
            comparators_out[comp] = entry
            csv_rows.append(
                {
                    "scenario": scenario,
                    "mechanism": mechanism,
                    "requested_rate": rate,
                    "comparator": comp,
                    "wlcr_sea_macro_wape": direct_sea,
                    "comparator_macro_wape": direct_comp,
                    "delta_wlcr_minus_comparator": direct_delta,
                    "ci_low": float(pair["ci_low"]),
                    "ci_high": float(pair["ci_high"]),
                    "prob_delta_below_zero": float(pair["probability_delta_below_zero"]),
                    "clusters": int(pair["clusters"]),
                    "replicates": int(pair["replicates"]),
                    "bootstrap_seed": int(pair["bootstrap_seed"]),
                }
            )
            _log(
                "condition_scored",
                scenario=scenario,
                comparator=comp,
                wlcr_sea=round(direct_sea, 6),
                baseline=round(direct_comp, 6),
                delta=round(direct_delta, 6),
                ci_low=round(float(pair["ci_low"]), 6),
                ci_high=round(float(pair["ci_high"]), 6),
            )

        results[scenario] = {
            "mechanism": mechanism,
            "requested_rate": rate,
            "distinct_mask_count": int(distinct_count),
            "wlcr_sea_macro_wape_mean": float(np.mean(sea_wapes_all)),
            "wlcr_sea_macro_wape_by_corruption_seed": sea_wapes_all,
            "wlcr_sea_per_indicator_wape_mean": sea_ind_mean,
            "wlcr_sea_per_fold_wape_mean": sea_fold_wapes,
            "wlcr_sea_mean_prior_mass": sea_prior_mass_mean,
            "comparators": comparators_out,
        }
    return results, csv_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        type=int,
        default=2,
        help="Physical CUDA device index to use exclusively (default: 2).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output directory under artifacts/reproduction/.",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Verify and score existing refit checkpoints without retraining.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    torch.set_num_threads(1)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for cell-disjoint severe-missingness evaluation")
    device = torch.device(f"cuda:{_LOCAL_CUDA_INDEX}")
    torch.cuda.set_device(device)
    gpu_name = str(torch.cuda.get_device_name(device))

    output = args.output
    if not output.is_absolute():
        output = cache.ROOT / output
    output = output.resolve(strict=False)
    allowed_root = (cache.ROOT / "artifacts/reproduction").resolve(strict=True)
    if not output.is_relative_to(allowed_root):
        raise ValueError(f"output must remain under artifacts/reproduction: {output}")
    if output == CELL_DISJOINT_SOURCE.resolve() or output == REBUTTAL_CONTROLS_SOURCE.resolve():
        raise ValueError(f"refusing to write into pre-existing artifact directory: {output}")
    if not args.score_only and output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"output directory is non-empty ({output}); use --score-only or a fresh directory"
        )
    output.mkdir(parents=True, exist_ok=True)

    _log(
        "run_started",
        physical_gpu=_PHYSICAL_GPU,
        local_cuda_index=_LOCAL_CUDA_INDEX,
        gpu_name=gpu_name,
        output=str(output.relative_to(cache.ROOT)),
        score_only=bool(args.score_only),
    )

    # 1. Verify training trace & frozen prediction cache protocol
    protocol = cache.read_json(cache.OUTPUT / "protocol.json")
    train_path = neural.resolve_train_path()
    if cache.verify_record(protocol["train"]) != train_path.resolve():
        raise ValueError("training trace does not match prediction_cache protocol.json")
    train_sha_before = neural.sha256_file(train_path)

    cd_manifest = _load_manifest_map(CELL_DISJOINT_SOURCE / "manifest.json")
    wape_specs = _load_wape_control_specs()

    # 2. Build dataset cache once in temporary directory and verify exact alignment with protocol inputs
    with tempfile.TemporaryDirectory(prefix="rebuttal-cell-disjoint-loss-") as tmp_dir:
        t_data = time.perf_counter()
        arrays, dataset_report = neural.build_window_arrays(neural.read_training_series(train_path))
        neural.write_dataset_cache(Path(tmp_dir), arrays)
        ds = neural.load_dataset_cache(Path(tmp_dir))
        _log("dataset_built", seconds=round(time.perf_counter() - t_data, 2))

        holdout_raw = ds.indices_for_dates(neural.HOLDOUT_DATES)
        for key, entry in protocol["inputs"].items():
            ref = np.load(cache.verify_record(entry), allow_pickle=False)
            cur = holdout_raw if key == "dataset_indices" else getattr(ds, "targets" if key == "actual" else key)[holdout_raw]
            equal = (
                np.array_equal(cur, ref, equal_nan=True)
                if cur.dtype.kind in "fc"
                else np.array_equal(cur, ref)
            )
            if not equal:
                raise ValueError(f"dataset holdout array {key} diverges from prediction_cache protocol")

        actual = np.asarray(ds.targets[holdout_raw], dtype=np.float32)
        scales = np.asarray(ds.mase_scales[holdout_raw], dtype=np.float32)
        cells = np.asarray(ds.cells[holdout_raw]).astype(str)
        holdout_x_masks = np.asarray(ds.x_masks[holdout_raw], dtype=bool)
        holdout_history_end_hours = np.asarray(ds.history_end_hours[holdout_raw], dtype=np.int64)
        np.testing.assert_array_equal(np.isfinite(actual), ds.target_masks[holdout_raw].astype(bool))

        # 3. Reconstruct & audit the 5-fold cell-disjoint partition and archived checkpoints
        folds, _ = _build_fold_splits(ds, holdout_raw, cd_manifest)
        _log("folds_verified", folds=len(folds), zero_overlap=True)

        # 4. Load & SHA256-verify all archived masks across Clean + all four 50% conditions
        scenario_items, unique_masks, mask_audit = _load_verified_masks(
            protocol, holdout_x_masks, cells, holdout_history_end_hours
        )
        _log("masks_verified", scenarios=len(SCENARIOS), distinct_masks=len(unique_masks))

        # 5. Refit (or hash-verify) 5-fold WAPE-selected controls: static_aug, dlinear_aug_wape, patchtst_aug_wape
        refit_records = _train_or_load_refits(
            ds, folds, wape_specs, output, device, score_only=bool(args.score_only)
        )

        # 6. Score all models across all distinct masks (strictly fold-isolated)
        stitched, mean_prior_mass = _score_all_unique_masks(
            ds, folds, unique_masks, output, device
        )

        # 7. Clean baseline verification against cell_disjoint_protocol_matched & paper/rq4_evidence.tex
        clean_digest = scenario_items["clean"][0]["mask_sha256"]
        clean_verification = _verify_clean_protocol(
            actual, scales, cells, clean_digest, stitched, mean_prior_mass, cd_manifest
        )
        _log(
            "clean_verification_passed",
            wlcr_sea=round(clean_verification["models"]["wlcr_sea"]["replayed_macro_wape"], 6),
            dlinear_aug_temporal=round(
                clean_verification["models"]["dlinear_aug_temporal"]["replayed_macro_wape"], 6
            ),
            patchtst_aug_temporal=round(
                clean_verification["models"]["patchtst_aug_temporal"]["replayed_macro_wape"], 6
            ),
        )

        # 8. Compute paired cell-cluster bootstrap statistics across Clean + all four 50% conditions
        results, csv_rows = _compute_results_and_bootstraps(
            actual, cells, folds, scenario_items, stitched, mean_prior_mass
        )

    train_sha_after = neural.sha256_file(train_path)
    if train_sha_before != train_sha_after:
        raise RuntimeError("registered training trace changed during run")

    # Assemble complete model descriptions
    fold0_sea_ckpt = torch.load(CELL_DISJOINT_SOURCE / "worker/fold0_wlcr_sea.pt", map_location="cpu", weights_only=False)
    fold0_dl_ckpt = torch.load(CELL_DISJOINT_SOURCE / "worker/fold0_dlinear.pt", map_location="cpu", weights_only=False)
    fold0_pt_ckpt = torch.load(CELL_DISJOINT_SOURCE / "worker/fold0_patchtst.pt", map_location="cpu", weights_only=False)
    fold0_report = folds[0]["archived_fold_report"]

    models_metadata = {
        "wlcr_sea": {
            "role": "proposed",
            "source": "archived_5fold_checkpoints_verified",
            "selection_criterion": "temporal inner macro WAPE then fit-frozen THS (seed 42)",
            "variant": dict(fold0_sea_ckpt["variant"]),
            "config": dict(fold0_sea_ckpt["config"]),
            "selected_epoch": int(fold0_sea_ckpt["selected_epoch"]),
            "batch_size": int(fold0_sea_ckpt["batch_size"]),
            "augmentation": "mixed",
            "augmentation_rate": AUGMENTATION_RATE,
            "augmentation_seed": int(fold0_sea_ckpt["augmentation_seed"]),
            "parameter_count": int(fold0_report["training_reports"]["wlcr_sea"]["training"]["parameter_count"]),
        },
        "dlinear_aug_temporal": {
            "role": "comparator_augmentation_matched_original_rq4",
            "source": "archived_5fold_checkpoints_verified",
            "selection_criterion": "temporal inner threshold-hit score (seed 42, matches paper/rq4_evidence.tex)",
            "config": dict(fold0_dl_ckpt["config"]),
            "selected_epoch": int(fold0_dl_ckpt["selected_epoch"]),
            "batch_size": int(fold0_dl_ckpt["batch_size"]),
            "augmentation": "mixed",
            "augmentation_rate": AUGMENTATION_RATE,
            "augmentation_seed": int(fold0_dl_ckpt["augmentation_seed"]),
            "parameter_count": int(fold0_report["training_reports"]["dlinear_aug"]["training"]["parameter_count"]),
        },
        "patchtst_aug_temporal": {
            "role": "comparator_augmentation_matched_original_rq4",
            "source": "archived_5fold_checkpoints_verified",
            "selection_criterion": "temporal inner threshold-hit score (seed 42, matches paper/rq4_evidence.tex)",
            "config": dict(fold0_pt_ckpt["config"]),
            "selected_epoch": int(fold0_pt_ckpt["selected_epoch"]),
            "batch_size": int(fold0_pt_ckpt["batch_size"]),
            "augmentation": "mixed",
            "augmentation_rate": AUGMENTATION_RATE,
            "augmentation_seed": int(fold0_pt_ckpt["augmentation_seed"]),
            "parameter_count": int(fold0_report["training_reports"]["patchtst_aug"]["training"]["parameter_count"]),
        },
        "dlinear_aug_wape": {
            "role": "comparator_augmentation_matched_wape_selected",
            "source": "newly_refit_5fold_cell_disjoint",
            "selection_criterion": wape_specs["dlinear_aug_wape"]["selection_criterion"] + " (seed 42 from rebuttal_20261216)",
            "config": dict(wape_specs["dlinear_aug_wape"]["config"]),
            "selected_epoch": int(wape_specs["dlinear_aug_wape"]["selected_epoch"]),
            "batch_size": int(wape_specs["dlinear_aug_wape"]["batch_size"]),
            "augmentation": "mixed",
            "augmentation_rate": AUGMENTATION_RATE,
            "augmentation_seed": FINAL_AUGMENTATION_SEED,
            "parameter_count": int(refit_records["dlinear_aug_wape"][0]["parameter_count"]),
        },
        "patchtst_aug_wape": {
            "role": "comparator_augmentation_matched_wape_selected",
            "source": "newly_refit_5fold_cell_disjoint",
            "selection_criterion": wape_specs["patchtst_aug_wape"]["selection_criterion"] + " (seed 42 from rebuttal_20261216)",
            "config": dict(wape_specs["patchtst_aug_wape"]["config"]),
            "selected_epoch": int(wape_specs["patchtst_aug_wape"]["selected_epoch"]),
            "batch_size": int(wape_specs["patchtst_aug_wape"]["batch_size"]),
            "augmentation": "mixed",
            "augmentation_rate": AUGMENTATION_RATE,
            "augmentation_seed": FINAL_AUGMENTATION_SEED,
            "parameter_count": int(refit_records["patchtst_aug_wape"][0]["parameter_count"]),
        },
        "static_aug": {
            "role": "comparator_augmentation_matched_static_mixture_wape_selected",
            "source": "newly_refit_5fold_cell_disjoint",
            "selection_criterion": wape_specs["static_aug"]["selection_criterion"] + " (seed 42 from rebuttal_20261216)",
            "variant": asdict(STATIC_VARIANT),
            "config": dict(wape_specs["static_aug"]["config"]),
            "selected_epoch": int(wape_specs["static_aug"]["selected_epoch"]),
            "batch_size": int(wape_specs["static_aug"]["batch_size"]),
            "augmentation": "mixed",
            "augmentation_rate": AUGMENTATION_RATE,
            "augmentation_seed": FINAL_AUGMENTATION_SEED,
            "parameter_count": int(refit_records["static_aug"][0]["parameter_count"]),
        },
        "same_hour_median_7d": {
            "role": "reference_nonparametric_seasonal_expert",
            "source": "zero_parameter_expert_3_fold_excluded_prior",
            "parameter_count": 0,
        },
        "fixed_seasonal_mixture": {
            "role": "reference_fixed_weight_seasonal_mixture",
            "source": "zero_parameter_A0_fixed_fold_excluded_prior",
            "parameter_count": 0,
        },
    }

    fold_audit_rows = [
        {
            "fold": int(f["fold"]),
            "train_windows": int(len(f["train_idx"])),
            "eval_windows": int(len(f["eval_idx"])),
            "train_cells": int(f["train_cells"]),
            "eval_cells": int(f["eval_cells"]),
            "cell_overlap": int(f["cell_overlap"]),
            "eval_indices_match_archived": True,
            "prior_matches_archived": True,
            "normalization_matches_archived": True,
            "archived_checkpoints": f["archived_checkpoints"],
        }
        for f in folds
    ]

    summary = {
        "schema_version": SCHEMA_VERSION,
        "evidence_status": "exploratory_redesign_on_existing_trace",
        "scope": {
            "purpose": (
                "Five-fold cell-disjoint generalization under Clean and all four 50% "
                "severe missingness conditions (block_0.50, timeline_tail_0.50, "
                "asynchronous_0.50, mcar_0.50)."
            ),
            "evaluation_dates": "2024-08-12 through 2024-08-18 (same August holdout week; unseen cells only, not a new calendar week)",
            "training_dates": "2024-08-03 through 2024-08-11",
            "folds": FOLDS,
            "single_model_seed": True,
            "model_seed": MODEL_SEED,
            "augmentation": "mixed input-history only",
            "augmentation_rate": AUGMENTATION_RATE,
            "augmentation_seed": FINAL_AUGMENTATION_SEED,
            "zero_cell_overlap_per_fold": True,
            "fold_excluded_quantities": [
                "prior_log",
                "normalization_statistics",
                "model_weights",
            ],
            "uncertainty_scope": (
                "descriptive paired cell-cluster bootstrap conditional on fixed seed-42 "
                "configurations, epochs, single-seed fold refits, and augmentation view; "
                "excludes optimization-seed, tuning, temporal, and regional uncertainty"
            ),
            "grud_direct_aug_omitted_reason": (
                "Single-run GRU-D-Direct-Aug training takes ~43 minutes (2608s) on Tesla P40; "
                "5-fold refits would require ~3.5 hours on a single GPU."
            ),
            "finals_test_opened": False,
        },
        "statistical_unit": {
            "evaluation_windows": 5110,
            "evaluation_cells": 730,
            "evaluable_cell_clusters": 727,
            "total_unique_cells_partitioned": 736,
        },
        "provenance": {
            "canonical_train_file": "data/train_data.csv",
            "train_sha256_before": train_sha_before,
            "train_sha256_after": train_sha_after,
            "prediction_cache_protocol_fingerprint": str(protocol["fingerprint"]),
            "archived_cell_disjoint_source": str(CELL_DISJOINT_SOURCE.relative_to(cache.ROOT)),
            "rebuttal_controls_source": str(REBUTTAL_CONTROLS_SOURCE.relative_to(cache.ROOT)),
            "wape_control_specs": wape_specs,
            "refit_checkpoints": {
                key: [
                    {
                        "fold": r["fold"],
                        "path": r["checkpoint_path"],
                        "sha256": r["sha256"],
                        "size_bytes": r["size_bytes"],
                        "training_seconds": r["training_seconds"],
                    }
                    for r in rows
                ]
                for key, rows in refit_records.items()
            },
            "execution": {
                "physical_gpu": _PHYSICAL_GPU,
                "gpu_name": gpu_name,
                "torch": str(torch.__version__),
                "numpy": str(np.__version__),
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
                "deterministic_algorithms": True,
                "total_wall_seconds": float(time.perf_counter() - started),
            },
        },
        "dataset_report": dataset_report,
        "fold_isolation_audit": {
            "all_fold_cell_overlaps_zero": all(row["cell_overlap"] == 0 for row in fold_audit_rows),
            "total_eval_windows_partitioned": int(sum(row["eval_windows"] for row in fold_audit_rows)),
            "folds": fold_audit_rows,
        },
        "models": models_metadata,
        "clean_protocol_verification": clean_verification,
        "masks": mask_audit,
        "bootstrap_protocol": {
            "metric": "macro_over_indicator_wape",
            "estimand": "mean_over_corruption_seeds_of_paired_macro_over_indicator_wape_delta",
            "delta_definition": "WLCR-SEA minus comparator (negative favors WLCR-SEA)",
            "replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "clusters": 727,
            "corruption_seeds": list(cache.SEEDS),
            "interval": "percentile 95% interval",
        },
        "results": results,
    }

    runner.atomic_csv(output / "results_table.csv", csv_rows)
    runner.atomic_json(output / "summary.json", summary)
    runner.atomic_json(output / "manifest.json", runner.output_manifest(output))
    _log(
        "run_complete",
        summary=str((output / "summary.json").relative_to(cache.ROOT)),
        total_wall_seconds=round(time.perf_counter() - started, 2),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
