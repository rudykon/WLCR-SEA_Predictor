from __future__ import annotations

"""Absolute cell-cluster intervals for the existing clean paper predictions.

This is an analysis-only supplement: no checkpoint is loaded or fitted. Targets,
MASE scales, fixed training thresholds, and request order are verified against
reconstruction from the registered training trace before cached predictions are
used. All methods share the same bootstrap draws of eligible cells.
"""

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from experiments import analyze_paper_clean_results as clean
from experiments import train_neural_baselines as neural
from experiments import wlcr_sea_model as sea


METRICS = ("macro_wape", "mase", "smape", "threshold_hit_score")
TABLE_III_METHODS = {
    "A0_fixed", "A0_global_static", "A0_horizon_indicator", "standard_stat",
    "original_wlcr", "dlinear_clean", "dlinear_aug", "patchtst_clean",
    "patchtst_aug", "grud_direct_aug", clean.PRIMARY,
}
ATOL = 1e-12


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(path: Path, root: Path, role: str) -> dict[str, object]:
    return {"path": str(path.relative_to(root)), "role": role,
            "size_bytes": path.stat().st_size, "sha256": clean.sha256_file(path)}


def checked_manifest(directory: Path, names: Sequence[str]) -> list[Path]:
    manifest_path = directory / "manifest.json"
    payload = json.loads(manifest_path.read_text())
    records = payload["files"] if isinstance(payload, dict) else payload
    indexed = {record["path"]: record for record in records}
    paths = [manifest_path]
    for name in names:
        record = indexed[name]
        path = directory / name
        if path.stat().st_size != record["size_bytes"] or clean.sha256_file(path) != record["sha256"]:
            raise ValueError(f"registered artifact changed: {path}")
        paths.append(path)
    return paths


def array_equal(name: str, actual: np.ndarray, expected: np.ndarray) -> None:
    if actual.dtype != expected.dtype or not np.array_equal(actual, expected, equal_nan=True):
        raise ValueError(f"cached {name} differs from registered-trace reconstruction")


def metric_vector(actual, prediction, scales, cells, thresholds) -> np.ndarray:
    metric = sea.forecast_metrics(actual, prediction, scales, cells)["macro_indicator"]
    ths = sea.threshold_hit_score(actual, prediction, thresholds)
    return np.asarray([metric["wape"], metric["mase"], metric["smape"], ths["score"]], dtype=np.float64)


def cell_sum(values: np.ndarray, inverse: np.ndarray, n_cells: int) -> np.ndarray:
    out = np.zeros((n_cells, *values.shape[1:]), dtype=np.float64)
    np.add.at(out, inverse, values)
    return out


def sufficient_statistics(actual, scales, cells, thresholds, predictions):
    y = np.asarray(actual, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)
    unique, inverse = np.unique(np.asarray(cells).astype(str), return_inverse=True)
    n_cells = len(unique)
    valid = np.isfinite(y)
    scale_grid = np.broadcast_to(scales[:, None, :], y.shape)
    scale_valid = valid & np.isfinite(scale_grid) & (scale_grid > 1e-12)
    ths_selected = np.all(valid, axis=2) & np.all(y >= thresholds[None, None, :], axis=2)
    if not np.any(ths_selected) or np.any(y[ths_selected] <= 0):
        raise ValueError("THS must retain strictly positive, complete target hours")
    denominator = cell_sum(np.sum(np.where(valid, np.abs(y), 0.0), axis=1), inverse, n_cells)
    observed_count = cell_sum(valid.sum(axis=1), inverse, n_cells)
    mase_count = cell_sum(scale_valid.sum(axis=1), inverse, n_cells)
    ths_count = cell_sum(ths_selected.sum(axis=1)[:, None], inverse, n_cells)[:, 0]
    eligible = np.any(denominator > 0.0, axis=1)
    # Reuse the paired-WAPE cluster population for every metric only when the
    # dropped cells have no evaluable target observations of any kind.
    if np.any(observed_count[~eligible]) or np.any(mase_count[~eligible]) or np.any(ths_count[~eligible]):
        raise ValueError("WAPE-ineligible cells contribute to another metric; a shared population needs review")
    numerators = {name: [] for name in ("wape_abs", "mase_scaled_abs", "smape_sum", "ths_hits")}
    for prediction in predictions:
        p = np.asarray(prediction, dtype=np.float64)
        if p.shape != y.shape or not np.all(np.isfinite(p)):
            raise ValueError("non-finite or misaligned prediction")
        error = np.where(valid, np.abs(y - p), 0.0)
        mase_error = np.where(scale_valid, error / np.where(scale_valid, scale_grid, 1.0), 0.0)
        smape = np.where(valid, 2.0 * error / np.maximum(np.abs(y) + np.abs(p), 1e-12), 0.0)
        # Same order as threshold_hit_score: mean relative error over the four
        # indicators per complete hour, then four strict threshold hit rates.
        relative_error = error / np.where(valid & (y > 0.0), y, 1.0)
        hour_mape = np.mean(relative_error, axis=2)
        hits = ths_selected[:, :, None] & (hour_mape[:, :, None] < np.asarray(sea.STRICT_THRESHOLDS)[None, None, :])
        for name, values in (("wape_abs", error), ("mase_scaled_abs", mase_error), ("smape_sum", smape), ("ths_hits", hits)):
            numerators[name].append(cell_sum(values.sum(axis=1), inverse, n_cells)[eligible])
    stats = {name: np.stack(values, axis=0) for name, values in numerators.items()}
    stats.update(wape_denominator=denominator[eligible], observed_count=observed_count[eligible],
                 mase_count=mase_count[eligible], ths_count=ths_count[eligible])
    return stats, unique[eligible], unique[~eligible]


def metrics_from_counts(stats: Mapping[str, np.ndarray], counts: np.ndarray) -> np.ndarray:
    """Return [replicate, method, metric] from whole-cell multiplicities."""
    n_methods, n_cells, n_indicators = stats["wape_abs"].shape
    def totals(name):
        flat = stats[name].transpose(1, 0, 2).reshape(n_cells, -1)
        return (counts @ flat).reshape(len(counts), n_methods, n_indicators)
    wape_denom = counts @ stats["wape_denominator"]
    smape_denom = counts @ stats["observed_count"]
    mase_denom = counts @ stats["mase_count"]
    ths_denom = counts @ stats["ths_count"]
    if any(np.any(value <= 0) for value in (wape_denom, smape_denom, mase_denom, ths_denom)):
        raise ValueError("a bootstrap metric denominator is non-positive")
    wape = np.mean(totals("wape_abs") / wape_denom[:, None, :], axis=2)
    mase = np.mean(totals("mase_scaled_abs") / mase_denom[:, None, :], axis=2)
    smape = np.mean(totals("smape_sum") / smape_denom[:, None, :], axis=2)
    ths = np.mean(totals("ths_hits") / ths_denom[:, None, None], axis=2)
    return np.stack((wape, mase, smape, ths), axis=2)


def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    root = clean.project_root()
    output = clean.resolve_output(root, args.output)
    if output.exists():
        raise FileExistsError(f"refusing to replace an existing analysis: {output}")
    canonical_dir = clean.resolve_inside(root, args.clean_root, strict=True)
    context_dir = clean.resolve_inside(root, args.context_cache, strict=True)
    inputs: dict[Path, str] = {}
    for path in checked_manifest(canonical_dir, ("summary.json", "comparative_clean_accuracy.csv", "paired_cell_bootstrap.csv")):
        inputs[path] = "canonical clean-result reference"
    cache_names = ("summary.json", "request_identity.csv", "actual.npy", "mase_scales.npy", "frozen_thresholds.npy")
    for path in checked_manifest(context_dir, cache_names):
        inputs[path] = "hash-verified evaluation context cache"
    canonical_summary = json.loads((canonical_dir / "summary.json").read_text())
    context_summary = json.loads((context_dir / "summary.json").read_text())
    canonical_rows = read_csv(canonical_dir / "comparative_clean_accuracy.csv")
    canonical_by_method = {row["method"]: row for row in canonical_rows}
    methods = [row[0] for row in clean.METHODS]
    if methods != [row["method"] for row in canonical_rows] or len(methods) != 16:
        raise ValueError("canonical method list/order differs from the current assembler")
    if canonical_summary["model_seeds"] != list(clean.SEEDS):
        raise ValueError("canonical model seed list differs from the current assembler")
    train = neural.resolve_train_path()
    inputs[train] = "registered training trace; evaluation-context reconstruction only"
    train_hash = clean.sha256_file(train)
    if canonical_summary["registered_train_sha256"] != train_hash or any(context_summary[key] != train_hash for key in ("registered_train_sha256_before", "registered_train_sha256_after")):
        raise ValueError("canonical and context-cache training-source hashes differ")
    if context_summary["finals_test_opened"] or context_summary["smoke"]:
        raise ValueError("context cache must be the full registered training-trace holdout")
    print("Verifying cached targets, scales, thresholds and request identity against registered data.", flush=True)
    series = neural.read_training_series(train)
    arrays, dataset_report = neural.build_window_arrays(series)
    del series
    dataset = neural.CachedDataset(root=Path("<memory>"), **arrays)
    fit = dataset.indices_for_dates(neural.FIT_DATES)
    inner = dataset.indices_for_dates(neural.INNER_DATES)
    holdout = dataset.indices_for_dates(neural.HOLDOUT_DATES)
    actual = np.load(context_dir / "actual.npy", allow_pickle=False)
    scales = np.load(context_dir / "mase_scales.npy", allow_pickle=False)
    thresholds = np.load(context_dir / "frozen_thresholds.npy", allow_pickle=False)
    array_equal("actual", actual, dataset.targets[holdout])
    array_equal("mase_scales", scales, dataset.mase_scales[holdout])
    reconstructed_thresholds = sea.frozen_low_activity_thresholds(dataset.targets, dataset.target_masks, np.concatenate((fit, inner)))
    array_equal("frozen_thresholds", thresholds, reconstructed_thresholds)
    if not np.array_equal(thresholds, np.asarray(canonical_summary["frozen_thresholds"], dtype=np.float64)):
        raise ValueError("cached thresholds differ from the canonical clean analysis")
    identity_path = context_dir / "request_identity.csv"
    if clean.sha256_file(identity_path) != context_summary["array_contract"]["request_identity_sha256"]:
        raise ValueError("context-cache identity hash mismatch")
    identity = read_csv(identity_path)
    if len(identity) != len(holdout) or len(holdout) != 5110 or dataset_report != canonical_summary["dataset_report"]:
        raise ValueError("dataset identity/count report changed")
    for position, (row, index) in enumerate(zip(identity, holdout)):
        expected = {"holdout_position": position, "dataset_index": int(index),
                    "target_start_hour": int(dataset.target_start_hours[index]),
                    "history_end_hour": int(dataset.history_end_hours[index])}
        if any(int(row[key]) != value for key, value in expected.items()) or row["cell"] != str(dataset.cells[index]):
            raise ValueError(f"request identity mismatch at {position}")
        if row["target_start"] != neural.timestamp_from_hour(expected["target_start_hour"]).isoformat(sep=" ") or row["history_end"] != neural.timestamp_from_hour(expected["history_end_hour"]).isoformat(sep=" "):
            raise ValueError(f"request timestamp mismatch at {position}")
    cells = np.asarray(dataset.cells[holdout]).astype(str)
    roots = {name: clean.resolve_inside(root, value, strict=True) for name, value in canonical_summary["sources"].items() if name in {"sea", "neural_clean", "neural_mixed", "grud", "standard_stat", "traffic_only_73d"}}
    predictions: dict[str, np.ndarray] = {}
    sources: dict[str, list[str]] = {}
    fixed = roots["sea"] / "baselines/A0_fixed.npy"
    predictions["A0_fixed"] = clean.load_prediction(fixed, actual.shape)
    inputs[fixed] = "deterministic fixed-mixture prediction"
    sources["A0_fixed"] = [str(fixed.relative_to(root))]
    ensemble_specs = {name: (roots["sea"], name) for name in methods if name.startswith("A") and name != "A0_fixed"}
    ensemble_specs.update(dlinear_clean=(roots["neural_clean"], "dlinear"), patchtst_clean=(roots["neural_clean"], "patchtst"),
                          dlinear_aug=(roots["neural_mixed"], "dlinear"), patchtst_aug=(roots["neural_mixed"], "patchtst"),
                          grud_direct_aug=(roots["grud"], "grud_direct"))
    for name, (directory, model) in ensemble_specs.items():
        predictions[name], paths = clean.ensemble(directory, model, actual.shape)
        sources[name] = [str(path.relative_to(root)) for path in paths]
        for path in paths:
            inputs[path] = f"{name}: frozen raw prediction for one model seed"
    for name, source in (("standard_stat", "standard_stat"), ("original_wlcr", "traffic_only_73d")):
        predictions[name], prediction_path, order_path = clean.reorder_tree_prediction(roots[source], dataset, holdout, actual.shape)
        inputs[prediction_path] = f"{name}: frozen single-model raw predictions"
        inputs[order_path] = f"{name}: cell/origin order for alignment"
        sources[name] = [str(path.relative_to(root)) for path in (prediction_path, order_path)]
    for path in (Path(__file__).resolve(), Path(clean.__file__).resolve(), Path(neural.__file__).resolve(), Path(sea.__file__).resolve()):
        inputs[path] = "analysis or reused metric/identity implementation"
    input_records = [fingerprint(path, root, inputs[path]) for path in sorted(inputs)]
    del dataset, arrays
    prediction_list = [predictions[method] for method in methods]
    print("Checking all 16 four-metric point estimates and aggregating whole-cell sufficient statistics.", flush=True)
    point = np.stack([metric_vector(actual, prediction, scales, cells, thresholds) for prediction in prediction_list])
    reference = np.asarray([[float(canonical_by_method[method][metric]) for metric in METRICS] for method in methods])
    np.testing.assert_allclose(point, reference, rtol=0, atol=ATOL)
    stats, clusters, excluded = sufficient_statistics(actual, scales, cells, thresholds, prediction_list)
    if len(clusters) != 727:
        raise ValueError(f"expected the existing 727-cluster population, found {len(clusters)}")
    point_from_stats = metrics_from_counts(stats, np.ones((1, len(clusters)), dtype=np.float64))[0]
    np.testing.assert_allclose(point_from_stats, point, rtol=0, atol=ATOL)
    rng = np.random.default_rng(args.seed)
    # This row-major sequence matches repeated rng.integers calls in the
    # existing cell_cluster_bootstrap_wape_delta implementation.
    samples = rng.integers(0, len(clusters), size=(args.replicates, len(clusters)))
    counts = np.zeros(samples.shape, dtype=np.float64)
    np.add.at(counts, (np.arange(args.replicates)[:, None], samples), 1.0)
    draws = metrics_from_counts(stats, counts)
    intervals = np.quantile(draws, (0.025, 0.975), axis=0, method="linear")
    print("Validating bootstrap draws against repeated raw requests for every method.", flush=True)
    request_positions = [np.flatnonzero(cells == cell) for cell in clusters]
    validation_ids = sorted(set((0, min(1, args.replicates - 1), args.replicates - 1)))
    raw_validation = []
    for replicate in validation_ids:
        selection = np.concatenate([request_positions[index] for index in samples[replicate]])
        expected = np.stack([metric_vector(actual[selection], prediction[selection], scales[selection], cells[selection], thresholds) for prediction in prediction_list])
        np.testing.assert_allclose(draws[replicate], expected, rtol=0, atol=ATOL)
        raw_validation.append({"replicate": replicate, "requests_including_duplicate_cells": len(selection),
                               "methods_validated": len(methods), "max_absolute_error": float(np.max(np.abs(draws[replicate] - expected)))})
    paired_validation = []
    if args.replicates == 5000 and args.seed == 42:
        primary = methods.index(clean.PRIMARY)
        for row in read_csv(canonical_dir / "paired_cell_bootstrap.csv"):
            baseline = methods.index(row["baseline"])
            delta = draws[:, primary, 0] - draws[:, baseline, 0]
            actual_pair = np.asarray([point[primary, 0] - point[baseline, 0], *np.quantile(delta, (0.025, 0.975), method="linear")])
            expected_pair = np.asarray([float(row[key]) for key in ("delta_proposed_minus_baseline", "ci_low", "ci_high")])
            np.testing.assert_allclose(actual_pair, expected_pair, rtol=0, atol=ATOL)
            paired_validation.append({"baseline": row["baseline"], "max_absolute_error": float(np.max(np.abs(actual_pair - expected_pair)))})
    for record in input_records:
        path = root / str(record["path"])
        if clean.sha256_file(path) != record["sha256"]:
            raise RuntimeError(f"input changed during interval analysis: {path}")
    output.mkdir(parents=True)
    long_rows, wide_rows = [], []
    for index, (method, label, training_view) in enumerate(clean.METHODS):
        wide = dict(canonical_by_method[method])
        wide.update(in_table_iii=method in TABLE_III_METHODS, confidence_level=0.95, bootstrap_replicates=args.replicates,
                    bootstrap_seed=args.seed, cell_clusters=len(clusters))
        for metric_index, metric in enumerate(METRICS):
            lower, upper = intervals[:, index, metric_index]
            wide[f"{metric}_ci_low"] = float(lower)
            wide[f"{metric}_ci_high"] = float(upper)
            long_rows.append({"method": method, "label": label, "training_view": training_view,
                              "in_table_iii": method in TABLE_III_METHODS, "metric": metric,
                              "point": float(point[index, metric_index]), "ci_low": float(lower), "ci_high": float(upper),
                              "confidence_level": 0.95, "bootstrap_replicates": args.replicates,
                              "bootstrap_seed": args.seed, "cell_clusters": len(clusters)})
        wide_rows.append(wide)
    write_csv(output / "absolute_metric_intervals.csv", long_rows)
    write_csv(output / "comparative_clean_accuracy_with_ci.csv", wide_rows)
    np.savez_compressed(output / "bootstrap_draws.npz", draws=draws, resampled_cluster_indices=samples.astype(np.int16),
                        clusters=clusters, methods=np.asarray(methods), metrics=np.asarray(METRICS))
    np.savez_compressed(output / "cell_sufficient_statistics.npz", **stats, clusters=clusters, methods=np.asarray(methods))
    summary = {
        "schema_version": 1, "analysis": "absolute_clean_metric_cell_cluster_intervals",
        "model_training_or_inference_performed": False, "finals_test_opened": False,
        "estimand": "Metrics of the fixed five-seed raw-prediction ensemble, or fixed deterministic/single tree prediction, on the clean holdout.",
        "interpretation": "Unadjusted 95% percentile intervals describe cross-cell sampling variation conditional on the fitted models, selected configurations, fixed preprocessing, and evaluation period. They are not optimization-seed SDs, not confidence intervals for retraining, and not external-region or temporal generalization guarantees.",
        "bootstrap": {"unit": "cell", "replicates": args.replicates, "seed": args.seed, "clusters": len(clusters),
                      "shared_draws_across_all_methods_and_metrics": True, "retain_all_dates_horizons_and_indicators_per_drawn_cell": True,
                      "quantiles": [0.025, 0.975], "quantile_method": "linear", "excluded_all_missing_cells": excluded.tolist()},
        "metric_definitions": {"macro_wape": "Mean over four indicators of sampled absolute-error sum divided by sampled absolute-target sum; not mean cell WAPE and not pooled WAPE.",
                               "mase": "Mean over four indicators of sampled scaled absolute-error mean; request scales frozen, finite and >1e-12.",
                               "smape": "Mean over four indicators of sampled mean 2|y-p|/max(|y|+|p|,1e-12).",
                               "threshold_hit_score": "Mean of four strict hit rates for hourly mean relative error over all four indicators; thresholds 0.2/0.3/0.4/0.5; complete hours filtered by frozen final-training fifth percentiles."},
        "frozen_training_thresholds": thresholds.tolist(), "threshold_source": "fit-plus-inner targets (August 3--11), verified against cached and canonical values",
        "holdout_windows": len(actual), "prediction_shape": list(actual.shape), "mase_scales_shape": list(scales.shape),
        "observed_target_hours_by_indicator": np.isfinite(actual).sum(axis=(0, 1)).tolist(),
        "mase_eligible_hours_by_indicator": stats["mase_count"].sum(axis=0).astype(int).tolist(),
        "ths_eligible_hours": int(stats["ths_count"].sum()), "model_seeds": list(clean.SEEDS),
        "methods": methods, "table_iii_methods": [method for method in methods if method in TABLE_III_METHODS],
        "sources_by_method": sources, "dataset_report": dataset_report,
        "validation": {"cached_context_equals_reconstruction": True, "all_input_hashes_unchanged": True,
                       "point_max_absolute_error_vs_canonical": float(np.max(np.abs(point - reference))),
                       "sufficient_stat_point_max_absolute_error": float(np.max(np.abs(point_from_stats - point))),
                       "raw_repeated_request_checks": raw_validation, "existing_paired_wape_interval_checks": paired_validation},
        "runtime": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(), "elapsed_seconds": time.perf_counter() - started},
        "command": " ".join(sys.argv),
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (output / "input_manifest.json").write_text(json.dumps(input_records, ensure_ascii=False, indent=2) + "\n")
    manifest = [{"path": str(path.relative_to(output)), "size_bytes": path.stat().st_size, "sha256": clean.sha256_file(path)} for path in sorted(output.iterdir()) if path.is_file()]
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(long_rows)} intervals for {len(methods)} methods to {output}", flush=True)
    for method in (clean.PRIMARY, "grud_direct_aug", "A0_fixed"):
        index = methods.index(method)
        print(method, dict(zip(METRICS, [[float(point[index, k]), *intervals[:, index, k].tolist()] for k in range(len(METRICS))])), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--output", default="artifacts/reproduction/analysis/clean_metric_intervals_20261019")
    result.add_argument("--clean-root", default="artifacts/reproduction/analysis/clean")
    result.add_argument("--context-cache", default="artifacts/reproduction/analysis/traffic_only_73d_missingness")
    result.add_argument("--replicates", type=int, default=5000)
    result.add_argument("--seed", type=int, default=42)
    return result


if __name__ == "__main__":
    arguments = parser().parse_args()
    if arguments.replicates < 2:
        raise ValueError("at least two bootstrap replicates are required")
    run(arguments)
