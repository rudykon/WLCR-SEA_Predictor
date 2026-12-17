from __future__ import annotations

"""Evaluate a frozen forecast-driven, constant-day PRB planning-budget proxy.

No forecasting model is fitted, calibrated or selected here. Each action is
the exact empirical quantile minimizing asymmetric loss on all 24 predicted
hourly means. Future target masks are used only when scoring that action.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


RATIOS = (1.0, 3.0, 9.0)
METHODS = ("A6_mixed_aug", "dlinear_aug", "patchtst_aug", "grud_direct_aug")
SCENARIOS = ("clean", "block_0.20", "timeline_tail_0.20", "asynchronous_0.30",
             "block_0.50", "timeline_tail_0.50", "asynchronous_0.50")
SEEDS = (142, 143, 144, 145, 146)
NUMERATORS = ("under", "over", "shortfall_events", "planned")
METRICS = ("under_ratio", "over_ratio", "shortfall_hour_fraction", "cost", "mean_budget")
RESOURCES = ("dl_prb", "ul_prb", "macro_prb")


def constant_budget(predictions: np.ndarray, shortage_cost: float) -> np.ndarray:
    """Smallest empirical minimizer, with no access to future values or masks."""
    p = np.asarray(predictions, dtype=np.float64)
    if p.ndim != 3 or any(n == 0 for n in p.shape):
        raise ValueError("predictions must have nonempty [request,horizon,indicator] shape")
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError("predictions must be finite and nonnegative")
    if not math.isfinite(shortage_cost) or shortage_cost <= 0:
        raise ValueError("shortage_cost must be finite and positive")
    rank = math.ceil(p.shape[1] * shortage_cost / (1.0 + shortage_cost)) - 1
    return np.partition(p, rank, axis=1)[:, rank, :]


def cell_statistics(actual: np.ndarray, prediction: np.ndarray, cells: np.ndarray,
                    shortage_cost: float) -> dict[str, np.ndarray]:
    y = np.asarray(actual, dtype=np.float64)
    p = np.asarray(prediction, dtype=np.float64)
    ids = np.asarray(cells).astype(str)
    if y.shape != p.shape or y.ndim != 3 or ids.shape != (len(y),):
        raise ValueError("actual, prediction and request identities must align")
    if np.any(np.isinf(y)) or np.any(y[np.isfinite(y)] < 0):
        raise ValueError("actual must contain nonnegative observations or NaN")
    # Critically, do not use valid to choose the budget's predicted hours.
    action = constant_budget(p, shortage_cost)[:, None, :]
    valid = np.isfinite(y)
    safe_y = np.where(valid, y, 0.0)
    unique, inverse = np.unique(ids, return_inverse=True)
    values = {
        "denominator": safe_y,
        "observed_count": valid,
        "under": np.where(valid, np.maximum(safe_y - action, 0.0), 0.0),
        "over": np.where(valid, np.maximum(action - safe_y, 0.0), 0.0),
        "shortfall_events": valid & (safe_y > action),
        "planned": np.where(valid, np.broadcast_to(action, y.shape), 0.0),
    }
    result = {"cells": unique}
    for name, array in values.items():
        out = np.zeros((len(unique), y.shape[2]), dtype=np.float64)
        np.add.at(out, inverse, np.sum(array, axis=1, dtype=np.float64))
        result[name] = out
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scored(numerator: np.ndarray, denominator: np.ndarray, count: np.ndarray,
           ratios: np.ndarray) -> np.ndarray:
    """Numerator [replicate, row, direction, component] -> five metrics."""
    if np.any(denominator <= 0) or np.any(count <= 0):
        raise ValueError("every resample must contain observable positive PRB use")
    under = numerator[..., 0] / denominator[:, None, :]
    over = numerator[..., 1] / denominator[:, None, :]
    event = numerator[..., 2] / count[:, None, :]
    planned = numerator[..., 3] / count[:, None, :]
    cost = ratios[None, :, None] * under + over
    values = np.stack((under, over, event, cost, planned), axis=-1)
    return np.concatenate((values, values.mean(axis=2, keepdims=True)), axis=2)


def run(args: argparse.Namespace) -> None:
    cache = args.cache.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((output / "protocol.json").read_text())
    if protocol["shortage_to_surplus_cost_ratios"] != list(RATIOS):
        raise ValueError("analysis differs from the pre-analysis protocol")
    records = csv_rows(cache / "predictions.csv")
    indexed = {(r["method"], r["scenario"], int(r["corruption_seed"])): r for r in records}
    expected = {(m, s, k) for m in METHODS for s in SCENARIOS for k in SEEDS}
    if len(records) != len(indexed) or set(indexed) != expected:
        raise ValueError("prediction index must contain all 140 unique aligned views")
    manifest = json.loads((cache / "manifest.json").read_text())
    entries = manifest["files"] if isinstance(manifest, dict) else manifest
    registered = {r["path"]: r for r in entries}
    needed = {"actual.npy", "cells.npy", "request_identity.csv", "predictions.csv"}
    needed.update(r["prediction_file"] for r in records)
    input_records = []
    for rel in sorted(needed):
        path = (cache / rel).resolve(strict=True)
        if not path.is_relative_to(cache) or rel not in registered:
            raise ValueError(f"unregistered or escaping cache input: {rel}")
        digest = sha256(path)
        if digest != registered[rel]["sha256"]:
            raise ValueError(f"cache fingerprint mismatch: {rel}")
        input_records.append({"path": rel, "sha256": digest, "size_bytes": path.stat().st_size})
    y_all = np.load(cache / "actual.npy", allow_pickle=False)
    ids = np.load(cache / "cells.npy", allow_pickle=False).astype(str)
    identity = csv_rows(cache / "request_identity.csv")
    if y_all.shape != (5110, 24, 4) or len(identity) != len(ids) or len(ids) != len(y_all):
        raise ValueError("unexpected paper request population")
    for i, row in enumerate(identity):
        if row["cell"] != ids[i] or int(row["holdout_position"]) != i:
            raise ValueError("request identity order differs from target array")
    y = np.asarray(y_all[:, :, (2, 3)], dtype=np.float64)
    labels, numerators, per_seed = [], [], []
    ref = None
    for scenario in SCENARIOS:
        for method in METHODS:
            # Cache repeated masks' sufficient statistics while retaining five
            # entries in the fixed-mask expectation, including deterministic tail.
            local = {}
            for ratio in RATIOS:
                views = []
                for seed in SEEDS:
                    record = indexed[method, scenario, seed]
                    key = (record["prediction_file"], ratio)
                    if key not in local:
                        path = cache / record["prediction_file"]
                        if sha256(path) != record["prediction_sha256"]:
                            raise ValueError("prediction index fingerprint mismatch")
                        pred = np.load(path, allow_pickle=False)
                        if pred.shape != y_all.shape:
                            raise ValueError("prediction/target shape mismatch")
                        local[key] = cell_statistics(y, pred[:, :, (2, 3)], ids, ratio)
                    stats = local[key]
                    if ref is None:
                        ref = {k: stats[k] for k in ("cells", "denominator", "observed_count")}
                    for name in ref:
                        if not np.array_equal(ref[name], stats[name]):
                            raise ValueError("model or mask changes the scoring population")
                    numer = np.stack([stats[k] for k in NUMERATORS], axis=-1)
                    views.append(numer)
                    point = scored(numer.sum(axis=0)[None, None], ref["denominator"].sum(axis=0)[None],
                                   ref["observed_count"].sum(axis=0)[None], np.asarray([ratio]))[0, 0]
                    for q, resource in enumerate(RESOURCES):
                        per_seed.append({"method": method, "scenario": scenario, "shortage_cost": ratio,
                                         "corruption_seed": seed, "resource": resource,
                                         **dict(zip(METRICS, point[q].tolist()))})
                labels.append((scenario, method, ratio))
                numerators.append(np.mean(views, axis=0, dtype=np.float64))
        print(f"aggregated {scenario}", flush=True)
    numerator = np.stack(numerators)
    eligible = np.any(ref["observed_count"] > 0, axis=1)
    if np.any(ref["denominator"][~eligible]) or np.any(numerator[:, ~eligible]):
        raise ValueError("excluded cells contribute to a score")
    cells = ref["cells"][eligible]
    numerator = numerator[:, eligible]
    denominator = ref["denominator"][eligible]
    count = ref["observed_count"][eligible]
    ratios = np.asarray([x[2] for x in labels])
    point = scored(numerator.sum(axis=1)[None], denominator.sum(axis=0)[None],
                   count.sum(axis=0)[None], ratios)[0]
    rng = np.random.default_rng(args.seed)
    counts = np.zeros((args.replicates, len(cells)), dtype=np.float64)
    for i in range(args.replicates):
        counts[i] = np.bincount(rng.integers(0, len(cells), size=len(cells)), minlength=len(cells))
    flat = numerator.transpose(1, 0, 2, 3).reshape(len(cells), -1)
    total = (counts @ flat).reshape(args.replicates, len(labels), 2, len(NUMERATORS))
    boot = scored(total, counts @ denominator, counts @ count, ratios)
    lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
    rows = []
    for i, (scenario, method, ratio) in enumerate(labels):
        for q, resource in enumerate(RESOURCES):
            row = {"method": method, "scenario": scenario, "shortage_cost": ratio, "resource": resource}
            for k, metric in enumerate(METRICS):
                row.update({metric: point[i, q, k], metric + "_ci_low": lower[i, q, k],
                            metric + "_ci_high": upper[i, q, k]})
            rows.append(row)
    by_label = {key: i for i, key in enumerate(labels)}
    paired, degradation, paired_degradation = [], [], []
    for scenario in SCENARIOS:
        for ratio in RATIOS:
            wi = by_label[scenario, METHODS[0], ratio]
            wc = by_label["clean", METHODS[0], ratio]
            for method in METHODS:
                mi, ci = by_label[scenario, method, ratio], by_label["clean", method, ratio]
                for q, resource in enumerate(RESOURCES):
                    d = point[mi, q, 3] - point[ci, q, 3]
                    sample = boot[:, mi, q, 3] - boot[:, ci, q, 3]
                    lo, hi = np.quantile(sample, [0.025, 0.975])
                    degradation.append({"method": method, "scenario": scenario, "shortage_cost": ratio,
                                        "resource": resource, "cost_increase_from_clean": d,
                                        "ci_low": lo, "ci_high": hi})
                if method == METHODS[0]:
                    continue
                for q, resource in enumerate(RESOURCES):
                    for k, metric in enumerate(METRICS):
                        sample = boot[:, wi, q, k] - boot[:, mi, q, k]
                        lo, hi = np.quantile(sample, [0.025, 0.975])
                        base = point[mi, q, k]
                        paired.append({"proposed": METHODS[0], "baseline": method, "scenario": scenario,
                                       "shortage_cost": ratio, "resource": resource, "metric": metric,
                                       "proposed_value": point[wi, q, k], "baseline_value": base,
                                       "difference": point[wi, q, k] - base, "ci_low": lo, "ci_high": hi,
                                       "relative_difference_percent": 100 * (point[wi, q, k] - base) / base if base else None})
                    sample = (boot[:, wi, q, 3] - boot[:, wc, q, 3]) - (boot[:, mi, q, 3] - boot[:, ci, q, 3])
                    lo, hi = np.quantile(sample, [0.025, 0.975])
                    paired_degradation.append({"proposed": METHODS[0], "baseline": method, "scenario": scenario,
                                               "shortage_cost": ratio, "resource": resource,
                                               "difference_in_cost_increase": (point[wi, q, 3]-point[wc, q, 3])-(point[mi, q, 3]-point[ci, q, 3]),
                                               "ci_low": lo, "ci_high": hi})
    for name, values in (("scores.csv", rows), ("scores_by_mask.csv", per_seed),
                         ("paired_metrics.csv", paired), ("degradation.csv", degradation),
                         ("paired_degradation.csv", paired_degradation)):
        write_csv(output / name, values)
    np.savez_compressed(output / "cell_statistics.npz", cells=cells, numerator=numerator,
                        denominator=denominator, observed_count=count, labels=np.asarray(labels, dtype=str))
    summary = {
        "task": protocol["task"], "requests": len(y), "forecast_hours": int(y.shape[0]*y.shape[1]),
        "observed_hours_per_direction": count.sum(axis=0).astype(int).tolist(),
        "cell_clusters": len(cells), "excluded_cells_without_observations": ref["cells"][~eligible].tolist(),
        "bootstrap_replicates": args.replicates, "bootstrap_seed": args.seed,
        "bootstrap_counts_sha256": hashlib.sha256(counts.astype(np.int32).tobytes()).hexdigest(),
        "models": list(METHODS), "scenarios": list(SCENARIOS), "cost_ratios": list(RATIOS),
        "raw_cache_manifest_sha256": sha256(cache / "manifest.json"),
        "protocol_sha256": sha256(output / "protocol.json"), "analysis_script_sha256": sha256(Path(__file__)),
        "scope": protocol["limits"],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "input_manifest.json").write_text(json.dumps(input_records, indent=2) + "\n")
    files = [output / name for name in ("scores.csv", "scores_by_mask.csv", "paired_metrics.csv", "degradation.csv",
                                       "paired_degradation.csv", "cell_statistics.npz", "summary.json", "input_manifest.json", "protocol.json")]
    (output / "manifest.json").write_text(json.dumps([
        {"path": p.name, "sha256": sha256(p), "size_bytes": p.stat().st_size} for p in files
    ], indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/reproduction/analysis/downstream_prb_20261019/prediction_cache"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/reproduction/analysis/downstream_prb_20261019"))
    parser.add_argument("--replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.replicates < 2:
        parser.error("at least two bootstrap replicates required")
    run(args)
