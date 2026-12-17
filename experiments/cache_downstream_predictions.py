from __future__ import annotations

"""Cache frozen, matched downstream forecasts without training or policy tuning.

Only the registered training trace and existing reproduction assets are read.
Run --stage benchmark first, then --stage run. Each GPU worker owns one model
subdirectory; existing predictions are reused only after hashes, identity,
mask provenance, and the original four-indicator WAPE checks pass again.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from experiments import analyze_missingness_robustness as source
from experiments import analyze_model_comparisons as comparisons
from experiments import missingness_protocol as missingness
from experiments import train_neural_baselines as neural
from experiments import train_wlcr_sea as runner
from experiments import wlcr_sea_model as sea

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/reproduction/analysis/downstream_prb_20261019/prediction_cache"
OLD = ROOT / "artifacts/reproduction/analysis/missingness"
TREE = ROOT / "artifacts/reproduction/analysis/traffic_only_73d_missingness"
MODELS = {
    "A6_mixed_aug": ("artifacts/reproduction/wlcr_sea", "A6_mixed_aug"),
    "dlinear_aug": ("artifacts/reproduction/neural_baselines/mixed", "dlinear"),
    "patchtst_aug": ("artifacts/reproduction/neural_baselines/mixed", "patchtst"),
    "grud_direct_aug": ("artifacts/reproduction/neural_baselines/grud_mixed", "grud_direct"),
}
SCENARIOS = (("mcar", 0.0), ("block", 0.2), ("recent_tail", 0.2),
             ("asynchronous", 0.3), ("block", 0.5), ("recent_tail", 0.5),
             ("asynchronous", 0.5))
SEEDS = (142, 143, 144, 145, 146)
TOLERANCE = source.ORIGINAL_METRIC_ABS_TOLERANCE


def sha(path: Path) -> str:
    return runner.sha256_file(path)


def record(path: Path) -> dict:
    return {"path": str(path.relative_to(ROOT)), "size_bytes": path.stat().st_size,
            "sha256": sha(path)}


def canonical_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def log(path: Path, event: str, **fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "event": event, **fields}
    with path.open("a") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True), flush=True)


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_array(path: Path, values: np.ndarray) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = np.load(path, allow_pickle=False)
        same = (existing.shape == values.shape and existing.dtype == values.dtype)
        same = same and (np.array_equal(existing, values, equal_nan=True)
                         if values.dtype.kind in "fc" else np.array_equal(existing, values))
        if not same:
            raise ValueError(f"existing array differs from regenerated data: {path}")
    else:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with temporary.open("wb") as handle:
            np.save(handle, values, allow_pickle=False)
        temporary.replace(path)
    return {**record(path), "shape": list(values.shape), "dtype": str(values.dtype)}


def verify_record(item: dict) -> Path:
    path = (ROOT / item["path"]).resolve(strict=True)
    if not path.is_relative_to(ROOT) or path.stat().st_size != item["size_bytes"] or sha(path) != item["sha256"]:
        raise ValueError(f"provenance mismatch: {path}")
    return path


def expected_metrics() -> dict:
    rows = csv_rows(OLD / "comparative_missingness_per_indicator_by_seed.csv")
    lookup = {}
    selected = {source.scenario_name(m, r) for m, r in SCENARIOS}
    for row in rows:
        if row["method"] not in MODELS or row["scenario"] not in selected:
            continue
        key = (row["method"], row["scenario"], int(row["corruption_seed"]), row["indicator"])
        if key in lookup:
            raise ValueError(f"duplicate old metric key: {key}")
        lookup[key] = row
    if len(lookup) != 4 * 7 * 5 * 4:
        raise ValueError(f"incomplete original metric reference: {len(lookup)}")
    return lookup


def prepare() -> dict:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    log(OUTPUT / "progress.jsonl", "prepare_started")
    dataset, dataset_report, train_path = comparisons.dataset_from_registered_train()
    if train_path.resolve() != (ROOT / "data/train_data.csv").resolve():
        raise ValueError("only registered train data are permitted")
    train_record = record(train_path)
    old_summary = read_json(OLD / "summary.json")
    if train_record["sha256"] != old_summary["registered_train_sha256_before"]:
        raise ValueError("registered train hash differs from original robustness run")
    holdout = dataset.indices_for_dates(neural.HOLDOUT_DATES)
    if len(holdout) != 5110:
        raise ValueError(f"expected full 5110 holdout requests, found {len(holdout)}")
    identity = list(source.expected_identity_rows(dataset, holdout))
    if identity != csv_rows(TREE / "request_identity.csv"):
        raise ValueError("request identities differ from 73D reference")
    identity_path = OUTPUT / "request_identity.csv"
    if identity_path.exists():
        if csv_rows(identity_path) != identity:
            raise ValueError("existing request identity differs")
    else:
        with identity_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=source.IDENTITY_COLUMNS)
            writer.writeheader()
            writer.writerows(identity)
    actual = np.asarray(dataset.targets[holdout], dtype=np.float32)
    if not np.array_equal(actual, np.load(TREE / "actual.npy", allow_pickle=False), equal_nan=True):
        raise ValueError("targets differ from original matched artifact")
    input_arrays = {
        "actual": actual, "cells": np.asarray(dataset.cells[holdout]).astype(str),
        "target_masks": np.asarray(dataset.target_masks[holdout], dtype=np.uint8),
        "x_values": np.asarray(dataset.x_values[holdout], dtype=np.float32),
        "x_masks": np.asarray(dataset.x_masks[holdout], dtype=np.uint8),
        "history_end_hours": np.asarray(dataset.history_end_hours[holdout]),
        "target_start_hours": np.asarray(dataset.target_start_hours[holdout]),
        "dataset_indices": holdout,
    }
    inputs = {name: write_array(OUTPUT / f"{name}.npy", value) for name, value in input_arrays.items()}
    if not np.array_equal(input_arrays["target_masks"].astype(bool), np.isfinite(actual)):
        raise ValueError("target mask/finite-target mismatch")
    mask_rows = {(row["scenario"], int(row["corruption_seed"])): row
                 for row in csv_rows(TREE / "mask_hashes.csv")}
    metric_lookup = expected_metrics()
    mask_items = []
    for mechanism, rate in SCENARIOS:
        scenario = source.scenario_name(mechanism, rate)
        for seed in SEEDS:
            extra = missingness.global_corruption_mask(
                input_arrays["cells"], input_arrays["history_end_hours"],
                mechanism=mechanism, requested_rate=rate, seed=seed)
            mask_hash = source.hash_mask(extra)
            old = mask_rows[(scenario, seed)]
            old_path = TREE / old["mask_file"]
            old_array = np.load(old_path, allow_pickle=False)
            if mask_hash != old["mask_sha256"] or not np.array_equal(extra, old_array):
                raise ValueError(f"mask differs from 73D asset: {scenario}/{seed}")
            for model in MODELS:
                for indicator in sea.METRIC_NAMES:
                    row = metric_lookup[(model, scenario, seed, indicator)]
                    if row["mask_sha256"] != mask_hash:
                        raise ValueError("old matched metric mask hash differs")
            cache_record = write_array(OUTPUT / "masks" / f"{mask_hash}.npy", np.asarray(extra, dtype=np.uint8))
            mask_items.append({"scenario": scenario, "mechanism": mechanism,
                               "requested_rate": rate, "corruption_seed": seed,
                               "mask_sha256": mask_hash, "cache": cache_record,
                               "reference": record(old_path)})
    model_assets = {}
    for model, (folder, stem) in MODELS.items():
        base = ROOT / folder
        checkpoints = [record(base / "models" / f"{stem}_seed{s}.pt") for s in source.MODEL_SEEDS]
        if checkpoints != old_summary["models"][model]:
            raise ValueError(f"checkpoints differ from original robustness run: {model}")
        clean = [record(base / "worker_predictions" / f"{stem}_seed{s}.npy") for s in source.MODEL_SEEDS]
        model_assets[model] = {"checkpoint_root": folder, "stem": stem,
                               "checkpoints": checkpoints, "clean_predictions": clean}
    sources = [Path(__file__).resolve(), Path(source.__file__).resolve(),
               Path(comparisons.__file__).resolve(), Path(missingness.__file__).resolve(),
               Path(runner.__file__).resolve(), Path(neural.__file__).resolve(),
               Path(sea.__file__).resolve(), OLD / "summary.json",
               OLD / "comparative_missingness_per_indicator_by_seed.csv",
               TREE / "request_identity.csv", TREE / "actual.npy", TREE / "mask_hashes.csv"]
    protocol = {"schema_version": 1, "train": train_record, "sources": [record(p) for p in sources],
                "inputs": inputs, "request_identity": record(identity_path), "models": model_assets,
                "masks": mask_items, "model_seeds": list(source.MODEL_SEEDS),
                "corruption_seeds": list(SEEDS), "shape": [5110, 24, 4],
                "prediction_scale": "raw; each member inverse-transformed and floored before arithmetic mean",
                "execution": {"torch": str(torch.__version__), "numpy": np.__version__,
                              "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                              "deterministic_algorithms": True, "batch_size": 256},
                "wape_absolute_tolerance": TOLERANCE,
                "clean_replay_absolute_tolerance": source.CLEAN_REPLAY_ABS_TOLERANCE,
                "reuse_rule": "only identical validated mask array hashes within the same frozen ensemble",
                "finals_test_opened": False, "training_performed": False}
    protocol["fingerprint"] = canonical_hash(protocol)
    protocol_path = OUTPUT / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError("existing cache protocol differs; refusing to mix sources")
    write_json(protocol_path, protocol)
    write_json(OUTPUT / "dataset_report.json", dataset_report)
    if sha(train_path) != train_record["sha256"]:
        raise ValueError("training trace changed during preparation")
    log(OUTPUT / "progress.jsonl", "prepare_complete", requests=5110, masks=len(mask_items),
        unique_masks=len({x["mask_sha256"] for x in mask_items}), fingerprint=protocol["fingerprint"])
    return protocol


def validate_prediction(prediction: np.ndarray, actual: np.ndarray, model: str, item: dict, lookup: dict) -> dict:
    if prediction.shape != actual.shape or prediction.dtype != np.float32:
        raise ValueError("invalid prediction shape/dtype")
    if not np.isfinite(prediction).all() or np.any(prediction <= 0):
        raise ValueError("prediction contains nonfinite or nonpositive values")
    checks = []
    for q, indicator in enumerate(sea.METRIC_NAMES):
        valid = np.isfinite(actual[..., q])
        y = actual[..., q][valid].astype(np.float64)
        p = prediction[..., q][valid].astype(np.float64)
        value = float(np.abs(y - p).sum() / max(np.abs(y).sum(), 1e-12))
        old = lookup[(model, item["scenario"], item["corruption_seed"], indicator)]
        error = abs(value - float(old["wape"]))
        if error > TOLERANCE or old["mask_sha256"] != item["mask_sha256"]:
            raise ValueError(f"WAPE/mask replay mismatch: {model}/{item['scenario']}/{indicator}: {error}")
        checks.append({"indicator": indicator, "wape": value, "reference_wape": float(old["wape"]),
                       "absolute_difference": error, "passed": True})
    return {"per_indicator": checks, "maximum_absolute_difference": max(x["absolute_difference"] for x in checks)}


def worker(args) -> None:
    torch.set_num_threads(1)
    runner.set_seed(42)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    protocol = read_json(OUTPUT / "protocol.json")
    model = args.worker
    worker_dir = OUTPUT / "workers" / model
    worker_dir.mkdir(parents=True, exist_ok=True)
    progress = worker_dir / "progress.jsonl"
    for item in protocol["sources"] + [protocol["train"], protocol["request_identity"]]:
        verify_record(item)
    assets = protocol["models"][model]
    for item in assets["checkpoints"] + assets["clean_predictions"]:
        verify_record(item)
    inputs = {name: np.load(verify_record(item), mmap_mode="r", allow_pickle=False)
              for name, item in protocol["inputs"].items()}
    dataset = SimpleNamespace(x_values=inputs["x_values"], x_masks=inputs["x_masks"])
    actual = np.asarray(inputs["actual"])
    indices = np.arange(len(actual))
    lookup = expected_metrics()
    root = ROOT / assets["checkpoint_root"]
    clean = source.load_clean_ensemble(root, assets["stem"], actual.shape)
    if model == "A6_mixed_aug":
        models, prior, _ = source.load_a6_ensemble(ROOT, root, device)
        normalization = None
    else:
        models, normalization, _ = source.load_augmented_neural_ensemble(ROOT, root, assets["stem"], device)
        prior = None

    def infer(extra: np.ndarray, subset: np.ndarray = indices) -> np.ndarray:
        if model == "A6_mixed_aug":
            _, tensors = runner.make_eval_tensors(dataset, subset, prior, additional_missing=extra[subset])
            return source.predict_sea_ensemble(models, tensors, device, args.batch_size)
        values, masks = source.shared_neural_request_view(dataset, subset, extra[subset])
        tensors = source.normalized_neural_inputs(values, masks, normalization)
        return source.predict_neural_ensemble(models, tensors, normalization, device, args.batch_size)

    clean_item = protocol["masks"][0]
    extra_clean = np.load(verify_record(clean_item["cache"]), allow_pickle=False)
    log(progress, "models_loaded", model=model, gpu=args.gpu, stage=args.stage)
    if args.stage == "benchmark":
        infer(extra_clean, indices[:32])
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        predicted = infer(extra_clean, indices[:256])
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - started
        error = float(np.max(np.abs(predicted.astype(np.float64) - clean[:256].astype(np.float64))))
        if not np.isfinite(error) or error > source.CLEAN_REPLAY_ABS_TOLERANCE:
            raise ValueError(f"small clean replay failed: {error}")
        unique = len({x["mask_sha256"] for x in protocol["masks"]})
        report = {"model": model, "gpu": args.gpu, "requests": 256, "seconds": seconds,
                  "clean_maximum_difference": error, "estimated_full_cache_seconds": seconds * len(actual) / 256 * unique,
                  "unique_inference_views_including_clean": unique, "protocol_fingerprint": protocol["fingerprint"]}
        write_json(worker_dir / "benchmark.json", report)
        log(progress, "benchmark_complete", **report)
        return
    started = time.perf_counter()
    replay = infer(extra_clean)
    replay_error = float(np.max(np.abs(replay.astype(np.float64) - clean.astype(np.float64))))
    if not np.isfinite(replay_error) or replay_error > source.CLEAN_REPLAY_ABS_TOLERANCE:
        raise ValueError(f"full clean replay failed: {model}: {replay_error}")
    write_json(worker_dir / "clean_replay.json", {"model": model, "requests": len(actual),
               "maximum_absolute_difference": replay_error, "tolerance": source.CLEAN_REPLAY_ABS_TOLERANCE,
               "seconds": time.perf_counter() - started, "protocol_fingerprint": protocol["fingerprint"],
               "cache_uses_existing_clean_member_predictions": True, "passed": True})
    log(progress, "clean_replay_passed", model=model, maximum_difference=replay_error)
    by_mask = {clean_item["mask_sha256"]: (clean, "existing_clean_five_seed_arrays")}
    records = []
    for item in protocol["masks"]:
        tick = time.perf_counter()
        cache_mask = np.load(verify_record(item["cache"]), allow_pickle=False)
        verify_record(item["reference"])
        if source.hash_mask(cache_mask) != item["mask_sha256"]:
            raise ValueError("cache mask data hash mismatch")
        path = OUTPUT / "predictions" / model / f"{item['scenario']}_seed{item['corruption_seed']}.npy"
        meta_path = path.with_suffix(".json")
        expected = {"model": model, "scenario": item["scenario"], "corruption_seed": item["corruption_seed"],
                    "mask_sha256": item["mask_sha256"], "protocol_fingerprint": protocol["fingerprint"]}
        if path.exists() or meta_path.exists():
            if not path.exists() or not meta_path.exists():
                raise ValueError(f"incomplete prediction/metadata pair: {path}")
            metadata = read_json(meta_path)
            if any(metadata.get(k) != v for k, v in expected.items()):
                raise ValueError(f"existing prediction metadata mismatch: {path}")
            verified_path = verify_record(metadata["prediction"])
            if verified_path != path.resolve():
                raise ValueError(f"prediction metadata points to a different file: {path}")
            prediction = np.load(verified_path, allow_pickle=False)
            origin = "hash_verified_resume"
        elif item["mask_sha256"] in by_mask:
            prediction, origin = by_mask[item["mask_sha256"]]
        else:
            prediction = infer(cache_mask)
            origin = "frozen_gpu_inference"
        metrics = validate_prediction(prediction, actual, model, item, lookup)
        prediction_record = write_array(path, prediction)
        metadata = {**expected, "prediction": prediction_record, "wape_validation": metrics,
                    "prediction_source": origin, "request_identity_sha256": protocol["request_identity"]["sha256"]}
        write_json(meta_path, metadata)
        by_mask[item["mask_sha256"]] = (prediction, str(path.relative_to(ROOT)))
        records.append(metadata)
        log(progress, "prediction_complete", **expected, completed=len(records), total=35,
            seconds=time.perf_counter() - tick, maximum_wape_difference=metrics["maximum_absolute_difference"],
            prediction_source=origin)
    write_json(worker_dir / "summary.json", {"model": model, "protocol_fingerprint": protocol["fingerprint"],
               "records": records, "clean_replay_passed": True, "completed": len(records)})
    log(progress, "worker_complete", model=model, completed=len(records))


def run_workers(args, protocol: dict) -> None:
    devices = tuple(int(v) for v in args.gpus.split(","))
    if len(devices) != 4 or len(set(devices)) != 4:
        raise ValueError("four distinct GPU ids are required")
    jobs = []
    for model, gpu in zip(MODELS, devices):
        directory = OUTPUT / "workers" / model
        directory.mkdir(parents=True, exist_ok=True)
        handle = (directory / f"{args.stage}.log").open("a")
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        command = [sys.executable, "-m", "experiments.cache_downstream_predictions", "--worker", model,
                   "--gpu", str(gpu), "--stage", args.stage, "--batch-size", str(args.batch_size)]
        process = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, env=environment)
        jobs.append((model, process, handle))
    last = {}
    try:
        while jobs:
            for model, process, handle in jobs[:]:
                progress = OUTPUT / "workers" / model / "progress.jsonl"
                if progress.exists():
                    lines = progress.read_text().splitlines()
                    latest = lines[-1] if lines else ""
                    if latest and last.get(model) != latest:
                        message = json.loads(latest)
                        log(OUTPUT / "progress.jsonl", "worker_progress", model=model, progress=message)
                        last[model] = latest
                code = process.poll()
                if code is not None:
                    handle.close()
                    jobs.remove((model, process, handle))
                    if code:
                        raise RuntimeError(f"{model} failed ({code}); see workers/{model}/{args.stage}.log")
            if jobs:
                time.sleep(2)
    finally:
        for _, process, handle in jobs:
            if process.poll() is None:
                process.terminate()
            handle.close()
    if args.stage == "benchmark":
        reports = [read_json(OUTPUT / "workers" / model / "benchmark.json") for model in MODELS]
        write_json(OUTPUT / "benchmark.json", reports)
        log(OUTPUT / "progress.jsonl", "benchmark_complete", reports=reports)
        return
    predictions = []
    for model in MODELS:
        summary = read_json(OUTPUT / "workers" / model / "summary.json")
        if summary["protocol_fingerprint"] != protocol["fingerprint"] or summary["completed"] != 35:
            raise ValueError("worker summary incomplete or stale")
        for item in summary["records"]:
            verify_record(item["prediction"])
            predictions.append(item)
    if len(predictions) != 140:
        raise ValueError("expected 140 validated prediction entries")
    for item in protocol["sources"] + [protocol["train"]]:
        verify_record(item)
    write_json(OUTPUT / "prediction_index.json", predictions)
    with (OUTPUT / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("method", "scenario", "corruption_seed",
                               "prediction_file", "prediction_sha256", "mask_sha256"))
        writer.writeheader()
        for item in predictions:
            writer.writerow({"method": item["model"], "scenario": item["scenario"],
                             "corruption_seed": item["corruption_seed"],
                             "prediction_file": str((ROOT / item["prediction"]["path"]).relative_to(OUTPUT)),
                             "prediction_sha256": item["prediction"]["sha256"],
                             "mask_sha256": item["mask_sha256"]})
    summary = {"schema_version": 1, "status": "complete", "protocol_fingerprint": protocol["fingerprint"],
               "requests": 5110, "models": list(MODELS), "scenarios": 7, "corruption_seeds": list(SEEDS),
               "predictions": len(predictions), "wape_checks": 560,
               "maximum_wape_difference": max(x["wape_validation"]["maximum_absolute_difference"] for x in predictions),
               "clean_replay": {m: read_json(OUTPUT / "workers" / m / "clean_replay.json") for m in MODELS},
               "finals_test_opened": False, "training_performed": False}
    write_json(OUTPUT / "summary.json", summary)
    log(OUTPUT / "progress.jsonl", "cache_complete", **summary)
    files = [{**record(path), "path": str(path.relative_to(OUTPUT))} for path in sorted(OUTPUT.rglob("*"))
             if path.is_file() and path.name != "manifest.json"]
    write_json(OUTPUT / "manifest.json", {"protocol_fingerprint": protocol["fingerprint"], "files": files})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "benchmark", "run"), default="run")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--batch-size", type=int, choices=(256,), default=256)
    parser.add_argument("--worker", choices=tuple(MODELS))
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch size must be positive")
    if args.worker:
        worker(args)
    else:
        protocol = prepare()
        if args.stage != "prepare":
            run_workers(args, protocol)


if __name__ == "__main__":
    main()
