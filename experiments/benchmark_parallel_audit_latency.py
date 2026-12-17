from __future__ import annotations

"""Supplementary warm CPU latency: parallel ensembles and full audit encoding.

Only frozen registered assets and registered training requests are read. Worker
processes persist across measurements, receive request arrays on every call,
and own one model member per family. No request-feature cache is used.
"""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch

from experiments import benchmark_end_to_end_latency as original
from experiments import serving_audit_record as audit
from experiments import train_neural_baselines as neural
from experiments import train_wlcr_sea as runner
from experiments import wlcr_sea_model as sea

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/reproduction/latency/parallel_audit_20261020"
CACHE = ROOT / "artifacts/reproduction/analysis/downstream_prb_20261019/prediction_cache"
SEEDS = original.SEA_SEEDS
CONFIGS = (
    "sea_serial_prediction", "sea_parallel_prediction",
    "sea_serial_audit", "sea_parallel_audit",
    "dlinear_serial_prediction", "dlinear_parallel_prediction",
    "patchtst_serial_prediction", "patchtst_parallel_prediction",
    "audit_serialization_only",
)
REFERENCE_TOLERANCE = 2e-4


def write_json(path: Path, value: object) -> None:
    original.atomic_json(path, value)


def log(event: str, **fields) -> None:
    item = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": event, **fields}
    print(json.dumps(item, sort_keys=True), flush=True)


def provenance(path: Path) -> dict:
    return original.file_provenance(ROOT, path)


def canonical_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def hardware() -> dict:
    allowed = sorted(os.sched_getaffinity(0))
    topology = json.loads(subprocess.check_output(
        ["lscpu", "--json", "--extended=CPU,CORE,SOCKET,NODE,ONLINE"], text=True
    ))["cpus"]
    choices = {}
    for item in topology:
        cpu = int(item["cpu"])
        if cpu in allowed and item["online"] in (True, "yes", "true"):
            key = (int(item["socket"]), int(item["node"]))
            choices.setdefault(key, {}).setdefault(int(item["core"]), cpu)
    viable = [(key, sorted(values.values())) for key, values in choices.items() if len(values) >= 5]
    if not viable:
        raise RuntimeError("five allowed physical cores on one socket/NUMA node are required")
    key, cores = sorted(viable)[0]
    chosen = cores[:5]
    cgroup_text = Path("/proc/self/cgroup").read_text()
    cgroup_path = next((line.split(":", 2)[2] for line in cgroup_text.splitlines() if line.startswith("0::")), None)
    quota_records = []
    if cgroup_path is not None:
        node = Path("/sys/fs/cgroup") / cgroup_path.lstrip("/")
        while node.is_relative_to("/sys/fs/cgroup"):
            for filename in ("cpu.max", "cpuset.cpus.effective", "cpu.stat"):
                path = node / filename
                if path.exists():
                    quota_records.append({"path": str(path), "value": path.read_text().strip()})
            if node == Path("/sys/fs/cgroup"):
                break
            node = node.parent
    return {
        "allowed_cpus_before_affinity": allowed, "selected_cpus": chosen,
        "selected_socket": key[0], "selected_numa_node": key[1],
        "topology": topology, "cgroup_membership": cgroup_text,
        "cpu_quota_and_cpuset": quota_records,
        "lscpu": subprocess.check_output(["lscpu"], text=True),
        "hostname": platform.node(),
        "cpu_model": next(line.split(":", 1)[1].strip() for line in
                          Path("/proc/cpuinfo").read_text().splitlines()
                          if line.startswith("model name")),
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "torch": torch.__version__,
        "torch_build": torch.__config__.show(),
        "parallel_core_budget": 5, "serial_core_budget": 1,
        "parent_shares_cpu_with_member_seed42": True,
    }


def configure(cpu: int) -> dict:
    os.sched_setaffinity(0, {cpu})
    threads = original.configure_single_thread_torch(torch)
    torch.use_deterministic_algorithms(True)
    return {"pid": os.getpid(), "affinity": sorted(os.sched_getaffinity(0)), "threading": threads}


def load_members(seeds: tuple[int, ...]) -> dict:
    models, payloads, records = original._load_sea_models(ROOT, ROOT / original.SEA_SOURCE, seeds=seeds)
    for payload in payloads:
        payload["_latency_prior"] = np.asarray(payload["prior_log"], dtype=np.float32)
    result = {"sea": [(model, payload, record) for model, payload, record in zip(models, payloads, records)]}
    for family in ("dlinear", "patchtst"):
        models, payloads, records = original._load_neural_models(
            ROOT, ROOT / original.NEURAL_SOURCE, family, seeds=seeds)
        for payload in payloads:
            payload["_latency_normalization"] = neural.Normalization(**payload["normalization"])
        result[family] = [(model, payload, record) for model, payload, record in zip(models, payloads, records)]
    return result


def member_forward(member: tuple, family: str, values: np.ndarray,
                   masks: np.ndarray, capture: bool) -> dict | np.ndarray:
    model, payload, _ = member
    if family == "sea":
        batch = sea.build_expert_batch(
            np.asarray(values, dtype=np.float32), np.asarray(masks, dtype=np.uint8),
            payload["_latency_prior"])
        expert_values, availability, reliability, context = runner.batch_to_tensors(batch)
        with torch.inference_mode():
            output = model(expert_values, availability.bool(), reliability, context)
            prediction = sea.prediction_from_log(output["prediction_log"]).detach().cpu().numpy()[0]
        if capture:
            return {
                "prediction_raw": prediction,
                "attention": output["attention"].detach().cpu().numpy()[0],
                "values": expert_values.detach().cpu().numpy()[0],
                "availability": availability.detach().cpu().numpy()[0].astype(bool),
                "reliability": reliability.detach().cpu().numpy()[0],
                "baseline_log": output["baseline_log"].detach().cpu().numpy()[0],
                "residual": output["residual"].detach().cpu().numpy()[0],
                "entropy": output["entropy"].detach().cpu().numpy()[0],
            }
        return prediction
    dataset = SimpleNamespace(x_values=values, x_masks=masks)
    normalization = payload["_latency_normalization"]
    inputs = neural.prepared_inputs(dataset, np.asarray([0], dtype=np.int64), normalization)
    with torch.inference_mode():
        normalized = model(inputs).detach().cpu().numpy()
    return neural.inverse_target(normalized, normalization)[0]


def aggregate(results: list, capture: bool) -> np.ndarray:
    predictions = [result["prediction_raw"] if capture else result for result in results]
    prediction = np.mean(np.stack(predictions, axis=0), axis=0, dtype=np.float32)
    if prediction.shape != (24, 4) or not np.all(np.isfinite(prediction)) or np.any(prediction <= 0):
        raise ValueError("invalid materialized ensemble prediction")
    return prediction


def worker_main(connection, seed: int, cpu: int) -> None:
    try:
        settings = configure(cpu)
        members = load_members((seed,))
        connection.send({"ready": settings, "seed": seed})
        while True:
            message = connection.recv()
            if message is None:
                break
            family, values, masks, capture = message
            output = member_forward(members[family][0], family, values, masks, capture)
            connection.send({"output": output})
    except BaseException:
        try:
            connection.send({"error": traceback.format_exc()})
        except (BrokenPipeError, EOFError):
            pass
    finally:
        connection.close()


class Workers:
    def __init__(self, cpus: list[int]):
        self.connections = []
        self.processes = []
        self.settings = []
        context = mp.get_context("spawn")
        for seed, cpu in zip(SEEDS, cpus):
            parent, child = context.Pipe()
            process = context.Process(target=worker_main, args=(child, seed, cpu))
            process.start()
            child.close()
            self.connections.append(parent)
            self.processes.append(process)
        for connection in self.connections:
            if not connection.poll(180):
                raise TimeoutError("worker failed to become ready")
            message = connection.recv()
            if "error" in message:
                raise RuntimeError(message["error"])
            self.settings.append(message)

    def call(self, family: str, values: np.ndarray, masks: np.ndarray, capture: bool) -> list:
        for connection in self.connections:
            connection.send((family, values, masks, capture))
        outputs = []
        for connection in self.connections:
            if not connection.poll(120):
                raise TimeoutError("member request timed out")
            message = connection.recv()
            if "error" in message:
                raise RuntimeError(message["error"])
            outputs.append(message["output"])
        return outputs

    def close(self) -> None:
        for connection in self.connections:
            try:
                connection.send(None)
            except (BrokenPipeError, EOFError):
                pass
        for process in self.processes:
            process.join(20)
            if process.is_alive():
                process.terminate()
                process.join(10)
        for connection in self.connections:
            connection.close()


def prepare_requests() -> tuple:
    train = neural.resolve_train_path()
    if original.sha256_file(train) != original.TRAIN_SHA256:
        raise ValueError("registered training data hash mismatch")
    arrays, report = neural.build_window_arrays(neural.read_training_series(train))
    dataset = neural.CachedDataset(root=Path("<in-memory-parallel-latency>"), **arrays)
    holdout = dataset.indices_for_dates(neural.HOLDOUT_DATES)
    if len(holdout) != 5110:
        raise ValueError("unexpected holdout population")
    positions = np.linspace(0, len(holdout) - 1, 256, dtype=np.int64)
    selected = holdout[positions]
    identities = original.selected_request_records(dataset, selected, neural)
    historical = json.loads((ROOT / "artifacts/reproduction/latency/request_identities.json").read_text())
    if identities != historical["request_identities"]:
        raise ValueError("requests differ from the historical serial benchmark")
    cache_indices = np.load(CACHE / "dataset_indices.npy", allow_pickle=False)
    if not np.array_equal(cache_indices, holdout):
        raise ValueError("frozen prediction cache has different request order")
    references = {}
    reference_files = []
    with (CACHE / "predictions.csv").open(newline="") as handle:
        index = list(csv.DictReader(handle))
    for family, method in (("sea", "A6_mixed_aug"), ("dlinear", "dlinear_aug"), ("patchtst", "patchtst_aug")):
        row = next(item for item in index if item["method"] == method
                   and item["scenario"] == "clean" and item["corruption_seed"] == "142")
        path = CACHE / row["prediction_file"]
        record = provenance(path)
        if record["sha256"] != row["prediction_sha256"]:
            raise ValueError("frozen clean prediction hash mismatch")
        prediction = np.load(path, allow_pickle=False)
        if prediction.shape != (5110, 24, 4):
            raise ValueError("frozen prediction shape mismatch")
        references[family] = prediction[positions]
        reference_files.append(record)
    requests = [(np.asarray(dataset.x_values[index:index+1], dtype=np.float32),
                 np.asarray(dataset.x_masks[index:index+1], dtype=np.uint8)) for index in selected]
    metadata = [{"request_id": f"latency-request-{position:03d}", "target_start": item["target_start"]}
                for position, item in enumerate(identities)]
    return requests, metadata, references, identities, report, reference_files


class Study:
    def __init__(self, cpus: list[int]):
        self.members = load_members(SEEDS)
        self.requests, self.request_metadata, self.references, self.identities, self.dataset_report, self.reference_files = prepare_requests()
        self.member_metadata = [
            {"seed": item[2]["seed"], "checkpoint_sha256": item[2]["sha256"],
             "transform_version": audit.TRANSFORM_VERSION}
            for item in self.members["sea"]]
        self.workers = Workers(cpus)
        self.captured = []
        self.capture_predictions = []

    def raw(self, family: str, parallel: bool, capture: bool, position: int) -> tuple:
        values, masks = self.requests[position]
        results = (self.workers.call(family, values, masks, capture) if parallel else
                   [member_forward(member, family, values, masks, capture) for member in self.members[family]])
        return aggregate(results, capture), results

    def call(self, config: str, position: int) -> tuple[np.ndarray, bytes | None]:
        if config == "audit_serialization_only":
            prediction = self.capture_predictions[position]
            encoded = audit.serialize_record(
                self.captured[position], self.member_metadata, self.request_metadata[position], prediction)
            return prediction, encoded
        family, execution, output = config.split("_")
        capture = output == "audit"
        prediction, members = self.raw(family, execution == "parallel", capture, position)
        encoded = (audit.serialize_record(
            members, self.member_metadata, self.request_metadata[position], prediction) if capture else None)
        return prediction, encoded

    def validate(self) -> dict:
        summary = {"reference_absolute_tolerance": REFERENCE_TOLERANCE,
                   "requests": 256, "configs": {}, "audit_roundtrips": 0,
                   "validation_anchor": "registered original CPU serving helpers on identical requests and checkpoints",
                   "patchtst_gpu_cache_note": (
                       "The original CPU helper itself differs from the frozen GPU cache beyond "
                       "the old 2e-4 replay tolerance. CPU-reference equality is required instead; "
                       "the cross-backend discrepancy is quantified, not declared a passing GPU replay. "
                       "A separate CPU-only diagnostic replacing exact GELU with tanh GELU "
                       "reproduces the GPU cache within 2e-4; that diagnostic variant is not timed.")}
        reference_dataset = SimpleNamespace(
            x_values=np.concatenate([values for values, _ in self.requests]),
            x_masks=np.concatenate([masks for _, masks in self.requests]))
        cpu_references = {}
        for family in ("sea", "dlinear", "patchtst"):
            models = [member[0] for member in self.members[family]]
            payloads = [member[1] for member in self.members[family]]
            factory = original._sea_call_factory if family == "sea" else original._neural_call_factory
            callback = factory(dataset=reference_dataset, selected=np.arange(256),
                               models=models, payloads=payloads)
            cpu_references[family] = np.concatenate([np.asarray(callback(index)) for index in range(256)])
        actual = np.load(CACHE / "actual.npy", allow_pickle=False)[np.linspace(0, 5110 - 1, 256, dtype=np.int64)]
        observed = np.isfinite(actual)
        actual = np.asarray(actual, dtype=np.float64)
        denominator = np.where(observed, actual, 0).sum(axis=(0, 1))
        summary["cpu_to_frozen_gpu_comparison"] = {}
        for family, prediction in cpu_references.items():
            current = prediction.astype(np.float64)
            reference = self.references[family].astype(np.float64)
            difference = np.abs(current - reference)
            maximum = np.unravel_index(np.argmax(difference), difference.shape)
            cpu_wape = np.where(observed, np.abs(current - actual), 0).sum(axis=(0, 1)) / denominator
            frozen_wape = np.where(observed, np.abs(reference - actual), 0).sum(axis=(0, 1)) / denominator
            summary["cpu_to_frozen_gpu_comparison"][family] = {
                "maximum_absolute_difference": float(difference[maximum]),
                "maximum_difference_index": [int(value) for value in maximum],
                "cpu_value_at_maximum": float(current[maximum]),
                "frozen_value_at_maximum": float(reference[maximum]),
                "maximum_difference_over_reference_floored_at_one": float(
                    np.max(difference / np.maximum(np.abs(reference), 1.0))),
                "per_indicator_mean_absolute_difference": difference.mean(axis=(0, 1)).tolist(),
                "per_indicator_maximum_absolute_difference": difference.max(axis=(0, 1)).tolist(),
                "per_indicator_cpu_wape": cpu_wape.tolist(),
                "per_indicator_frozen_wape": frozen_wape.tolist(),
                "per_indicator_wape_difference": (cpu_wape - frozen_wape).tolist(),
                "old_gpu_absolute_tolerance_passed": bool(float(difference.max()) <= REFERENCE_TOLERANCE)}
        serial = {}
        for config in CONFIGS[:-1]:
            predictions = []
            sizes = []
            for position in range(256):
                prediction, encoded = self.call(config, position)
                predictions.append(prediction)
                if encoded is not None:
                    audit.validate_record(encoded)
                    sizes.append(len(encoded))
                    summary["audit_roundtrips"] += 1
            values = np.stack(predictions)
            family = config.split("_")[0]
            difference = float(np.max(np.abs(values.astype(np.float64) - self.references[family].astype(np.float64))))
            if not np.isfinite(difference) or (family != "patchtst" and difference > REFERENCE_TOLERANCE):
                raise ValueError(f"{config} differs from frozen clean prediction: {difference}")
            cpu_difference = float(np.max(np.abs(values.astype(np.float64) - cpu_references[family].astype(np.float64))))
            allowed_cpu_difference = REFERENCE_TOLERANCE if family == "sea" else 0.0
            if not np.isfinite(cpu_difference) or cpu_difference > allowed_cpu_difference:
                raise ValueError(f"{config} differs from the registered CPU serving helper: {cpu_difference}")
            if config == f"{family}_serial_prediction":
                serial[family] = values
            equivalence = float(np.max(np.abs(values.astype(np.float64) - serial[family].astype(np.float64))))
            if equivalence != 0.0:
                raise ValueError(f"{config} differs from serial arithmetic: {equivalence}")
            summary["configs"][config] = {
                "reference_maximum_absolute_difference": difference,
                "old_gpu_absolute_tolerance_passed": bool(difference <= REFERENCE_TOLERANCE),
                "original_cpu_helper_maximum_absolute_difference": cpu_difference,
                "serial_maximum_absolute_difference": equivalence,
                "audit_bytes_min": min(sizes) if sizes else None,
                "audit_bytes_max": max(sizes) if sizes else None}
            log("configuration_validated", config=config, maximum_reference_difference=difference,
                original_cpu_helper_difference=cpu_difference)
        for position in range(256):
            prediction, captures = self.raw("sea", False, True, position)
            self.captured.append(captures)
            self.capture_predictions.append(prediction)
            encoded = self.call("audit_serialization_only", position)[1]
            audit.validate_record(encoded)
            summary["audit_roundtrips"] += 1
        return summary

    def close(self) -> None:
        self.workers.close()


def source_records(study: Study) -> list[dict]:
    paths = [
        Path(__file__), Path(audit.__file__), Path(original.__file__), Path(neural.__file__),
        Path(runner.__file__), Path(sea.__file__), neural.resolve_train_path(),
        ROOT / "artifacts/reproduction/latency/request_identities.json",
        CACHE / "predictions.csv", CACHE / "dataset_indices.npy", CACHE / "actual.npy",
        OUTPUT / "patchtst_backend_diagnostic.json", OUTPUT / "patchtst_backend_diagnostic.npz",
        OUTPUT / "patchtst_gelu_tanh_diagnostic.json", OUTPUT / "patchtst_gelu_tanh_diagnostic.npy",
        ROOT / original.SEA_SOURCE / "protocol.json",
        ROOT / original.NEURAL_SOURCE / "protocol.json",
    ]
    result = [provenance(path) for path in paths]
    for family in study.members.values():
        for member in family:
            item = provenance(ROOT / member[2]["path"])
            if item["sha256"] != member[2]["sha256"]:
                raise ValueError("checkpoint changed after its model was loaded")
            result.append(item)
    result.extend(study.reference_files)
    return result


def measured_config(study: Study, config: str, round_index: int,
                    warmups: int, measured: int, destination: Path, fingerprint: str) -> dict:
    log("configuration_started", round=round_index, config=config)
    for index in range(warmups):
        study.call(config, index % 256)
    rows = []
    for index in range(measured):
        position = index % 256
        started = time.perf_counter_ns()
        prediction, encoded = study.call(config, position)
        elapsed = time.perf_counter_ns() - started
        if prediction is None:
            raise RuntimeError("missing materialized prediction")
        rows.append({"round": round_index, "config": config, "measurement": index,
                     "request_position": position, "latency_ns": elapsed,
                     "audit_bytes": len(encoded) if encoded is not None else 0})
    directory = destination / "rounds" / f"round_{round_index}"
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / f"{config}.csv"
    original.atomic_csv(csv_path, rows)
    summary = {
        "fingerprint": fingerprint, "round": round_index, "config": config,
        "warmups": warmups, "measurements": measured,
        "latency": original.latency_distribution([row["latency_ns"] / 1e6 for row in rows]),
        "audit_bytes": {"min": min(row["audit_bytes"] for row in rows),
                        "max": max(row["audit_bytes"] for row in rows),
                        "mean": float(np.mean([row["audit_bytes"] for row in rows]))},
        "timings": provenance(csv_path),
    }
    write_json(directory / f"{config}.json", summary)
    log("configuration_measured", round=round_index, config=config,
        p50_ms=summary["latency"]["p50_ms"], p99_ms=summary["latency"]["p99_ms"])
    return summary


def summarize(destination: Path, reports: list[dict], fingerprint: str, rounds: int) -> dict:
    pooled = []
    for config in CONFIGS:
        selected = [report for report in reports if report["config"] == config]
        if len(selected) != rounds:
            raise ValueError("incomplete round population")
        rows = []
        for report in selected:
            with (ROOT / report["timings"]["path"]).open(newline="") as handle:
                rows.extend(csv.DictReader(handle))
        latencies = [int(row["latency_ns"]) / 1e6 for row in rows]
        distribution = original.latency_distribution(latencies)
        round_p50 = [report["latency"]["p50_ms"] for report in selected]
        round_p99 = [report["latency"]["p99_ms"] for report in selected]
        pooled.append({
            "config": config, "measurements": len(rows), **distribution,
            "round_p50_min_ms": min(round_p50), "round_p50_max_ms": max(round_p50),
            "round_p99_min_ms": min(round_p99), "round_p99_max_ms": max(round_p99),
            "audit_bytes_min": min(int(row["audit_bytes"]) for row in rows),
            "audit_bytes_max": max(int(row["audit_bytes"]) for row in rows),
            "audit_bytes_mean": float(np.mean([int(row["audit_bytes"]) for row in rows])),
        })
    original.atomic_csv(destination / "latency_summary.csv", pooled)
    result = {"fingerprint": fingerprint, "configurations": pooled, "rounds": reports,
              "interpretation": "warm isolated-request wall-clock latency; pooled quantiles are descriptive, not independent-request confidence intervals",
              "finals_test_opened": False}
    write_json(destination / "summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "run"), required=True)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT / ("smoke" if args.stage == "smoke" else "formal")
    destination.mkdir(parents=True, exist_ok=True)
    protocol_path = OUTPUT / "protocol.json"
    if args.stage == "run" and not protocol_path.exists():
        raise ValueError("formal run requires the predeclared protocol.json")
    protocol_record = provenance(protocol_path) if protocol_path.exists() else None
    machine = hardware()
    settings = configure(machine["selected_cpus"][0])
    log("preparing", stage=args.stage, cores=machine["selected_cpus"])
    study = None
    try:
        study = Study(machine["selected_cpus"])
        records_before = source_records(study)
        stable_machine = {key: machine[key] for key in (
            "hostname", "cpu_model", "python", "platform", "numpy", "torch",
            "torch_build", "selected_cpus", "selected_socket", "selected_numa_node",
            "topology", "parallel_core_budget", "serial_core_budget")}
        stable_machine["cpu_quota_and_cpuset"] = [
            item for item in machine["cpu_quota_and_cpuset"]
            if not item["path"].endswith("/cpu.stat")]
        stable_machine["parent_threading"] = settings["threading"]
        fingerprint = canonical_hash({"protocol": protocol_record, "inputs": records_before,
                                      "stage": args.stage, "machine": stable_machine})
        write_json(destination / "input_manifest.json", {"fingerprint": fingerprint,
                   "protocol": protocol_record, "files": records_before,
                   "stable_machine_for_resume": stable_machine})
        write_json(destination / "machine.json", {**machine, "parent": settings,
                   "workers": study.workers.settings})
        write_json(destination / "request_identities.json", {"request_identities": study.identities,
                   "request_metadata": study.request_metadata, "dataset": study.dataset_report})
        validation = study.validate()
        validation["fingerprint"] = fingerprint
        write_json(destination / "validation.json", validation)
        log("validation_complete", **{"audit_roundtrips": validation["audit_roundtrips"]})
        rounds, warmups, measured = ((1, 2, 8) if args.stage == "smoke" else (3, 128, 2048))
        rng = random.Random(42)
        orders = []
        for _ in range(rounds):
            order = list(CONFIGS)
            rng.shuffle(order)
            orders.append(order)
        write_json(destination / "order.json", {"seed": 42, "orders": orders})
        reports = []
        for round_index, order in enumerate(orders, 1):
            for config in order:
                existing_path = destination / "rounds" / f"round_{round_index}" / f"{config}.json"
                if existing_path.exists():
                    existing = json.loads(existing_path.read_text())
                    if existing["fingerprint"] != fingerprint:
                        raise ValueError(f"cannot mix runs with changed inputs/code: {existing_path}")
                    record = provenance(ROOT / existing["timings"]["path"])
                    if record != existing["timings"]:
                        raise ValueError("existing timing hash mismatch")
                    reports.append(existing)
                    log("configuration_resumed", round=round_index, config=config)
                else:
                    reports.append(measured_config(study, config, round_index, warmups,
                                                   measured, destination, fingerprint))
        if source_records(study) != records_before:
            raise ValueError("source/input assets changed during measurements")
        if protocol_record is not None and provenance(protocol_path) != protocol_record:
            raise ValueError("protocol changed during measurements")
        result = summarize(destination, reports, fingerprint, rounds)
        write_json(destination / "complete.json", {
            "fingerprint": fingerprint, "stage": args.stage, "status": "complete",
            "inputs_unchanged": True, "configurations": len(result["configurations"]),
            "rounds": rounds, "measurements_per_configuration_per_round": measured})
        log("study_complete", stage=args.stage)
    finally:
        if study is not None:
            study.close()


if __name__ == "__main__":
    main()
