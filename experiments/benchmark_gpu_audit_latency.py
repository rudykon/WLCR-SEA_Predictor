from __future__ import annotations

"""Warm, batch-one GPU deployment latency with full five-member audit bytes.

The fixed single-GPU deployment executes all five members serially.  The fixed
four-GPU deployment uses persistent workers assigned seeds (42, 46), (43,),
(44,), and (45,).  Each member independently preprocesses the numeric request.
Wall-clock measurements include transfers, CUDA completion, process messaging,
raw ensemble aggregation, and complete audit encoding when requested.

No GPU work is permitted before the CPU formal study completes.  The caller
must also wait for its independent post-run checks before launching this file.
"""

import argparse
import csv
import ctypes
import hashlib
import json
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path
from types import SimpleNamespace

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.dont_write_bytecode = True

import numpy as np
import torch

from experiments import benchmark_parallel_audit_latency as cpu
from experiments import benchmark_end_to_end_latency as original
from experiments import serving_audit_record as audit
from experiments import train_neural_baselines as neural
from experiments import train_wlcr_sea as runner
from experiments import wlcr_sea_model as sea

ROOT = cpu.ROOT
BASE = cpu.OUTPUT
OUTPUT = BASE / "gpu"
PROTOCOL = BASE / "gpu_protocol.json"
SEEDS = cpu.SEEDS
ASSIGNMENTS = ((42, 46), (43,), (44,), (45,))
CONFIGS = cpu.CONFIGS[:-1]
REFERENCE_TOLERANCE = 2e-4


def cpu_completion_gate() -> dict:
    path = BASE / "formal" / "complete.json"
    if not path.exists():
        raise RuntimeError("GPU work is gated until the CPU formal study and post-run checks finish")
    record = json.loads(path.read_text())
    if (record.get("status") != "complete" or record.get("rounds") != 3
            or record.get("configurations") != 9 or not record.get("inputs_unchanged")):
        raise RuntimeError("CPU formal completion record does not certify the prescribed study")
    postrun_path = BASE / "postrun_audit_validation.json"
    if not postrun_path.exists():
        raise RuntimeError("GPU work is gated until independent CPU post-run checks finish")
    postrun = json.loads(postrun_path.read_text())
    if (postrun.get("formal_fingerprint") != record["fingerprint"]
            or postrun.get("all_execution_modes_byte_identical") is not True
            or postrun.get("all_formal_predictions_equal_original_cpu_helpers_bitwise") is not True):
        raise RuntimeError("CPU independent post-run validation did not pass")
    return {"formal_complete": cpu.provenance(path), "postrun_validation": cpu.provenance(postrun_path)}


def driver_identity(logical_device: int) -> dict:
    """Query the CUDA driver to avoid assuming nvidia-smi and CUDA index order."""
    library = ctypes.CDLL("libcuda.so.1")
    library.cuInit.argtypes = [ctypes.c_uint]
    library.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    library.cuDeviceGetUuid.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.cuDeviceGetPCIBusId.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    device = ctypes.c_int()
    identifier = (ctypes.c_ubyte * 16)()
    bus = ctypes.create_string_buffer(64)
    for result in (
        library.cuInit(0),
        library.cuDeviceGet(ctypes.byref(device), logical_device),
        library.cuDeviceGetUuid(ctypes.byref(identifier), device.value),
        library.cuDeviceGetPCIBusId(bus, len(bus), device.value),
    ):
        if result != 0:
            raise RuntimeError(f"CUDA driver identity query failed with error {result}")
    return {
        "logical_device": logical_device,
        "uuid": "GPU-" + str(uuid.UUID(bytes=bytes(identifier))),
        "pci_bus_id": bus.value.decode("ascii"),
    }


def nvidia_snapshot() -> dict:
    fields = (
        "index", "uuid", "name", "memory.total", "memory.used", "driver_version",
        "pci.bus_id", "utilization.gpu", "compute_mode",
    )
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
        text=True,
    )
    rows = list(csv.reader(result.splitlines()))
    return {
        "query": fields,
        "devices": [dict(zip(fields, (item.strip() for item in row))) for row in rows],
        "processes": subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
             "--format=csv,noheader,nounits"], text=True),
    }


def hardware() -> dict:
    machine = cpu.hardware()
    machine["selected_cpus"] = machine["selected_cpus"][:4]
    machine["parallel_core_budget"] = 4
    machine["serial_core_budget"] = 1
    machine["parent_shares_cpu_with_gpu0_worker"] = True
    machine.pop("parent_shares_cpu_with_member_seed42", None)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
        raise RuntimeError("this predeclared GPU study requires exactly four visible CUDA devices")
    devices = []
    for index in range(4):
        properties = torch.cuda.get_device_properties(index)
        devices.append({
            **driver_identity(index),
            "name": properties.name,
            "total_memory_bytes": properties.total_memory,
            "compute_capability": [properties.major, properties.minor],
            "multiprocessor_count": properties.multi_processor_count,
        })
    snapshot = nvidia_snapshot()
    by_uuid = {item["uuid"]: item for item in snapshot["devices"]}
    if len({item["uuid"] for item in devices}) != 4:
        raise RuntimeError("the four CUDA ordinals must map to four distinct GPUs")
    for device in devices:
        if device["uuid"] not in by_uuid:
            raise RuntimeError("CUDA device UUID could not be verified against nvidia-smi")
        device["driver_version"] = by_uuid[device["uuid"]]["driver_version"]
    machine.update({
        "gpu_devices": devices,
        "nvidia_smi_before": snapshot,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "gpu_seed_assignments": {str(index): list(seeds) for index, seeds in enumerate(ASSIGNMENTS)},
        "serial_gpu_budget": 1,
        "parallel_gpu_budget": 4,
    })
    return machine


def configure(host_cpu: int, gpu: int) -> dict:
    settings = cpu.configure(host_cpu)
    torch.cuda.set_device(gpu)
    runner.set_seed(42)
    settings.update({
        "gpu": driver_identity(gpu),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
        "memory_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "math_sdp": torch.backends.cuda.math_sdp_enabled(),
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
    })
    return settings


def load_members(seeds: tuple[int, ...], device: torch.device) -> dict:
    members = cpu.load_members(seeds)
    for entries in members.values():
        for model, _, _ in entries:
            model.to(device).eval()
    torch.cuda.synchronize(device)
    return members


def member_forward(
    member: tuple, family: str, values: np.ndarray, masks: np.ndarray,
    capture: bool, device: torch.device,
) -> dict | np.ndarray:
    model, payload, _ = member
    if family == "sea":
        batch = sea.build_expert_batch(
            np.asarray(values, dtype=np.float32),
            np.asarray(masks, dtype=np.uint8),
            payload["_latency_prior"],
        )
        expert_values, availability, reliability, context = [
            field.to(device, non_blocking=False) for field in runner.batch_to_tensors(batch)
        ]
        with torch.inference_mode():
            output = model(expert_values, availability.bool(), reliability, context)
            prediction = sea.prediction_from_log(output["prediction_log"]).detach().cpu().numpy()[0]
        result = prediction
        if capture:
            result = {
                "prediction_raw": prediction,
                "attention": output["attention"].detach().cpu().numpy()[0],
                "values": expert_values.detach().cpu().numpy()[0],
                "availability": availability.detach().cpu().numpy()[0].astype(bool),
                "reliability": reliability.detach().cpu().numpy()[0],
                "baseline_log": output["baseline_log"].detach().cpu().numpy()[0],
                "residual": output["residual"].detach().cpu().numpy()[0],
                "entropy": output["entropy"].detach().cpu().numpy()[0],
            }
    else:
        dataset = SimpleNamespace(x_values=values, x_masks=masks)
        normalization = payload["_latency_normalization"]
        inputs = neural.prepared_inputs(dataset, np.asarray([0], dtype=np.int64), normalization)
        with torch.inference_mode():
            normalized = model(inputs.to(device, non_blocking=False)).detach().cpu().numpy()
        result = neural.inverse_target(normalized, normalization)[0]
    # D2H copies above are blocking.  The explicit device synchronization also
    # certifies completion before a worker sends its result or serial returns.
    torch.cuda.synchronize(device)
    return result


def worker_main(connection, seeds: tuple[int, ...], host_cpu: int, gpu: int) -> None:
    try:
        settings = configure(host_cpu, gpu)
        device = torch.device(f"cuda:{gpu}")
        members = load_members(seeds, device)
        settings["allocated_memory_bytes_after_load"] = torch.cuda.memory_allocated(device)
        settings["reserved_memory_bytes_after_load"] = torch.cuda.memory_reserved(device)
        connection.send({"ready": settings, "seeds": list(seeds)})
        while True:
            message = connection.recv()
            if message is None:
                break
            family, values, masks, capture = message
            outputs = [
                (seed, member_forward(member, family, values, masks, capture, device))
                for seed, member in zip(seeds, members[family])
            ]
            connection.send({"outputs": outputs})
    except BaseException:
        try:
            connection.send({"error": traceback.format_exc()})
        except (BrokenPipeError, EOFError):
            pass
    finally:
        connection.close()


class Workers:
    def __init__(self, host_cpus: list[int]):
        self.connections = []
        self.processes = []
        self.settings = []
        context = mp.get_context("spawn")
        try:
            for gpu, (seeds, host_cpu) in enumerate(zip(ASSIGNMENTS, host_cpus)):
                parent, child = context.Pipe()
                process = context.Process(target=worker_main, args=(child, seeds, host_cpu, gpu))
                process.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(process)
            for connection in self.connections:
                if not connection.poll(180):
                    raise TimeoutError("GPU worker failed to become ready")
                message = connection.recv()
                if "error" in message:
                    raise RuntimeError(message["error"])
                self.settings.append(message)
        except BaseException:
            self.close()
            raise

    def call(self, family: str, values: np.ndarray, masks: np.ndarray, capture: bool) -> list:
        for connection in self.connections:
            connection.send((family, values, masks, capture))
        outputs = {}
        for connection in self.connections:
            if not connection.poll(120):
                raise TimeoutError("GPU worker request timed out")
            message = connection.recv()
            if "error" in message:
                raise RuntimeError(message["error"])
            for seed, output in message["outputs"]:
                if seed in outputs:
                    raise RuntimeError("a GPU worker returned a duplicate ensemble member")
                outputs[seed] = output
        if set(outputs) != set(SEEDS):
            raise RuntimeError("GPU workers did not return all five ensemble members")
        return [outputs[seed] for seed in SEEDS]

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


class Study:
    def __init__(self, host_cpus: list[int]):
        self.device = torch.device("cuda:0")
        self.members = load_members(SEEDS, self.device)
        (self.requests, self.request_metadata, self.references, self.identities,
         self.dataset_report, self.reference_files) = cpu.prepare_requests()
        self.member_metadata = [
            {"seed": member[2]["seed"], "checkpoint_sha256": member[2]["sha256"],
             "transform_version": audit.TRANSFORM_VERSION}
            for member in self.members["sea"]
        ]
        self.workers = Workers(host_cpus)

    def call(self, config: str, position: int) -> tuple[np.ndarray, bytes | None]:
        family, execution, output = config.split("_")
        capture = output == "audit"
        values, masks = self.requests[position]
        members = (
            self.workers.call(family, values, masks, capture) if execution == "parallel" else
            [member_forward(member, family, values, masks, capture, self.device)
             for member in self.members[family]]
        )
        prediction = cpu.aggregate(members, capture)
        encoded = (
            audit.serialize_record(
                members, self.member_metadata, self.request_metadata[position], prediction)
            if capture else None
        )
        return prediction, encoded

    def validate(self, destination: Path) -> dict:
        summary = {
            "reference_absolute_tolerance": REFERENCE_TOLERANCE,
            "requests": 256,
            "configs": {},
            "audit_roundtrips": 0,
            "validation_anchor": "frozen GPU clean five-member predictions with verified file hashes",
            "numeric_mode": (
                "Original CUDA float32 model path with per-member inverse transformation/floor; "
                "raw float32 arithmetic mean in deterministic seed order. CPU Transformer GELU "
                "differences are documented by the separate CPU study and are not silently "
                "treated as bitwise CPU/GPU equivalence."),
        }
        serial = {}
        audit_hashes = []
        audit_maxima = {
            key: 0.0 for key in (
                "max_baseline_abs_error", "max_prediction_abs_error",
                "max_entropy_abs_error", "max_ensemble_abs_error",
            )
        }
        for config in CONFIGS:
            predictions = []
            sizes = []
            for position in range(256):
                prediction, encoded = self.call(config, position)
                predictions.append(prediction)
                if encoded is not None:
                    audit_result = audit.validate_record(encoded)
                    for key in audit_maxima:
                        audit_maxima[key] = max(audit_maxima[key], audit_result[key])
                    sizes.append(len(encoded))
                    summary["audit_roundtrips"] += 1
                    digest = hashlib.sha256(encoded).hexdigest()
                    if config == "sea_serial_audit":
                        audit_hashes.append(digest)
                        if position == 0:
                            (destination / "audit_record_example.json").write_bytes(encoded)
                    elif digest != audit_hashes[position]:
                        raise ValueError("single-GPU and four-GPU audit bytes differ")
            values = np.stack(predictions)
            family = config.split("_")[0]
            difference = float(np.max(np.abs(
                values.astype(np.float64) - self.references[family].astype(np.float64))))
            if not np.isfinite(difference) or difference > REFERENCE_TOLERANCE:
                raise ValueError(f"{config} differs from frozen GPU prediction: {difference}")
            if config == f"{family}_serial_prediction":
                serial[family] = values
            equivalence = float(np.max(np.abs(
                values.astype(np.float64) - serial[family].astype(np.float64))))
            if not np.isfinite(equivalence) or equivalence != 0.0:
                raise ValueError(f"{config} differs from single-GPU serial arithmetic: {equivalence}")
            summary["configs"][config] = {
                "reference_maximum_absolute_difference": difference,
                "serial_maximum_absolute_difference": equivalence,
                "audit_bytes_min": min(sizes) if sizes else None,
                "audit_bytes_max": max(sizes) if sizes else None,
            }
            cpu.log("gpu_configuration_validated", config=config,
                    maximum_reference_difference=difference, serial_difference=equivalence)
        summary["serial_parallel_audit_bytes_exactly_equal"] = True
        summary["audit_reconstruction_maxima"] = audit_maxima
        summary["audit_record_example"] = cpu.provenance(destination / "audit_record_example.json")
        return summary

    def close(self) -> None:
        self.workers.close()


def source_records(study: Study) -> list[dict]:
    paths = [
        Path(__file__), Path(cpu.__file__), Path(audit.__file__), Path(original.__file__),
        Path(neural.__file__), Path(runner.__file__), Path(sea.__file__),
        neural.resolve_train_path(),
        ROOT / "artifacts/reproduction/latency/request_identities.json",
        cpu.CACHE / "predictions.csv", cpu.CACHE / "dataset_indices.npy",
        ROOT / original.SEA_SOURCE / "protocol.json",
        ROOT / original.NEURAL_SOURCE / "protocol.json",
        BASE / "formal" / "complete.json",
        BASE / "postrun_audit_validation.json",
    ]
    records = [cpu.provenance(path) for path in paths]
    for members in study.members.values():
        for member in members:
            record = cpu.provenance(ROOT / member[2]["path"])
            if record["sha256"] != member[2]["sha256"]:
                raise ValueError("checkpoint changed after model loading")
            records.append(record)
    records.extend(study.reference_files)
    return records


def summarize(destination: Path, reports: list[dict], fingerprint: str, rounds: int) -> dict:
    pooled = []
    for config in CONFIGS:
        selected = [report for report in reports if report["config"] == config]
        if len(selected) != rounds:
            raise ValueError("incomplete GPU round population")
        rows = []
        for report in selected:
            with (ROOT / report["timings"]["path"]).open(newline="") as handle:
                rows.extend(csv.DictReader(handle))
        latencies = [int(row["latency_ns"]) / 1e6 for row in rows]
        pooled.append({
            "config": config,
            "measurements": len(rows),
            **original.latency_distribution(latencies),
            "round_p50_min_ms": min(report["latency"]["p50_ms"] for report in selected),
            "round_p50_max_ms": max(report["latency"]["p50_ms"] for report in selected),
            "round_p99_min_ms": min(report["latency"]["p99_ms"] for report in selected),
            "round_p99_max_ms": max(report["latency"]["p99_ms"] for report in selected),
            "audit_bytes_min": min(int(row["audit_bytes"]) for row in rows),
            "audit_bytes_max": max(int(row["audit_bytes"]) for row in rows),
            "audit_bytes_mean": float(np.mean([int(row["audit_bytes"]) for row in rows])),
        })
    original.atomic_csv(destination / "latency_summary.csv", pooled)
    result = {
        "fingerprint": fingerprint,
        "configurations": pooled,
        "rounds": reports,
        "interpretation": (
            "Warm isolated-request host-plus-GPU wall-clock latency; all transfers, "
            "CUDA completion and process communication are included. Pooled quantiles "
            "are descriptive, not independent-request confidence intervals."),
        "finals_test_opened": False,
    }
    cpu.write_json(destination / "summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "run"), required=True)
    args = parser.parse_args()
    cpu_gate = cpu_completion_gate()
    if not PROTOCOL.exists():
        raise RuntimeError("GPU work requires the predeclared gpu_protocol.json")
    protocol_record = cpu.provenance(PROTOCOL)
    protocol = json.loads(PROTOCOL.read_text())
    if (protocol["rounds"], protocol["warmups_per_configuration_per_round"],
            protocol["measurements_per_configuration_per_round"]) != (3, 128, 2048):
        raise ValueError("GPU protocol does not match the implemented measurement schedule")
    destination = OUTPUT / ("smoke" if args.stage == "smoke" else "formal")
    destination.mkdir(parents=True, exist_ok=True)
    machine = hardware()
    settings = configure(machine["selected_cpus"][0], 0)
    cpu.log("gpu_preparing", stage=args.stage, host_cpus=machine["selected_cpus"])
    study = None
    try:
        study = Study(machine["selected_cpus"])
        for gpu, worker in enumerate(study.workers.settings):
            if (worker["seeds"] != list(ASSIGNMENTS[gpu])
                    or worker["ready"]["gpu"] != driver_identity(gpu)
                    or worker["ready"]["affinity"] != [machine["selected_cpus"][gpu]]):
                raise ValueError("actual GPU worker resources differ from the fixed allocation")
        settings["allocated_memory_bytes_after_load"] = torch.cuda.memory_allocated(0)
        settings["reserved_memory_bytes_after_load"] = torch.cuda.memory_reserved(0)
        records_before = source_records(study)
        stable_machine = {key: machine[key] for key in (
            "hostname", "cpu_model", "python", "platform", "numpy", "torch",
            "torch_build", "selected_cpus", "selected_socket", "selected_numa_node",
            "topology", "parallel_core_budget", "serial_core_budget", "gpu_devices",
            "cuda_runtime", "cudnn", "cuda_visible_devices", "cuda_device_order",
            "cublas_workspace_config", "gpu_seed_assignments",
            "serial_gpu_budget", "parallel_gpu_budget",
        )}
        stable_machine["cpu_quota_and_cpuset"] = [
            item for item in machine["cpu_quota_and_cpuset"]
            if not item["path"].endswith("/cpu.stat")
        ]
        stable_machine["parent_threading"] = settings["threading"]
        fingerprint = cpu.canonical_hash({
            "protocol": protocol_record, "inputs": records_before,
            "stage": args.stage, "machine": stable_machine,
        })
        cpu.write_json(destination / "input_manifest.json", {
            "fingerprint": fingerprint, "protocol": protocol_record,
            "files": records_before, "stable_machine_for_resume": stable_machine,
            "cpu_completion_gate": cpu_gate,
        })
        cpu.write_json(destination / "machine.json", {
            **machine, "parent": settings, "workers": study.workers.settings,
            "nvidia_smi_after_loading": nvidia_snapshot(),
        })
        cpu.write_json(destination / "request_identities.json", {
            "request_identities": study.identities,
            "request_metadata": study.request_metadata,
            "dataset": study.dataset_report,
        })
        validation = study.validate(destination)
        validation["fingerprint"] = fingerprint
        cpu.write_json(destination / "validation.json", validation)
        cpu.log("gpu_validation_complete", audit_roundtrips=validation["audit_roundtrips"])
        rounds, warmups, measured = ((1, 2, 8) if args.stage == "smoke" else (3, 128, 2048))
        rng = random.Random(42)
        orders = []
        for _ in range(rounds):
            order = list(CONFIGS)
            rng.shuffle(order)
            orders.append(order)
        cpu.write_json(destination / "order.json", {"seed": 42, "orders": orders})
        reports = []
        for round_index, order in enumerate(orders, 1):
            for config in order:
                path = destination / "rounds" / f"round_{round_index}" / f"{config}.json"
                if path.exists():
                    existing = json.loads(path.read_text())
                    if existing["fingerprint"] != fingerprint:
                        raise ValueError(f"cannot mix GPU runs with changed inputs/code: {path}")
                    if cpu.provenance(ROOT / existing["timings"]["path"]) != existing["timings"]:
                        raise ValueError("existing GPU timing hash mismatch")
                    reports.append(existing)
                    cpu.log("gpu_configuration_resumed", round=round_index, config=config)
                else:
                    reports.append(cpu.measured_config(
                        study, config, round_index, warmups, measured, destination, fingerprint))
        if source_records(study) != records_before:
            raise ValueError("source/input assets changed during GPU measurements")
        if cpu.provenance(PROTOCOL) != protocol_record:
            raise ValueError("GPU protocol changed during measurements")
        result = summarize(destination, reports, fingerprint, rounds)
        cpu.write_json(destination / "nvidia_smi_after.json", nvidia_snapshot())
        cpu.write_json(destination / "complete.json", {
            "fingerprint": fingerprint, "stage": args.stage, "status": "complete",
            "inputs_unchanged": True, "configurations": len(result["configurations"]),
            "rounds": rounds, "measurements_per_configuration_per_round": measured,
        })
        cpu.log("gpu_study_complete", stage=args.stage)
    finally:
        if study is not None:
            study.close()


if __name__ == "__main__":
    main()
