from __future__ import annotations

"""Concrete, per-request audit bytes for the frozen five-member WLCR-SEA model.

``serialize_record`` is the timed serving operation: tensor/array conversion,
support counting, object assembly, compact JSON encoding, and UTF-8 encoding.
Checkpoint hashes and stable member/request identifiers are supplied by the
caller; hashing assets and verifying reconstruction belong outside that timer.

The record preserves every member separately.  Averaging log-domain baselines
and corrections would not reconstruct an ensemble that averages predictions
*after* each member's nonlinear inverse transformation and output floor.
"""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


SCHEMA_VERSION = "wlcr-sea-audit-v1"
TRANSFORM_VERSION = "log1p-expm1-floor1e-4-raw-mean-v1"
OUTPUT_FLOOR = 1e-4
MEMBER_COUNT = 5
OUTPUT_SHAPE = (24, 4)
EXPERT_SHAPE = (24, 4, 8)
FLOAT_FIELDS = (
    "values",
    "reliability",
    "attention",
    "baseline_log",
    "residual",
    "entropy",
    "prediction_raw",
)
_EXPERT_FIELDS = frozenset(("values", "reliability", "attention"))
_TRANSFORM = {
    "version": TRANSFORM_VERSION,
    "expert_values_domain": "log1p",
    "inverse": "expm1",
    "output_floor": OUTPUT_FLOOR,
    "ensemble": "arithmetic_mean_of_floored_raw_member_predictions",
    "source_dtype": "float32",
}
_DIMENSIONS = {"members": 5, "hours": 24, "indicators": 4, "experts": 8}


def _array(value: Any) -> np.ndarray:
    """Accept NumPy arrays or CPU/GPU torch tensors without importing torch."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _shape(array: np.ndarray, expected: tuple[int, ...], name: str) -> None:
    if array.shape != expected:
        raise ValueError(f"{name} must have shape {expected}, got {array.shape}")


def serialize_record(
    captures: Sequence[Mapping[str, Any]],
    member_metadata: Sequence[Mapping[str, Any]],
    request_metadata: Mapping[str, Any],
    ensemble_prediction: Any,
) -> bytes:
    """Return one complete five-member audit record, without rounding floats.

    Each capture supplies ``values``, ``availability``, ``reliability``, and
    ``attention`` of shape (24, 4, 8), plus ``baseline_log``, ``residual``,
    ``entropy``, and ``prediction_raw`` of shape (24, 4).  Availability must be
    boolean and numerical fields float32, matching the serving implementation.
    Each metadata mapping contains a precomputed ``checkpoint_sha256`` and
    integer ``seed``; additional version/provenance entries are preserved.
    """
    if len(captures) != MEMBER_COUNT or len(member_metadata) != MEMBER_COUNT:
        raise ValueError("the audit schema requires exactly five member captures")
    members = []
    for index, (capture, metadata) in enumerate(zip(captures, member_metadata)):
        arrays: dict[str, np.ndarray] = {}
        for name in FLOAT_FIELDS:
            value = _array(capture[name])
            _shape(value, EXPERT_SHAPE if name in _EXPERT_FIELDS else OUTPUT_SHAPE, name)
            if value.dtype != np.float32:
                raise ValueError(f"{name} must be float32, got {value.dtype}")
            arrays[name] = value
        available = _array(capture["availability"])
        _shape(available, EXPERT_SHAPE, "availability")
        if available.dtype != np.bool_:
            raise ValueError("availability must have boolean dtype")
        members.append(
            {
                "index": index,
                "metadata": dict(metadata),
                **{name: value.tolist() for name, value in arrays.items()},
                "availability": available.tolist(),
                "support_count": np.count_nonzero(
                    arrays["attention"] > 0.0, axis=-1
                ).tolist(),
            }
        )
    ensemble = _array(ensemble_prediction)
    _shape(ensemble, OUTPUT_SHAPE, "ensemble_prediction")
    if ensemble.dtype != np.float32:
        raise ValueError("ensemble_prediction must be float32")
    record = {
        "schema_version": SCHEMA_VERSION,
        "transform": dict(_TRANSFORM),
        "dimensions": dict(_DIMENSIONS),
        "request": dict(request_metadata),
        "members": members,
        "ensemble_prediction_raw": ensemble.tolist(),
    }
    # ndarray.tolist converts float32 to exactly representable Python floats:
    # no decimal rounding or lossy formatting is introduced here.
    return json.dumps(
        record, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _finite_float_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value)
    _shape(array, shape, name)
    if array.dtype.kind != "f" or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite JSON floating-point numbers")
    # The wire representation must round-trip to its advertised float32 source.
    result = array.astype(np.float32)
    if not np.all(np.isfinite(result)) or not np.array_equal(
        array, result.astype(np.float64)
    ):
        raise ValueError(f"{name} is not an exact representation of float32 values")
    return result


def _assert_close(actual: np.ndarray, expected: np.ndarray, name: str) -> float:
    error = float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64))))
    # torch and NumPy may differ by a few float32 ULPs in expm1/reductions.
    if not np.allclose(actual, expected, rtol=5e-6, atol=2e-6):
        raise ValueError(f"{name} cannot be reconstructed (maximum error {error})")
    return error


def validate_record(encoded: bytes) -> dict[str, Any]:
    """Decode and verify shapes, types, routing, and prediction reconstruction.

    This validation is intentionally outside the serving benchmark.  It checks
    consistency of recorded outputs, not authorization or tamper resistance.
    """
    record = json.loads(encoded.decode("utf-8"), parse_constant=_reject_constant)
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unexpected audit schema version")
    if record.get("transform") != _TRANSFORM or record.get("dimensions") != _DIMENSIONS:
        raise ValueError("unexpected transform or dimensions")
    if not isinstance(record.get("request"), dict):
        raise ValueError("request metadata must be an object")
    members = record.get("members")
    if not isinstance(members, list) or len(members) != MEMBER_COUNT:
        raise ValueError("record must preserve all five members")

    raw_predictions = []
    seeds: list[int] = []
    maximum = {"baseline": 0.0, "prediction": 0.0, "entropy": 0.0}
    for index, member in enumerate(members):
        if member.get("index") != index:
            raise ValueError("members must retain deterministic index order")
        metadata = member.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError("member metadata must be an object")
        seed = metadata.get("seed")
        if type(seed) is not int:
            raise ValueError("member seed must be an integer")
        seeds.append(seed)
        digest = metadata.get("checkpoint_sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("member checkpoint_sha256 must be a SHA-256 hex digest")
        arrays = {
            name: _finite_float_array(
                member[name], EXPERT_SHAPE if name in _EXPERT_FIELDS else OUTPUT_SHAPE, name
            )
            for name in FLOAT_FIELDS
        }
        availability = np.asarray(member["availability"])
        _shape(availability, EXPERT_SHAPE, "availability")
        if availability.dtype != np.bool_:
            raise ValueError("availability must encode JSON booleans")
        if not np.all(availability.any(axis=-1)):
            raise ValueError("each forecast position requires an available expert")
        attention = arrays["attention"]
        if np.any(attention < 0.0) or np.any(attention[~availability] != 0.0):
            raise ValueError("routing must be nonnegative with unavailable mass exactly zero")
        _assert_close(attention.sum(axis=-1), np.ones(OUTPUT_SHAPE), "attention normalization")
        reliability = arrays["reliability"]
        if np.any(reliability < 0.0) or np.any(reliability > 1.0):
            raise ValueError("reliability must lie in [0, 1]")
        support = np.asarray(member["support_count"])
        _shape(support, OUTPUT_SHAPE, "support_count")
        if support.dtype.kind not in "iu" or not np.array_equal(
            support, np.count_nonzero(attention > 0.0, axis=-1)
        ):
            raise ValueError("support_count must encode exact integer support sizes")
        baseline = np.sum(attention * arrays["values"], axis=-1, dtype=np.float32)
        maximum["baseline"] = max(
            maximum["baseline"], _assert_close(arrays["baseline_log"], baseline, "baseline")
        )
        entropy = -np.sum(
            attention * np.log(np.maximum(attention, np.float32(1e-12))),
            axis=-1,
            dtype=np.float32,
        )
        maximum["entropy"] = max(
            maximum["entropy"], _assert_close(arrays["entropy"], entropy, "entropy")
        )
        reconstructed_raw = np.maximum(
            np.expm1(arrays["baseline_log"] + arrays["residual"]), np.float32(OUTPUT_FLOOR)
        )
        maximum["prediction"] = max(
            maximum["prediction"],
            _assert_close(arrays["prediction_raw"], reconstructed_raw, "raw member prediction"),
        )
        if np.any(arrays["prediction_raw"] < np.float32(OUTPUT_FLOOR)):
            raise ValueError("member raw predictions must obey the output floor")
        raw_predictions.append(arrays["prediction_raw"])
    if len(set(seeds)) != MEMBER_COUNT:
        raise ValueError("each of the five members must have a distinct seed")
    ensemble = _finite_float_array(
        record["ensemble_prediction_raw"], OUTPUT_SHAPE, "ensemble_prediction_raw"
    )
    mean = np.mean(np.stack(raw_predictions), axis=0, dtype=np.float32)
    ensemble_error = _assert_close(ensemble, mean, "raw ensemble prediction")
    return {
        "schema_version": SCHEMA_VERSION,
        "member_count": MEMBER_COUNT,
        "record_bytes": len(encoded),
        "seeds": seeds,
        "max_baseline_abs_error": maximum["baseline"],
        "max_prediction_abs_error": maximum["prediction"],
        "max_entropy_abs_error": maximum["entropy"],
        "max_ensemble_abs_error": ensemble_error,
    }
