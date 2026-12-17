from __future__ import annotations

import copy
import json
import unittest

import numpy as np

from experiments.serving_audit_record import (
    EXPERT_SHAPE,
    OUTPUT_SHAPE,
    OUTPUT_FLOOR,
    SCHEMA_VERSION,
    serialize_record,
    validate_record,
)


def fixture():
    captures = []
    metadata = []
    for index in range(5):
        values = np.full(EXPERT_SHAPE, 0.25 + index * 0.5, dtype=np.float32)
        values[..., 1] += np.float32(0.125)
        available = np.ones(EXPERT_SHAPE, dtype=bool)
        available[..., 2] = False
        attention = np.zeros(EXPERT_SHAPE, dtype=np.float32)
        attention[..., 0] = np.float32(0.75)
        attention[..., 1] = np.float32(0.25)
        reliability = available.astype(np.float32)
        baseline = np.sum(values * attention, axis=-1, dtype=np.float32)
        residual = np.full(OUTPUT_SHAPE, -0.5 + index * 0.125, dtype=np.float32)
        prediction = np.maximum(np.expm1(baseline + residual), np.float32(OUTPUT_FLOOR))
        entropy = -np.sum(
            attention * np.log(np.maximum(attention, np.float32(1e-12))),
            axis=-1,
            dtype=np.float32,
        )
        captures.append(
            {
                "values": values,
                "availability": available,
                "reliability": reliability,
                "attention": attention,
                "baseline_log": baseline,
                "residual": residual,
                "entropy": entropy,
                "prediction_raw": prediction,
            }
        )
        metadata.append(
            {
                "seed": 42 + index,
                "checkpoint_sha256": f"{index + 1:064x}",
                "transform_version": "test-frozen-transform-v1",
            }
        )
    request = {"request_id": "匿名小区-17", "target_start": "2024-08-12T00:00:00"}
    ensemble = np.mean(
        np.stack([capture["prediction_raw"] for capture in captures]), axis=0, dtype=np.float32
    )
    return captures, metadata, request, ensemble


class ServingAuditRecordTest(unittest.TestCase):
    def test_cpu_tensor_capture_matches_numpy_ipc_capture_bytes(self):
        import torch

        captures, metadata, request, ensemble = fixture()
        tensors = [
            {name: torch.from_numpy(value) for name, value in capture.items()}
            for capture in captures
        ]
        self.assertEqual(
            serialize_record(tensors, metadata, request, torch.from_numpy(ensemble)),
            serialize_record(captures, metadata, request, ensemble),
        )

    def test_complete_record_roundtrips_all_five_members_without_rounding(self):
        captures, metadata, request, ensemble = fixture()
        encoded = serialize_record(captures, metadata, request, ensemble)
        decoded = json.loads(encoded)
        summary = validate_record(encoded)
        self.assertEqual(decoded["schema_version"], SCHEMA_VERSION)
        self.assertEqual(decoded["request"], request)
        self.assertIn("匿名小区".encode("utf-8"), encoded)
        self.assertNotIn(b"NaN", encoded)
        self.assertNotIn(b": ", encoded)
        self.assertEqual(summary["member_count"], 5)
        self.assertEqual(summary["record_bytes"], len(encoded))
        self.assertEqual(summary["seeds"], [42, 43, 44, 45, 46])
        for original, original_metadata, member in zip(captures, metadata, decoded["members"]):
            self.assertEqual(member["metadata"], original_metadata)
            for name, value in original.items():
                self.assertTrue(np.array_equal(np.asarray(member[name]), value))
            self.assertIs(type(member["availability"][0][0][0]), bool)
            self.assertIs(type(member["support_count"][0][0]), int)
            self.assertEqual(member["support_count"][0][0], 2)
        self.assertTrue(np.array_equal(np.asarray(decoded["ensemble_prediction_raw"]), ensemble))

    def test_log_averaging_cannot_replace_individual_member_records(self):
        captures, metadata, request, ensemble = fixture()
        averaged_log = np.mean(
            np.stack([c["baseline_log"] + c["residual"] for c in captures]),
            axis=0,
            dtype=np.float32,
        )
        wrong = np.maximum(np.expm1(averaged_log), np.float32(OUTPUT_FLOOR))
        self.assertGreater(float(np.max(np.abs(wrong - ensemble))), 0.5)
        encoded = serialize_record(captures, metadata, request, wrong)
        with self.assertRaisesRegex(ValueError, "raw ensemble prediction"):
            validate_record(encoded)

    def test_floor_is_applied_to_each_member_before_averaging(self):
        captures, metadata, request, ensemble = fixture()
        self.assertTrue(np.all(captures[0]["prediction_raw"] == np.float32(OUTPUT_FLOOR)))
        result = validate_record(serialize_record(captures, metadata, request, ensemble))
        self.assertEqual(result["max_prediction_abs_error"], 0.0)

    def test_nonfinite_values_are_rejected_by_json_encoding(self):
        for nonfinite in (np.nan, np.inf, -np.inf):
            with self.subTest(nonfinite=nonfinite):
                captures, metadata, request, ensemble = fixture()
                captures[3]["residual"][0, 0] = nonfinite
                with self.assertRaises(ValueError):
                    serialize_record(captures, metadata, request, ensemble)

    def test_boolean_masks_float32_and_shapes_are_required(self):
        for field, value in (
            ("availability", np.ones(EXPERT_SHAPE, dtype=np.uint8)),
            ("values", np.ones(EXPERT_SHAPE, dtype=np.float64)),
            ("attention", np.ones((1, *EXPERT_SHAPE), dtype=np.float32)),
            ("entropy", np.ones((24, 1), dtype=np.float32)),
        ):
            with self.subTest(field=field):
                captures, metadata, request, ensemble = fixture()
                captures[0][field] = value
                with self.assertRaises(ValueError):
                    serialize_record(captures, metadata, request, ensemble)

    def test_member_count_and_metadata_provenance_are_checked(self):
        captures, metadata, request, ensemble = fixture()
        with self.assertRaisesRegex(ValueError, "exactly five"):
            serialize_record(captures[:1], metadata[:1], request, ensemble)
        metadata[1]["seed"] = 42
        with self.assertRaisesRegex(ValueError, "distinct seed"):
            validate_record(serialize_record(captures, metadata, request, ensemble))
        metadata[1]["seed"] = 43
        metadata[0]["checkpoint_sha256"] = "not-a-hash"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            validate_record(serialize_record(captures, metadata, request, ensemble))

    def test_modified_routing_and_support_are_detected(self):
        encoded = serialize_record(*fixture())
        original = json.loads(encoded)
        for field, replacement in (
            ("support_count", 2.0),
            ("support_count", 3),
            ("availability", 1),
            ("baseline_log", 99.0),
            ("entropy", 0.0),
        ):
            with self.subTest(field=field, replacement=replacement):
                modified = copy.deepcopy(original)
                if field == "availability":
                    modified["members"][0][field][0][0][0] = replacement
                else:
                    modified["members"][0][field][0][0] = replacement
                with self.assertRaises(ValueError):
                    validate_record(json.dumps(modified).encode("utf-8"))
        modified = copy.deepcopy(original)
        modified["members"][0]["attention"][0][0][2] = 0.25
        with self.assertRaisesRegex(ValueError, "unavailable"):
            validate_record(json.dumps(modified).encode("utf-8"))

    def test_float32_wire_values_cannot_be_silently_rounded(self):
        captures, metadata, request, ensemble = fixture()
        encoded = serialize_record(captures, metadata, request, ensemble)
        decoded = json.loads(encoded)
        # A plausible decimal rounded to six places need not preserve float32.
        decoded["members"][0]["entropy"][0][0] = 0.562335
        with self.assertRaisesRegex(ValueError, "exact representation of float32"):
            validate_record(json.dumps(decoded).encode("utf-8"))


if __name__ == "__main__":
    unittest.main()
