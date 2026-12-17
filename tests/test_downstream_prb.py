from __future__ import annotations

import unittest

import numpy as np

from experiments import analyze_downstream_prb as downstream


class DownstreamPrbDecisionTest(unittest.TestCase):
    def test_discrete_budget_minimizes_cost_where_linear_quantile_does_not(self) -> None:
        prediction = np.arange(1.0, 25.0).reshape(1, 24, 1)
        budget = float(downstream.constant_budget(prediction, 9.0)[0, 0])

        def cost(action: float) -> float:
            return float(
                np.sum(9.0 * np.maximum(prediction - action, 0.0))
                + np.sum(np.maximum(action - prediction, 0.0))
            )

        self.assertEqual(budget, 22.0)
        self.assertEqual(cost(budget), 258.0)
        # The empirical cost is piecewise linear; its breakpoints are the
        # forecast values. Check every breakpoint and intermediate actions.
        for candidate in np.arange(0.0, 26.0, 0.25):
            self.assertLessEqual(cost(budget), cost(float(candidate)))
        interpolated = float(np.quantile(prediction, 0.9, method="linear"))
        self.assertAlmostEqual(interpolated, 21.7)
        self.assertAlmostEqual(cost(interpolated), 259.8)
        self.assertGreater(cost(interpolated), cost(budget))

    def test_missing_future_labels_do_not_change_the_planning_action(self) -> None:
        prediction = np.arange(1.0, 25.0).reshape(1, 24, 1)
        complete_actual = np.full_like(prediction, 10.0)
        sparse_actual = np.full_like(prediction, np.nan)
        sparse_actual[0, 0, 0] = 10.0
        cells = np.asarray(["one-cell"])

        complete = downstream.cell_statistics(complete_actual, prediction, cells, 9.0)
        sparse = downstream.cell_statistics(sparse_actual, prediction, cells, 9.0)

        np.testing.assert_array_equal(complete["observed_count"], [[24]])
        np.testing.assert_array_equal(sparse["observed_count"], [[1]])
        np.testing.assert_allclose(complete["planned"] / complete["observed_count"], [[22.0]])
        np.testing.assert_allclose(sparse["planned"] / sparse["observed_count"], [[22.0]])
        np.testing.assert_array_equal(sparse["under"], [[0.0]])
        np.testing.assert_array_equal(sparse["over"], [[12.0]])

    def test_deciding_per_corruption_mask_differs_from_deciding_after_averaging(self) -> None:
        first = np.asarray([1.0] * 12 + [9.0] * 12).reshape(1, 24, 1)
        second = first[:, ::-1, :].copy()
        actual = np.full_like(first, 10.0)
        cells = np.asarray(["one-cell"])

        first_stats = downstream.cell_statistics(actual, first, cells, 1.0)
        second_stats = downstream.cell_statistics(actual, second, cells, 1.0)
        averaged_prediction_stats = downstream.cell_statistics(
            actual, (first + second) / 2.0, cells, 1.0
        )

        per_mask_under = (first_stats["under"] + second_stats["under"]) / 2.0
        np.testing.assert_array_equal(per_mask_under, [[216.0]])
        np.testing.assert_array_equal(averaged_prediction_stats["under"], [[120.0]])
        np.testing.assert_array_equal(downstream.constant_budget(first, 1.0), [[1.0]])
        np.testing.assert_array_equal(downstream.constant_budget(second, 1.0), [[1.0]])
        np.testing.assert_array_equal(
            downstream.constant_budget((first + second) / 2.0, 1.0), [[5.0]]
        )

    def test_invalid_predictions_and_costs_are_rejected(self) -> None:
        valid = np.ones((2, 4, 2), dtype=np.float64)
        invalid_predictions = {
            "missing-indicator-axis": np.ones((2, 4)),
            "empty-horizon": np.ones((2, 0, 2)),
            "negative": np.full_like(valid, -1.0),
            "nan": np.full_like(valid, np.nan),
            "infinite": np.full_like(valid, np.inf),
        }
        for name, prediction in invalid_predictions.items():
            with self.subTest(prediction=name), self.assertRaises(ValueError):
                downstream.constant_budget(prediction, 3.0)
        for cost in (0.0, -1.0, np.nan, np.inf, -np.inf):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                downstream.constant_budget(valid, cost)


class DownstreamPrbCellStatisticsTest(unittest.TestCase):
    @staticmethod
    def fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Cell b has two distinct requests, separated by cell a in input order.
        # At cost ratio 3, their constant budgets are (4, 9), (6, 2), (2, 3).
        prediction = np.asarray(
            [
                [[1, 5], [2, 6], [4, 9], [8, 10]],
                [[2, 0], [4, 1], [6, 2], [8, 3]],
                [[0, 1], [1, 1], [2, 3], [3, 4]],
            ],
            dtype=np.float64,
        )
        actual = np.asarray(
            [
                [[1, 10], [5, np.nan], [np.nan, 7], [4, 9]],
                [[8, 0], [6, 4], [2, np.nan], [np.nan, 1]],
                [[3, 2], [1, 5], [2, 3], [0, np.nan]],
            ],
            dtype=np.float64,
        )
        return actual, prediction, np.asarray(["b", "a", "b"])

    def test_hand_computed_totals_preserve_cells_indicators_and_strict_events(self) -> None:
        actual, prediction, cells = self.fixture()
        result = downstream.cell_statistics(actual, prediction, cells, 3.0)
        indices = {str(cell): index for index, cell in enumerate(result["cells"])}
        self.assertEqual(set(indices), {"a", "b"})
        self.assertEqual(len(result["cells"]), 2)
        expected = {
            "a": {
                "denominator": [16, 5], "observed_count": [3, 3],
                "under": [2, 2], "over": [4, 3],
                "shortfall_events": [1, 1], "planned": [18, 6],
            },
            "b": {
                "denominator": [16, 36], "observed_count": [7, 6],
                "under": [2, 3], "over": [6, 3],
                "shortfall_events": [2, 2], "planned": [20, 36],
            },
        }
        for cell, quantities in expected.items():
            for name, values in quantities.items():
                with self.subTest(cell=cell, statistic=name):
                    np.testing.assert_array_equal(result[name][indices[cell]], values)
        np.testing.assert_array_equal(
            3.0 * result["under"][indices["a"]] + result["over"][indices["a"]],
            [10.0, 9.0],
        )
        np.testing.assert_array_equal(
            3.0 * result["under"][indices["b"]] + result["over"][indices["b"]],
            [12.0, 12.0],
        )

    def test_all_missing_labels_are_distinct_from_observed_zero_usage(self) -> None:
        actual = np.zeros((2, 4, 2), dtype=np.float64)
        actual[0] = np.nan
        prediction = np.full_like(actual, 5.0)
        result = downstream.cell_statistics(
            actual, prediction, np.asarray(["missing", "zero"]), 3.0
        )
        indices = {str(cell): index for index, cell in enumerate(result["cells"])}
        for name in (
            "denominator", "observed_count", "under", "over", "shortfall_events", "planned"
        ):
            np.testing.assert_array_equal(result[name][indices["missing"]], [0, 0])
        np.testing.assert_array_equal(result["observed_count"][indices["zero"]], [4, 4])
        np.testing.assert_array_equal(result["denominator"][indices["zero"]], [0, 0])
        np.testing.assert_array_equal(result["over"][indices["zero"]], [20, 20])
        np.testing.assert_array_equal(result["planned"][indices["zero"]], [20, 20])

    def test_whole_cell_replication_keeps_every_request_and_observation_mask(self) -> None:
        actual, prediction, cells = self.fixture()
        original = downstream.cell_statistics(actual, prediction, cells, 3.0)
        indices = {str(cell): index for index, cell in enumerate(original["cells"])}
        # A cluster draw [b, b, a] repeats BOTH b requests, including their
        # different missing-target patterns, rather than sampling single rows.
        request_indices = np.asarray([0, 2, 0, 2, 1])
        replay = downstream.cell_statistics(
            actual[request_indices], prediction[request_indices], cells[request_indices], 3.0
        )
        for name in (
            "denominator", "observed_count", "under", "over", "shortfall_events", "planned"
        ):
            with self.subTest(statistic=name):
                expected = 2 * original[name][indices["b"]] + original[name][indices["a"]]
                np.testing.assert_array_equal(np.sum(replay[name], axis=0), expected)

    def test_invalid_shapes_cell_alignment_and_actual_values_are_rejected(self) -> None:
        actual, prediction, cells = self.fixture()
        cases = [
            (actual[:, :, :1], prediction, cells),
            (actual, prediction, cells[:2]),
            (actual, prediction, cells[:, None]),
            (np.full_like(actual, np.inf), prediction, cells),
            (np.full_like(actual, -1.0), prediction, cells),
        ]
        for index, (bad_actual, bad_prediction, bad_cells) in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                downstream.cell_statistics(bad_actual, bad_prediction, bad_cells, 3.0)


if __name__ == "__main__":
    unittest.main()
