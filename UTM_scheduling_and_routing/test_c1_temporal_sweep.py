import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import c1_temporal_sweep


class C1TemporalSweepTests(unittest.TestCase):
    def test_sweep_averages_each_weight_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            scenarios = [root / "scenario_1", root / "scenario_2"]
            output = root / "output"
            calls = []

            def load_scenario(path):
                return {"mirs_constructor_kwargs": {}, "scenario": path.name}

            def solve(run_dir, data, method, time_limit):
                weight = data["mirs_constructor_kwargs"]["stagewiseCostCoeffs"][1]
                multiplier = 1 if data["scenario"] == "scenario_1" else 2
                calls.append((float(weight), method, time_limit))
                solution = {
                    "agent_routes": [[0, 1]],
                    "agent_schedules": [[0, 1 - multiplier * weight]],
                    "dist_mat": [[0, 2], [2, 0]],
                    "speed_lim_mat": [[1, 2]],
                    "stagewise_cost_coeffs": [0.1, weight, 0.1],
                    "b_arr": [1],
                    "compute_time_per_beta": [0.1],
                    "runtime": 0.1,
                }
                with (run_dir / "solution_cbf.pkl").open("wb") as file:
                    pickle.dump(solution, file)
                return solution

            with (
                patch.object(c1_temporal_sweep, "list_scenario_dirs", return_value=scenarios),
                patch.object(c1_temporal_sweep, "load_scenario_data", side_effect=load_scenario),
                patch.object(c1_temporal_sweep, "solve_scenario_by_method", side_effect=solve),
            ):
                plot = c1_temporal_sweep.run_sweep(root, output, 20)
                self.assertTrue(plot.is_file())
                with self.assertRaises(FileExistsError):
                    c1_temporal_sweep.run_sweep(root, output, 20)

                summary_path = output / "temporal_violation_summary.json"
                summary = json.loads(summary_path.read_text())
                self.assertTrue(summary["completed"])
                self.assertEqual(len(calls), 38)
                self.assertEqual(len(summary["results"]), 38)
                weights = np.concatenate((np.logspace(-5, -3, 9), np.logspace(-3, 0, 11)[1:]))
                means = summary["mean_temporal_constraint_violation"]
                np.testing.assert_allclose([row["c1"] for row in means], weights)
                np.testing.assert_allclose([row["mean"] for row in means], 1.5 * weights)
                self.assertTrue(all(row["scenario_count"] == 2 for row in means))

                summary["results"] = [row for row in summary["results"] if row["c1"] <= 0.001]
                summary["mean_temporal_constraint_violation"] = means[:9]
                summary_path.write_text(json.dumps(summary))
                original_summary = summary_path.read_text()
                calls.clear()
                extended = root / "extended"
                c1_temporal_sweep.run_sweep(root, extended, 20, extend_from=output)
                extended_summary = json.loads((extended / "temporal_violation_summary.json").read_text())
                self.assertEqual(len(calls), 20)
                self.assertEqual(summary_path.read_text(), original_summary)
                self.assertEqual(len(extended_summary["results"]), 38)
                self.assertTrue(all(
                    (extended / row["solution_file"]).is_file()
                    for row in extended_summary["results"]
                ))
                np.testing.assert_allclose(
                    [row["mean"] for row in extended_summary["mean_temporal_constraint_violation"]],
                    1.5 * weights,
                )

    def test_incomplete_annealing_does_not_produce_a_plot(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output = root / "output"
            with (
                patch.object(c1_temporal_sweep, "list_scenario_dirs", return_value=[root / "scenario"]),
                patch.object(
                    c1_temporal_sweep,
                    "load_scenario_data",
                    return_value={"mirs_constructor_kwargs": {}},
                ),
                patch.object(
                    c1_temporal_sweep,
                    "solve_scenario_by_method",
                    return_value={"b_arr": [1, 2], "compute_time_per_beta": [0.1]},
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "Annealing did not finish"):
                    c1_temporal_sweep.run_sweep(root, output, 20)
            summary = json.loads((output / "temporal_violation_summary.json").read_text())
            self.assertFalse(summary["completed"])
            self.assertEqual(summary["results"], [])
            self.assertFalse((output / "temporal_violation_vs_c1.png").exists())


if __name__ == "__main__":
    unittest.main()
