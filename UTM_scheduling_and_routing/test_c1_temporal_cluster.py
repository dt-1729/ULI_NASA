import contextlib
import io
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import c1_temporal_cluster as sweep
import c1_temporal_sweep as local_sweep


class ClusterSweepTests(unittest.TestCase):
    def test_array_tasks_and_aggregation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output = root / "output"
            scenarios = [root / f"scenario_{i:03d}" for i in range(10)]

            def load(path):
                return {"mirs_constructor_kwargs": {}, "scenario": path.name}

            def solve(run_dir, data, method, time_limit):
                weight = data["mirs_constructor_kwargs"]["stagewiseCostCoeffs"][1]
                multiplier = int(data["scenario"][-3:]) + 1
                solution = {
                    "stagewise_cost_coeffs": [0.1, weight, 0.1],
                    "agent_routes": [[0, 1]],
                    "agent_schedules": [[0, 1 - multiplier * weight * 0.001]],
                    "dist_mat": [[0, 2], [2, 0]],
                    "speed_lim_mat": [[1, 2]],
                    "b_arr": [1],
                    "compute_time_per_beta": [0.1],
                    "runtime": 0.1,
                }
                with (run_dir / "solution_cbf.pkl").open("wb") as file:
                    pickle.dump(solution, file)
                return solution

            with (
                patch.object(sweep, "list_scenario_dirs", return_value=scenarios),
                patch.object(sweep, "load_scenario_data", side_effect=load),
                patch.object(sweep, "solve_scenario_by_method", side_effect=solve),
                patch.object(local_sweep, "load_scenario_data", side_effect=load),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with self.assertRaises(FileNotFoundError):
                    local_sweep.plot_cluster_sweep(root, output)
                for index in range(sweep.TASK_COUNT):
                    sweep.solve_task(root, output, index, 10)
                with self.assertRaises(FileExistsError):
                    sweep.solve_task(root, output, 0, 10)

                result_file = output / "runs/task_000/result.json"
                original = result_file.read_text()
                record = json.loads(original)
                record["c1"] = 10
                result_file.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "Incorrect task metadata"):
                    local_sweep.plot_cluster_sweep(root, output)

                record = json.loads(original)
                record["c1"] *= 1 + 1e-13
                result_file.write_text(json.dumps(record))
                solution_file = output / record["solution_file"]
                with solution_file.open("rb") as file:
                    solution = pickle.load(file)
                solution["stagewise_cost_coeffs"][1] = record["c1"]
                with solution_file.open("wb") as file:
                    pickle.dump(solution, file)

                with (
                    patch("sys.argv", [
                        "c1_temporal_sweep.py", "plot",
                        "--scenario-root", str(root), "--output-dir", str(output),
                    ]),
                    patch.object(local_sweep, "solve_scenario_by_method", side_effect=AssertionError),
                ):
                    local_sweep.main()
                self.assertTrue((output / "temporal_violation_vs_c1.png").is_file())
                with self.assertRaises(FileExistsError):
                    local_sweep.plot_cluster_sweep(root, output)

            summary = json.loads((output / "temporal_violation_summary.json").read_text())
            means = summary["mean_temporal_constraint_violation"]
            self.assertTrue(summary["completed"])
            self.assertEqual(len(summary["results"]), 200)
            self.assertEqual(len(means), 20)
            np.testing.assert_allclose([row["c1"] for row in means], np.geomspace(1e-5, 10, 20))
            np.testing.assert_allclose([row["mean"] for row in means], 0.0055 * sweep.WEIGHTS)
            self.assertTrue(all(row["scenario_count"] == 10 for row in means))

    def test_rejects_wrong_scenario_count_and_invalid_index(self):
        with patch.object(sweep, "list_scenario_dirs", return_value=[Path("one")]):
            with self.assertRaisesRegex(ValueError, "Expected 10 scenarios"):
                sweep.scenario_dirs_for_sweep(Path("."))
        with self.assertRaises(ValueError):
            sweep.task_details([Path(str(i)) for i in range(10)], 200)


if __name__ == "__main__":
    unittest.main()
