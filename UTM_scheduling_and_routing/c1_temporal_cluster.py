from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import comparison
from main import solve_scenario_by_method
from scenario_io import list_scenario_dirs, load_scenario_data


WEIGHTS = np.geomspace(1e-5, 10.0, 20)
SCENARIO_COUNT = 10
TASK_COUNT = len(WEIGHTS) * SCENARIO_COUNT


def scenario_dirs_for_sweep(scenario_root: Path) -> list[Path]:
    scenarios = list_scenario_dirs(scenario_root)
    if len(scenarios) != SCENARIO_COUNT:
        raise ValueError(f"Expected {SCENARIO_COUNT} scenarios, found {len(scenarios)}")
    if len({path.name for path in scenarios}) != len(scenarios):
        raise ValueError("Scenario directory names must be unique")
    return scenarios


def task_details(scenarios: list[Path], index: int) -> tuple[Path, float]:
    if index < 0 or index >= TASK_COUNT:
        raise ValueError(f"Task index must be between 0 and {TASK_COUNT - 1}")
    weight_index, scenario_index = divmod(index, SCENARIO_COUNT)
    return scenarios[scenario_index], float(WEIGHTS[weight_index])


def validated_violation(scenario_data: dict, solution: dict, weight: float) -> float:
    if not np.array_equal(solution["stagewise_cost_coeffs"], [0.1, weight, 0.1]):
        raise ValueError("Solution has incorrect cost coefficients")
    if not len(solution["b_arr"]) or len(solution["compute_time_per_beta"]) != len(solution["b_arr"]):
        raise RuntimeError("Annealing did not finish")
    violation = comparison._temporal_constraint_violation(
        scenario_data, solution, solution["agent_routes"],
        comparison._solution_arrival_times(solution),
    )
    if not np.isfinite(violation):
        raise ValueError("Non-finite temporal constraint violation")
    return violation


def solve_task(scenario_root: Path, output_dir: Path, index: int, time_limit: float) -> None:
    if not np.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("Time limit must be positive and finite")
    scenarios = scenario_dirs_for_sweep(scenario_root)
    scenario_dir, weight = task_details(scenarios, index)
    run_dir = output_dir / "runs" / f"task_{index:03d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    scenario_data = load_scenario_data(scenario_dir)
    scenario_data["mirs_constructor_kwargs"]["stagewiseCostCoeffs"] = np.array([0.1, weight, 0.1])
    scenario_data["source_scenario_dir"] = str(scenario_dir.resolve())
    print(f"Task {index}: {scenario_dir.name}, c1={weight:.8g}", flush=True)
    solution = solve_scenario_by_method(run_dir, scenario_data, "cbf", time_limit=time_limit)
    violation = validated_violation(scenario_data, solution, weight)
    if not (run_dir / "solution_cbf.pkl").is_file():
        raise FileNotFoundError(f"Solver did not save its solution in {run_dir}")
    record = {
        "task_index": index,
        "scenario": scenario_dir.name,
        "c1": weight,
        "temporal_constraint_violation": violation,
        "runtime": float(solution["runtime"]),
        "solution_file": str((run_dir / "solution_cbf.pkl").relative_to(output_dir)),
    }
    with (run_dir / "result.json").open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2, allow_nan=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one cluster c1 sweep task.")
    parser.add_argument("mode", choices=("solve",))
    parser.add_argument("--scenario-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-index", type=int, required=True)
    parser.add_argument("--time-limit", type=float, default=3600.0)
    args = parser.parse_args()
    solve_task(args.scenario_root, args.output_dir, args.task_index, args.time_limit)


if __name__ == "__main__":
    main()
