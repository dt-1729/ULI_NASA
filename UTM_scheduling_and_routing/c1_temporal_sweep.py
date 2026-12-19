from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import c1_temporal_cluster as cluster
import comparison
from main import solve_scenario_by_method
from scenario_io import list_scenario_dirs, load_scenario_data


def run_sweep(
    scenario_root: Path,
    output_dir: Path,
    time_limit: float,
    extend_from: Path | None = None,
) -> Path:
    scenario_dirs = list_scenario_dirs(scenario_root)
    if len({directory.name for directory in scenario_dirs}) != len(scenario_dirs):
        raise ValueError("Scenario directory names must be unique")
    weights = np.concatenate((np.logspace(-5, -3, 9), np.logspace(-3, 0, 11)[1:]))
    previous_results = {}
    if extend_from is not None:
        with (extend_from / "temporal_violation_summary.json").open(encoding="utf-8") as file:
            previous = json.load(file)
        if (
            not previous["completed"]
            or Path(previous["scenario_root"]).resolve() != scenario_root.resolve()
            or previous["method"] != "cbf"
            or previous["stagewise_cost_coefficients"] != "[0.1, c1, 0.1]"
        ):
            raise ValueError("The previous sweep is incomplete or incompatible")
        previous_results = {
            (record["scenario"], record["c1"]): record for record in previous["results"]
        }
        expected = {(directory.name, float(weight)) for directory in scenario_dirs for weight in weights[:9]}
        if len(previous_results) != len(previous["results"]) or set(previous_results) != expected:
            raise ValueError("The previous sweep does not contain all original scenario-weight pairs")

    output_dir.mkdir(parents=True, exist_ok=False)
    summary_path = output_dir / "temporal_violation_summary.json"
    summary = {
        "scenario_root": str(scenario_root.resolve()),
        "method": "cbf",
        "stagewise_cost_coefficients": "[0.1, c1, 0.1]",
        "completed": False,
        "results": [],
    }

    def save_summary() -> None:
        with summary_path.open("w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2, allow_nan=False)

    save_summary()
    for weight in weights:
        for scenario_dir in scenario_dirs:
            scenario_data = load_scenario_data(scenario_dir)
            scenario_data["mirs_constructor_kwargs"]["stagewiseCostCoeffs"] = np.array(
                [0.1, weight, 0.1]
            )
            scenario_data["source_scenario_dir"] = str(scenario_dir.resolve())
            run_dir = output_dir / scenario_dir.name / f"c1_{weight:.12g}"
            run_dir.mkdir(parents=True)
            previous_record = previous_results.get((scenario_dir.name, float(weight)))
            if previous_record is not None:
                previous_path = (extend_from / previous_record["solution_file"]).resolve()
                if not previous_path.is_relative_to(extend_from.resolve()):
                    raise ValueError(f"Solution outside the previous sweep: {previous_path}")
                with previous_path.open("rb") as file:
                    solution = pickle.load(file)
                if not np.array_equal(
                    solution["stagewise_cost_coeffs"], [0.1, weight, 0.1]
                ):
                    raise ValueError(f"Incorrect coefficients in {previous_path}")
            else:
                print(f"Solving {scenario_dir.name}, c1={weight:.6g}", flush=True)
                solution = solve_scenario_by_method(
                    run_dir, scenario_data, "cbf", time_limit=time_limit
                )
            if len(solution["compute_time_per_beta"]) != len(solution["b_arr"]):
                raise RuntimeError(f"Annealing did not finish: {scenario_dir}, c1={weight}")
            violation = comparison._temporal_constraint_violation(
                scenario_data,
                solution,
                solution["agent_routes"],
                comparison._solution_arrival_times(solution),
            )
            if not np.isfinite(violation):
                raise ValueError(f"Non-finite violation: {scenario_dir}, c1={weight}")
            if previous_record is not None:
                if not np.isclose(
                    violation, previous_record["temporal_constraint_violation"], rtol=1e-12, atol=1e-12
                ):
                    raise ValueError(f"Violation differs from previous summary: {previous_path}")
                shutil.copy2(previous_path, run_dir / "solution_cbf.pkl")
            summary["results"].append(
                {
                    "scenario": scenario_dir.name,
                    "c1": float(weight),
                    "temporal_constraint_violation": violation,
                    "runtime": float(solution["runtime"]),
                    "solution_file": str((run_dir / "solution_cbf.pkl").relative_to(output_dir)),
                }
            )
            save_summary()

    means = [
        float(np.mean([
            record["temporal_constraint_violation"]
            for record in summary["results"]
            if record["c1"] == float(weight)
        ]))
        for weight in weights
    ]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(weights, means, marker="o")
    ax.set_xscale("log")
    ax.set_xlabel(r"Path cost weight $c_1$")
    ax.set_ylabel("Mean temporal constraint violation")
    ax.set_title(f"MEP-CBF: {len(scenario_dirs)} scenarios")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    plot_path = output_dir / "temporal_violation_vs_c1.png"
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    summary["mean_temporal_constraint_violation"] = [
        {"c1": float(weight), "mean": mean, "scenario_count": len(scenario_dirs)}
        for weight, mean in zip(weights, means)
    ]
    summary["completed"] = True
    save_summary()
    return plot_path


def plot_cluster_sweep(scenario_root: Path, output_dir: Path) -> Path:
    scenarios = cluster.scenario_dirs_for_sweep(scenario_root)
    plot_path = output_dir / "temporal_violation_vs_c1.png"
    summary_path = output_dir / "temporal_violation_summary.json"
    if plot_path.exists() or summary_path.exists():
        raise FileExistsError("Output plot or summary already exists")
    records = []
    for index in range(cluster.TASK_COUNT):
        scenario_dir, weight = cluster.task_details(scenarios, index)
        run_dir = output_dir / "runs" / f"task_{index:03d}"
        with (run_dir / "result.json").open(encoding="utf-8") as file:
            record = json.load(file)
        solution_path = run_dir / "solution_cbf.pkl"
        if (
            record["task_index"] != index
            or record["scenario"] != scenario_dir.name
            or not np.isclose(record["c1"], weight, rtol=1e-12, atol=0)
            or record["solution_file"] != str(solution_path.relative_to(output_dir))
        ):
            raise ValueError(f"Incorrect task metadata in {run_dir}")
        with solution_path.open("rb") as file:
            solution = pickle.load(file)
        violation = cluster.validated_violation(
            load_scenario_data(scenario_dir), solution, record["c1"]
        )
        if not np.isclose(violation, record["temporal_constraint_violation"], rtol=1e-12, atol=1e-12):
            raise ValueError(f"Incorrect temporal violation in {run_dir}")
        records.append(record)

    means = [
        float(np.mean([
            record["temporal_constraint_violation"]
            for record in records[index:index + cluster.SCENARIO_COUNT]
        ]))
        for index in range(0, cluster.TASK_COUNT, cluster.SCENARIO_COUNT)
    ]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(cluster.WEIGHTS, means, marker="o")
    ax.set_xscale("log")
    ax.set_xlabel(r"Path cost weight $c_1$")
    ax.set_ylabel("Mean temporal constraint violation")
    ax.set_title(f"MEP-CBF: {cluster.SCENARIO_COUNT} scenarios")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    summary = {
        "scenario_root": str(scenario_root.resolve()),
        "method": "cbf",
        "stagewise_cost_coefficients": "[0.1, c1, 0.1]",
        "completed": True,
        "results": records,
        "mean_temporal_constraint_violation": [
            {"c1": float(weight), "mean": mean, "scenario_count": cluster.SCENARIO_COUNT}
            for weight, mean in zip(cluster.WEIGHTS, means)
        ],
    }
    with summary_path.open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
    return plot_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot mean temporal constraint violation over a c1 sweep."
    )
    parser.add_argument("mode", choices=("solve", "plot"), nargs="?", default="solve")
    parser.add_argument("--scenario-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--time-limit", type=float, default=3600.0)
    parser.add_argument(
        "--extend-from", type=Path, default=None,
        help="Reuse a completed nine-weight sweep from this directory.",
    )
    args = parser.parse_args()
    if args.mode == "plot":
        if args.extend_from is not None:
            parser.error("--extend-from is only supported in solve mode")
        print(f"Saved plot: {plot_cluster_sweep(args.scenario_root, args.output_dir)}")
        return
    if not np.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("--time-limit must be positive and finite")
    print(f"Saved plot: {run_sweep(args.scenario_root, args.output_dir, args.time_limit, args.extend_from)}")


if __name__ == "__main__":
    main()
