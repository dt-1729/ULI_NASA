This is readme.

## Evaluating path reformulation coefficients

Run the five coefficient sets defined in `main.py` on one saved scenario:

```bash
python main.py eval_path_reformulation --scenario-path scenarios_new/nwp15_na12/scenario_004_seed144745 --methods cbf
```

The sets are `[0.1, c1, 0.1]` for `c1 = 0.1, 0.5, 1.0, 5.0, 10.0`.
The default method is `cbf`; `mep_cbf_pruned`, `slsqp`, `cbf_static`,
`slsqp_static`, and `gurobi` can also be selected with `--methods`. The
`--time-limit` applies to each solve, and `--optimizer-config-source`,
`--prune-mode`, and `--anneal-print` work as in solve mode.

Solutions are saved separately under
`<scenario>/eval_path_reformulation/c1_<value>/solution_<method>.pkl`.
`comparison_summary.json` records coefficients, objective, runtime, routes,
and schedules for each completed run. Its `completed` flag is true only after
all runs finish. Re-running the evaluation overwrites its own outputs, but
does not modify the original scenario or its normal solutions. Objective
values use different coefficients and therefore are not directly comparable
as a common objective.

For example, plot an evaluation solution with:

```bash
python main.py plot --scenario-path scenarios_new/nwp15_na12/scenario_004_seed144745/eval_path_reformulation/c1_0.5 --methods cbf
```

## Temporal violation versus c1

Run MEP-CBF for each scenario at nine logarithmically spaced `c1` values
from `1e-5` to `1e-3`, plus ten further logarithmically spaced values above
`1e-3` through `1`, keeping the other coefficients at `0.1`:

```bash
python c1_temporal_sweep.py --scenario-root scenarios_new/nwp10_na8 --output-dir scenarios_new/nwp10_na8/c1_temporal_violation_sweep_extended --extend-from scenarios_new/nwp10_na8/c1_temporal_violation_sweep
```

Omit `--extend-from` to solve all 19 weights from scratch. When supplied,
the completed original nine-weight sweep is validated and its solutions are
copied into the new output directory; the original sweep is not modified.
The plot shows the mean across scenarios of the existing temporal constraint
violation metric: the maximum, over agents, of each agent's summed normalized
edge travel-time violations. The output directory also contains per-run
solutions and a JSON summary with individual values and means. It must not
already exist; an interrupted run leaves a partial summary rather than
overwriting earlier results. `--time-limit` sets the limit per solve, and the
sweep stops if an annealing schedule is incomplete. Completing all beta
stages does not establish solver convergence.

### Cluster sweep: 1e-5 to 10

The SLURM array runs MEP-CBF for all ten `nwp10_na8` scenarios at 20
geometrically spaced weights including `1e-5` and `10` (200 solves). It runs
these weights from scratch and does not change the local sweep. From the
project directory on the IllinoisComputes cluster, after copying the code
and scenario data there:

```bash
mkdir -p slurm_logs
sbatch c1_temporal_sweep.slurm
```

The job uses `SCENARIO_ROOT`, `SWEEP_OUTPUT`, and `PYTHON_BIN` environment
variables if set. Their defaults are `scenarios_new/nwp10_na8`, its
`c1_temporal_cluster_sweep` subdirectory, and the cluster Python environment
used by the existing SLURM
scripts. `TIME_LIMIT` controls the per-solve limit in seconds (default 3600).
The array runs at most 20 tasks concurrently and writes a separate directory
for every task. Use a fresh `SWEEP_OUTPUT` for a new run.

Once all tasks succeed, copy the output directory from the cluster to the
local machine, preserving its `runs` subdirectory, and use the same ten
scenario data files locally:

```bash
python c1_temporal_sweep.py plot --scenario-root scenarios_new/nwp10_na8 --output-dir scenarios_new/nwp10_na8/c1_temporal_cluster_sweep
```

Plot mode validates all 200 outputs before producing
`temporal_violation_vs_c1.png` and `temporal_violation_summary.json` locally;
it does not run any solves or overwrite an existing plot or summary. If a
cluster task fails, its existing task
directory is not overwritten. Move that specific directory aside before
retrying the task with `sbatch --array=<task_id> c1_temporal_sweep.slurm`.
Completion of all beta stages does not establish solver convergence.

## Comparing per-beta runtimes

Compare saved solutions with:

```bash
python main.py compare --scenario-root scenarios_new --methods cbf mep_cbf_pruned slsqp
```

In addition to the usual comparison plots, this writes
`scenarios_new/comparison_metric_plots/beta_runtime_comparison.png`. Its
vertically stacked panels show the first, middle, and last scheduled beta
values by default. Each method's mean runtime is divided by MEP-CBF-P's mean
runtime at the same beta and problem size, so MEP-CBF-P is 1. The runtime axis
uses a linear scale, and each beta value appears inside its panel.
Each method has its own color and marker, consistent across the beta panels.
Only beta methods listed with `--methods` are shown in this plot. MEP-CBF-P is
loaded as the normalization baseline when needed, but is only drawn when
selected.

Specify the number of beta stages to compare, for example:

```bash
python main.py compare --scenario-root scenarios_new --methods cbf mep_cbf_pruned slsqp --n_beta_compare 5
```

Use `--beta-figsize WIDTH HEIGHT` to set the total beta comparison figure size
in inches, for example `--beta-figsize 10 18`. By default, its height scales
with the number of panels.

The stages are selected at evenly spaced indices of each saved beta schedule,
including the first and last. For a count of one, the middle stage is used.
The count must not exceed the number of scheduled stages. Each point is the mean across available
scenarios of the elapsed wall time for that beta stage, including its setup.
These are per-stage times, not cumulative runtimes, and a recorded time does
not establish that the solver converged.

The overall runtime and relative cost comparison metrics use MEP-CBF-P as
their baseline (1 and 100, respectively). The existing relative cost metric
uses the sum of agent travel times, not the saved optimizer objective. Ratios
are calculated per scenario before averaging; missing or zero baselines are
excluded. MEP-CBF-P solution files are loaded as the baseline even when the
method is not selected for display.
The vertical metric plot uses a single-row legend sized to fit the plot-box width.

The comparison summary JSON records the selected betas, means, and sample
counts. Solutions missing timing data or using incompatible selected beta values
are excluded with a warning. A timed-out run contributes only the beta stages it
actually reached. If no timing data is available, no beta-runtime plot is
created; existing solution files with `b_arr` and `compute_time_per_beta` can
be compared without re-solving.

Comparison calculations, plots, and their beta-runtime tests live in
`comparison.py`. Run those tests from this directory with:

```bash
python -m unittest comparison
```
