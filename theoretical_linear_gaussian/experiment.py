"""Synthetic-only bridge from the theoretical generator to the generic loop."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import time

import numpy as np

from adaptation_loop import iter_adaptation_tasks
from data_loading import Environment, EnvironmentSet
from experiment_runner import Evaluation, load_experiment, run_experiment, save_experiment
from methods import ALGORITHMS, SOURCE_ONLY_METHOD_NAMES
from scoring import TaskScore, aggregate_task_first_scores, score_experiment_file
from performance_plots import plot_baseline_mse_ratios
from score_plots import plot_score_distributions, plot_task_first_aggregate_histograms
from theoretical_linear_gaussian.data import (
    DEFAULT_SOURCE_SAMPLES,
    DEFAULT_LOG10_SIGMA_SQUARED,
    DEFAULT_LOG10_TAU_SQUARED,
    LinearGaussianDatasetCollection,
    generate_datasets,
)


DEFAULT_NUM_STRUCTURAL_DRAWS = 20


def _make_oracle_mixed_risk_estimator(*, sigma_squared: float, tau_squared: float):
    """Population-tuned, source-centered finite-sample mixed-risk fit."""
    if not np.isfinite(sigma_squared) or sigma_squared <= 0 or not np.isfinite(tau_squared) or tau_squared < 0:
        raise ValueError("Invalid theoretical mixed-risk parameters")

    def fit(task, *, loss="mse", optimizer="pseudoinverse"):
        from methods import LinearModel, fit_linear_regression

        if loss != "mse" or optimizer != "pseudoinverse":
            raise ValueError("Theoretical mixed risk supports MSE and pseudoinverse OLS only")
        sources = tuple(task.source_environments.values())
        source_fits = [fit_linear_regression(env.x, env.y, loss=loss, optimizer=optimizer) for env in sources]
        dim, count = task.target_x.shape[1], float(len(sources))
        source_sizes = np.asarray([env.n_samples for env in sources], dtype=float)
        a = tau_squared / dim * (1 + 1 / count) + sigma_squared / count**2 * float(np.sum(1 / source_sizes))
        source_mean = np.mean([item.coefficients for item in source_fits], axis=0)
        precision = task.target_x.T @ task.target_x / sigma_squared + np.eye(dim) / a
        rhs = task.target_x.T @ task.target_y / sigma_squared + source_mean / a
        return LinearModel(coefficients=np.linalg.solve(precision, rhs))

    return fit


@dataclass(frozen=True)
class TheoreticalExperiment:
    data: LinearGaussianDatasetCollection
    evaluations: tuple[Evaluation, ...]
    scores: tuple[TaskScore, ...]


def run_theoretical_experiment(
    *,
    output_file: str | Path,
    target_train_samples: int | None = None,
    test_samples_per_environment: int = 4_000,
    num_beta0_draws: int = DEFAULT_NUM_STRUCTURAL_DRAWS,
    n_subsets: int = 5,
    methods: tuple[str, ...] = (
        "source_only_ols", "target_only_ols", "mixed_risk", "feature_augmentation",
    ),
    seed: int = 0,
    subset_seed: int = 0,
    bootstrap_replicates: int = 500,
    evaluate: bool = True,
    append: bool = True,
    score_output_file: str | Path | None = None,
    plot_output_dir: str | Path | None = None,
    plots: bool = True,
    per_method_output_dir: str | Path | None = None,
    **generator_parameters: object,
) -> TheoreticalExperiment:
    """Run leave-one-environment-out experiments for independent beta_0 draws.

    Every structural draw contains five source-style and one target-style
    environments.  Each of those six environments is used once as the target;
    sources are restricted to the remaining five environments from the same
    draw.  The scoring oracle is the known population value ``sigma_squared``;
    no empirical full-target reference is fitted.
    """
    if generator_parameters.get("source_samples_per_environment") is not None:
        source_train_samples = int(generator_parameters["source_samples_per_environment"])
    else:
        source_train_samples = DEFAULT_SOURCE_SAMPLES
    target_train_samples = source_train_samples if target_train_samples is None else target_train_samples
    synthetic_algorithms = {
        "mixed_risk": _make_oracle_mixed_risk_estimator(
            sigma_squared=float(10.0 ** float(generator_parameters.get("log10_sigma_squared", DEFAULT_LOG10_SIGMA_SQUARED))),
            tau_squared=float(10.0 ** float(generator_parameters.get("log10_tau_squared", DEFAULT_LOG10_TAU_SQUARED))),
        )
    }
    missing = set(methods) - set(ALGORITHMS) - set(synthetic_algorithms)
    if missing:
        raise ValueError(f"Unknown methods: {sorted(missing)}")
    output_path = Path(output_file)
    method_output_dir = Path(per_method_output_dir) if per_method_output_dir is not None else None
    if append and method_output_dir is not None and method_output_dir.exists():
        print(f"Loading existing per-method loss artifacts: {method_output_dir}", flush=True)
        existing = load_experiment(method_output_dir, method_names=methods)
        print(f"Loaded {len(existing)} existing evaluations.", flush=True)
    elif append and output_path.exists():
        size_mib = output_path.stat().st_size / 2**20
        print(f"Loading existing loss artifact ({size_mib:.0f} MiB): {output_path}", flush=True)
        existing = load_experiment(output_path)
        print(f"Loaded {len(existing)} existing evaluations.", flush=True)
    else:
        existing = []
    existing_methods = {item.method_name for item in existing}
    required = {"source_only_ols", "target_only_ols"}
    if evaluate and not required.issubset(set(methods) | existing_methods):
        raise ValueError(
            "Theoretical scoring requires source_only_ols and target_only_ols, "
            "either in this run or already saved in the output file"
        )
    print("Generating theoretical datasets and deterministic target subsets...", flush=True)
    data = generate_datasets(
        seed=seed,
        num_beta0_draws=num_beta0_draws,
        target_train_samples=target_train_samples,
        target_test_samples=test_samples_per_environment,
        source_test_samples=test_samples_per_environment,
        **generator_parameters,
    )
    new_evaluations: list[Evaluation] = []
    oracle_mse_by_target: dict[str, float] = {}
    task_lists = []
    environment_sets = []
    for dataset in data.datasets:
        train, test = _environment_sets(dataset)
        environment_sets.append((dataset, train, test))
        budget_grid = theoretical_target_budgets(data.dimension, dataset.target_train.x.shape[0])
        task_lists.append(list(iter_adaptation_tasks(train, n_subsets=n_subsets, seed=subset_seed, budgets=budget_grid)))
    print("Starting model fitting.", flush=True)
    training_progress = _ProgressBar("Training", _expected_evaluations(task_lists, methods))
    for (dataset, train, test), tasks in zip(environment_sets, task_lists, strict=True):
        oracle_mse_by_target.update({name: dataset.sigma_squared for name in train})
        new_evaluations.extend(
            run_experiment(
                tasks, test, methods, algorithm_overrides=synthetic_algorithms,
                on_evaluation=lambda _evaluation: training_progress.update(),
            )
        )
    training_progress.close()
    evaluations = _merge_evaluations(existing, new_evaluations)
    print("Writing loss artifact(s)...", flush=True)
    if method_output_dir is None:
        save_experiment(output_path, evaluations, loss="mse", optimizer="pseudoinverse")
    else:
        for method in methods:
            method_evaluations = [item for item in evaluations if item.method_name == method]
            save_experiment(method_output_dir / f"{method}.npz", method_evaluations,
                            loss="mse", optimizer="pseudoinverse")
    scoring_progress = _ProgressBar(
        "Scoring",
        _expected_bootstraps(task_lists, evaluations, bootstrap_replicates),
    ) if evaluate else None
    effective_score_path = Path(score_output_file) if score_output_file is not None else output_path.parent / f"{output_path.stem}_scores.json"
    scores = (
        score_experiment_file(
            output_path,
            methods=sorted({item.method_name for item in evaluations}),
            bootstrap_replicates=bootstrap_replicates,
            seed=seed,
            oracle_mse_by_target=oracle_mse_by_target,
            on_bootstrap=scoring_progress.update if scoring_progress is not None else None,
            output_file=effective_score_path,
        )
        if evaluate else []
    )
    if scoring_progress is not None:
        scoring_progress.close()
    aggregate_path = output_path.parent / f"{output_path.stem}_aggregate_scores.json"
    if evaluate:
        aggregate_task_first_scores(effective_score_path, output_file=aggregate_path)
    if plots:
        destination = Path(plot_output_dir) if plot_output_dir is not None else output_path.parent / f"{output_path.stem}_plots"
        for method in sorted({item.method_name for item in evaluations} - {"source_only_ols", "target_only_ols"}):
            plot_baseline_mse_ratios(
                output_path, method, destination / f"{method}_vs_selected_baseline.png",
                oracle_mse_by_target=oracle_mse_by_target,
                title=method.replace("_", " ").title(),
            )
    if scores and score_output_file is not None:
        score_destination = Path(plot_output_dir) if plot_output_dir is not None else output_path.parent / f"{output_path.stem}_plots"
        plot_score_distributions(score_output_file, score_destination / "score_distributions")
        plot_task_first_aggregate_histograms(aggregate_path, score_destination / "aggregate_score_histograms")
    return TheoreticalExperiment(data, tuple(evaluations), tuple(scores))


def score_theoretical_experiment(
    loss_file: str | Path,
    *,
    sigma_squared: float,
    bootstrap_replicates: int = 500,
    seed: int = 0,
    output_file: str | Path | None = None,
) -> list[TaskScore]:
    """Re-score an existing theoretical loss artifact without retraining."""
    evaluations = load_experiment(loss_file)
    oracle_mse_by_target = {item.target_name: sigma_squared for item in evaluations}
    return score_experiment_file(
        loss_file,
        methods=sorted({item.method_name for item in evaluations}),
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
        oracle_mse_by_target=oracle_mse_by_target,
        output_file=output_file,
    )


def plot_theoretical_experiment(
    loss_file: str | Path,
    *,
    sigma_squared: float,
    output_dir: str | Path,
    score_file: str | Path | None = None,
    aggregate_file: str | Path | None = None,
) -> None:
    """Regenerate all theoretical plots from saved artifacts without fitting."""
    evaluations = load_experiment(loss_file)
    oracle_mse_by_target = {item.target_name: sigma_squared for item in evaluations}
    methods = sorted({item.method_name for item in evaluations} - {"source_only_ols", "target_only_ols"})
    output = Path(output_dir)
    for method in methods:
        plot_baseline_mse_ratios(
            loss_file, method, output / f"{method}_vs_selected_baseline.png",
            oracle_mse_by_target=oracle_mse_by_target, title=method.replace("_", " ").title(),
        )
    if score_file is not None:
        plot_score_distributions(score_file, output / "score_distributions")
    if aggregate_file is not None:
        plot_task_first_aggregate_histograms(aggregate_file, output / "aggregate_score_histograms")


def _merge_evaluations(existing: list[Evaluation], new: list[Evaluation]) -> list[Evaluation]:
    """Replace matching fits so a method can be rerun without duplicates."""
    def key(item: Evaluation) -> tuple[str, str, int, int]:
        return item.target_name, item.method_name, item.budget, item.subset_number

    merged = {key(item): item for item in existing}
    merged.update({key(item): item for item in new})
    return [merged[key] for key in sorted(merged)]


def _expected_evaluations(task_lists: list[list], methods: tuple[str, ...]) -> int:
    """Count actual saved fits; source-only OLS is saved once per target."""
    source_methods = set(methods) & SOURCE_ONLY_METHOD_NAMES
    non_source_count = len(methods) - len(source_methods)
    total = 0
    for tasks in task_lists:
        target_names = {task.target_name for task in tasks}
        total += len(tasks) * non_source_count + len(target_names) * len(source_methods)
    return total


def _expected_bootstraps(
    task_lists: list[list], evaluations: list[Evaluation], bootstrap_replicates: int
) -> int:
    methods = {item.method_name for item in evaluations}
    score_calls = 0
    for tasks in task_lists:
        budgets_by_target: dict[str, set[int]] = {}
        for task in tasks:
            budgets_by_target.setdefault(task.target_name, set()).add(task.budget)
        score_calls += sum(2 * min(3, max(0, len(budgets) - 1)) for budgets in budgets_by_target.values())
    return max(1, score_calls * len(methods) * bootstrap_replicates)


def theoretical_target_budgets(dimension: int, target_train_size: int) -> tuple[int, ...]:
    """Return d/2, 3d/2, 3d, 6d, ... with a final full-data budget."""
    if dimension < 1 or target_train_size < 1:
        raise ValueError("dimension and target_train_size must be positive")
    first = max(1, (dimension + 1) // 2)
    second = max(first + 1, (3 * dimension + 1) // 2)
    values: list[int] = []
    budget = first
    while budget < target_train_size:
        values.append(budget)
        budget = second if budget == first else budget * 2
    if not values or values[-1] != target_train_size:
        values.append(target_train_size)
    return tuple(values)


class _ProgressBar:
    def __init__(self, label: str, total: int) -> None:
        self.label = label
        self.total = max(total, 1)
        self.count = 0
        self.start = time.monotonic()
        self.last_render = 0.0
        self._render(force=True)

    def update(self) -> None:
        self.count += 1
        self._render()

    def close(self) -> None:
        self._render(force=True)
        sys.stdout.write("\n")
        sys.stdout.flush()

    def _render(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last_render < 0.2:
            return
        self.last_render = now
        completed = min(self.count, self.total)
        fraction = completed / self.total
        width = 24
        filled = int(width * fraction)
        elapsed = now - self.start
        eta = (elapsed / completed * (self.total - completed)) if completed else float("nan")
        eta_text = "--:--" if not np.isfinite(eta) else _format_duration(eta)
        sys.stdout.write(
            f"\r{self.label}: [{'#' * filled}{'.' * (width - filled)}] "
            f"{completed}/{self.total} elapsed {_format_duration(elapsed)} ETA {eta_text}"
        )
        sys.stdout.flush()


def _format_duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _environment_sets(dataset) -> tuple[EnvironmentSet, EnvironmentSet]:
    prefix = f"beta0_{dataset.beta0_index:03d}"
    train: EnvironmentSet = {}
    test: EnvironmentSet = {}
    for source_train, source_test in zip(
        dataset.source_environments, dataset.source_test_environments, strict=True
    ):
        name = f"{prefix}/{source_train.name}"
        train[name] = Environment(name, source_train.x, source_train.y)
        test[name] = Environment(name, source_test.x, source_test.y)
    target_name = f"{prefix}/{dataset.target_train.name}"
    train[target_name] = Environment(target_name, dataset.target_train.x, dataset.target_train.y)
    test[target_name] = Environment(target_name, dataset.target_test.x, dataset.target_test.y)
    return train, test
