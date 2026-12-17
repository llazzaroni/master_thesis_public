"""Fit selected methods, evaluate target test losses, and save reproducible runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np

from adaptation_loop import AdaptationTask
from data_loading import Environment, EnvironmentSet
from methods import ALGORITHMS, Algorithm, LinearModel, PredictiveModel, SOURCE_ONLY_METHOD_NAMES


@dataclass(frozen=True)
class Evaluation:
    """One fitted method and its per-observation target-test losses."""

    target_name: str
    method_name: str
    budget: int
    subset_number: int
    coefficients: np.ndarray | None
    target_indices: np.ndarray
    test_losses: np.ndarray


def run_experiment(
    tasks: Iterable[AdaptationTask],
    test_environments: EnvironmentSet,
    method_names: list[str] | tuple[str, ...],
    *,
    loss: str = "mse",
    optimizer: str = "pseudoinverse",
    algorithm_overrides: Mapping[str, Algorithm] | None = None,
    on_evaluation: Callable[[Evaluation], None] | None = None,
    output_file: str | Path | None = None,
) -> list[Evaluation]:
    """Fit every method for every task and return target-test MSE arrays.

    If ``output_file`` is supplied, all fitted coefficient vectors and losses
    are saved in one unpickled ``.npz`` file after the complete run succeeds.
    """
    available_algorithms = {**ALGORITHMS, **(algorithm_overrides or {})}
    unknown = [name for name in method_names if name not in available_algorithms]
    if unknown:
        raise ValueError(f"Unknown algorithms: {', '.join(unknown)}")
    if len(set(method_names)) != len(method_names):
        raise ValueError("Algorithm names must be distinct")
    algorithms = [available_algorithms[name] for name in method_names]
    evaluations: list[Evaluation] = []
    source_cache: dict[tuple[str, str], tuple[PredictiveModel, np.ndarray]] = {}
    for task in tasks:
        test = _get_test_environment(task, test_environments)
        for method_name, algorithm in zip(method_names, algorithms, strict=True):
            source_key = (task.target_name, method_name)
            if method_name in SOURCE_ONLY_METHOD_NAMES and source_key in source_cache:
                # Source-only fits are target-subset invariant: save each once.
                continue
            else:
                model = algorithm(task, loss=loss, optimizer=optimizer)
                test_losses = per_sample_mse(model, test.x, test.y)
                if method_name in SOURCE_ONLY_METHOD_NAMES:
                    source_cache[source_key] = (model, test_losses)
            evaluations.append(
                Evaluation(
                    target_name=task.target_name,
                    method_name=method_name,
                    budget=task.budget,
                    subset_number=task.subset_number,
                    coefficients=(
                        model.coefficients.copy()
                        if isinstance(model, LinearModel)
                        else None
                    ),
                    target_indices=task.target_indices.copy(),
                    test_losses=test_losses,
                )
            )
            if on_evaluation is not None:
                on_evaluation(evaluations[-1])
    if output_file is not None:
        save_experiment(output_file, evaluations, loss=loss, optimizer=optimizer)
    return evaluations


def per_sample_mse(model: PredictiveModel, x_test: np.ndarray, y_test: np.ndarray) -> np.ndarray:
    """Return one squared-error value per target-test observation."""
    y_test = np.asarray(y_test, dtype=np.float64)
    if y_test.ndim != 1:
        raise ValueError("y_test must be one-dimensional")
    residuals = model.predict(x_test) - y_test
    return residuals**2


def save_experiment(
    output_file: str | Path,
    evaluations: list[Evaluation],
    *,
    loss: str,
    optimizer: str,
) -> None:
    """Save persisted linear models and ragged per-sample losses to one ``.npz`` file.

    ``loss_offsets[i]:loss_offsets[i + 1]`` and
    ``target_index_offsets[i]:target_index_offsets[i + 1]`` index the test
    losses and selected training-row indices belonging to result row ``i``.
    Methods whose predictor is not a single coefficient vector (currently
    TrAdaBoost.R2) retain only their test losses and have ``has_coefficients``
    set to false.  The file has no pickled objects and is readable with
    ``np.load(path, allow_pickle=False)``.
    """
    if not evaluations:
        raise ValueError("Cannot save an experiment with no evaluations")
    saved_coefficients = [item.coefficients for item in evaluations if item.coefficients is not None]
    feature_counts = {item.shape for item in saved_coefficients}
    if len(feature_counts) > 1:
        raise ValueError("All persisted linear models must have the same coefficient shape")
    coefficient_width = next(iter(feature_counts), (0,))[0]
    coefficient_matrix = np.full((len(evaluations), coefficient_width), np.nan, dtype=np.float64)
    for index, evaluation in enumerate(evaluations):
        if evaluation.coefficients is not None:
            coefficient_matrix[index] = evaluation.coefficients
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lengths = np.fromiter((len(item.test_losses) for item in evaluations), dtype=np.int64)
    offsets = np.concatenate((np.array([0], dtype=np.int64), np.cumsum(lengths)))
    index_lengths = np.fromiter((len(item.target_indices) for item in evaluations), dtype=np.int64)
    index_offsets = np.concatenate((np.array([0], dtype=np.int64), np.cumsum(index_lengths)))
    np.savez_compressed(
        output_path,
        version=np.array(2, dtype=np.int64),
        loss=np.array(loss),
        optimizer=np.array(optimizer),
        target_names=np.array([item.target_name for item in evaluations]),
        method_names=np.array([item.method_name for item in evaluations]),
        budgets=np.array([item.budget for item in evaluations], dtype=np.int64),
        subset_numbers=np.array([item.subset_number for item in evaluations], dtype=np.int64),
        coefficients=coefficient_matrix,
        has_coefficients=np.array(
            [item.coefficients is not None for item in evaluations], dtype=bool
        ),
        target_indices=np.concatenate([item.target_indices for item in evaluations]),
        target_index_offsets=index_offsets,
        test_losses=np.concatenate([item.test_losses for item in evaluations]),
        loss_offsets=offsets,
    )


_EXPERIMENT_CACHE: dict[tuple[Path, tuple[str, ...] | None], tuple[Evaluation, ...]] = {}


def load_experiment(
    input_file: str | Path,
    *,
    method_names: Iterable[str] | None = None,
    on_artifact_loaded: Callable[[], None] | None = None,
) -> list[Evaluation]:
    """Load one artifact, or merge immutable per-method artifacts in a directory."""
    input_path = Path(input_file)
    selected_methods = None if method_names is None else tuple(sorted(set(method_names)))
    cache_key = (input_path.resolve(), selected_methods)
    if on_artifact_loaded is None and cache_key in _EXPERIMENT_CACHE:
        return list(_EXPERIMENT_CACHE[cache_key])
    if input_path.is_dir():
        files = sorted(input_path.glob("*.npz"))
        if selected_methods is not None:
            files = [path for path in files if path.stem in selected_methods]
        if not files:
            raise FileNotFoundError(f"No .npz loss artifacts found in {input_path}")
        evaluations: list[Evaluation] = []
        for path in files:
            evaluations.extend(_load_experiment_file(path))
            if on_artifact_loaded is not None:
                on_artifact_loaded()
        keys = [(item.target_name, item.method_name, item.budget, item.subset_number) for item in evaluations]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate evaluations found across artifacts in {input_path}")
    else:
        evaluations = _load_experiment_file(input_path)
        if on_artifact_loaded is not None:
            on_artifact_loaded()
    _EXPERIMENT_CACHE[cache_key] = tuple(evaluations)
    return list(evaluations)


def _load_experiment_file(input_file: Path) -> list[Evaluation]:
    """Load one ``.npz`` artifact without pickle."""
    with np.load(input_file, allow_pickle=False) as archive:
        loss_offsets = archive["loss_offsets"]
        index_offsets = archive["target_index_offsets"]
        losses = archive["test_losses"]
        indices = archive["target_indices"]
        has_coefficients = (
            archive["has_coefficients"]
            if "has_coefficients" in archive.files
            else np.ones(len(loss_offsets) - 1, dtype=bool)
        )
        return [
            Evaluation(
                target_name=str(archive["target_names"][index]),
                method_name=str(archive["method_names"][index]),
                budget=int(archive["budgets"][index]),
                subset_number=int(archive["subset_numbers"][index]),
                coefficients=(
                    archive["coefficients"][index].copy()
                    if has_coefficients[index]
                    else None
                ),
                target_indices=indices[index_offsets[index]:index_offsets[index + 1]].copy(),
                test_losses=losses[loss_offsets[index]:loss_offsets[index + 1]].copy(),
            )
            for index in range(len(loss_offsets) - 1)
        ]


def _get_test_environment(task: AdaptationTask, test_environments: EnvironmentSet) -> Environment:
    try:
        test = test_environments[task.target_name]
    except KeyError as error:
        raise ValueError(f"No test data for target environment {task.target_name!r}") from error
    if test.x.ndim != 2 or test.y.ndim != 1 or test.x.shape[0] != test.y.shape[0]:
        raise ValueError(f"Invalid test x/y shapes for environment {task.target_name}")
    return test
