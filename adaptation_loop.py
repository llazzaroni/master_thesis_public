"""Deterministic leave-one-environment-out adaptation task scheduling.

The iterator deliberately does not fit a model.  It yields every target,
target-budget, and sampled-target-subset combination needed by an experiment.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Iterator, Mapping, Sequence

import numpy as np

from data_loading import Environment, EnvironmentSet, load_train_environments


@dataclass(frozen=True)
class AdaptationTask:
    """One model-fitting task in a leave-one-environment-out experiment."""

    target_name: str
    source_environments: Mapping[str, Environment]
    target_x: np.ndarray
    target_y: np.ndarray
    target_indices: np.ndarray
    budget: int
    subset_number: int


def target_budgets(feature_dimension: int, target_train_size: int) -> tuple[int, ...]:
    """Return ``ceil(d / 2), ceil(3d / 2), 3d, 6d, ...`` capped at train size.

    The ceiling makes the requested half-dimension starting budget usable when
    the number of features is odd.  The final full-training-set budget appears
    exactly once.
    """
    if feature_dimension < 1:
        raise ValueError("feature_dimension must be positive")
    if target_train_size < 1:
        raise ValueError("target_train_size must be positive")
    first = max(1, math.ceil(feature_dimension / 2))
    second = max(first + 1, math.ceil(3 * feature_dimension / 2))
    budgets: list[int] = []
    budget = first
    while True:
        capped_budget = min(budget, target_train_size)
        budgets.append(capped_budget)
        if capped_budget == target_train_size:
            return tuple(budgets)
        budget = second if budget == first else 2 * budget


def iter_adaptation_tasks(
    train_environments: EnvironmentSet,
    *,
    n_subsets: int,
    seed: int,
    budgets: Sequence[int] | None = None,
) -> Iterator[AdaptationTask]:
    """Yield deterministic source/target adaptation tasks.

    For every environment acting as target, all other environments are sources.
    Each non-final budget has ``n_subsets`` independently drawn subsets without
    replacement.  The final, full-training-set budget has exactly one task.
    """
    if n_subsets < 1:
        raise ValueError("n_subsets must be at least one")
    names = tuple(sorted(train_environments))
    if len(names) < 2:
        raise ValueError("At least two environments are required")
    _validate_environments(train_environments, names)
    feature_dimension = int(train_environments[names[0]].x.shape[1])

    for target_name in names:
        target = train_environments[target_name]
        sources = {name: train_environments[name] for name in names if name != target_name}
        target_budget_grid = target_budgets(feature_dimension, target.n_samples) if budgets is None else _validate_budget_grid(budgets, target.n_samples)
        for budget in target_budget_grid:
            subsets = (
                (np.arange(target.n_samples, dtype=int),)
                if budget == target.n_samples
                else _distinct_subsets(target.n_samples, budget, n_subsets, seed, target_name)
            )
            for subset_number, indices in enumerate(subsets):
                yield AdaptationTask(
                    target_name=target_name,
                    source_environments=sources,
                    target_x=target.x[indices],
                    target_y=target.y[indices],
                    target_indices=indices,
                    budget=budget,
                    subset_number=subset_number,
                )


def iter_tasks_from_directory(
    data_dir: str,
    target_column: str,
    *,
    n_subsets: int,
    seed: int,
    split_file: str | None = None,
    split_seed: int = 0,
    train_fraction: float = 0.8,
) -> Iterator[AdaptationTask]:
    """Load training data and yield the adaptation schedule in one call."""
    train_environments = load_train_environments(
        data_dir,
        target_column,
        split_file=split_file,
        seed=split_seed,
        train_fraction=train_fraction,
    )
    yield from iter_adaptation_tasks(train_environments, n_subsets=n_subsets, seed=seed)


def _distinct_subsets(
    population_size: int,
    budget: int,
    n_subsets: int,
    seed: int,
    target_name: str,
) -> tuple[np.ndarray, ...]:
    """Draw distinct subsets, without forbidding overlap between them.

    Every candidate is sampled without replacement within itself.  Candidate
    streams are independently derived from the global seed; collisions are
    deterministically redrawn so no two repetitions use the same set of rows.
    """
    selected: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    for subset_number in range(n_subsets):
        for attempt in range(10_000):
            entropy = f"{seed}:{target_name}:{budget}:{subset_number}:{attempt}".encode()
            local_seed = int.from_bytes(hashlib.sha256(entropy).digest()[:8], "big")
            indices = np.random.default_rng(local_seed).choice(
                population_size, size=budget, replace=False
            )
            identity = tuple(sorted(indices.tolist()))
            if identity not in seen:
                seen.add(identity)
                selected.append(indices)
                break
        else:
            raise RuntimeError(
                f"Could not draw {n_subsets} distinct subsets of size {budget} "
                f"from {population_size} rows"
            )
    return tuple(selected)


def _validate_environments(environments: EnvironmentSet, names: tuple[str, ...]) -> None:
    dimensions = {environment.x.ndim for environment in environments.values()}
    if dimensions != {2}:
        raise ValueError("Every environment's x must be a two-dimensional matrix")
    feature_counts = {environment.x.shape[1] for environment in environments.values()}
    if len(feature_counts) != 1 or next(iter(feature_counts)) < 1:
        raise ValueError("All environments must have the same positive feature dimension")
    for name in names:
        environment = environments[name]
        if environment.n_samples < 1 or environment.y.ndim != 1 or len(environment.y) != environment.n_samples:
            raise ValueError(f"Invalid x/y shapes for environment {name}")


def _validate_budget_grid(budgets: Sequence[int], target_train_size: int) -> tuple[int, ...]:
    values = tuple(budgets)
    if not values or any(not isinstance(value, int) or value < 1 for value in values):
        raise ValueError("budgets must contain positive integers")
    if tuple(sorted(values)) != values or len(set(values)) != len(values):
        raise ValueError("budgets must be strictly increasing")
    if values[-1] != target_train_size:
        raise ValueError("The final budget must equal the full target training-set size")
    return values
