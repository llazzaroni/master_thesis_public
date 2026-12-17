"""Task scores with bootstrap support checks for saved experiments."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Literal

import numpy as np

from experiment_runner import load_experiment
from methods import SOURCE_ONLY_METHOD_NAMES


ScoreKind = Literal["s2", "s4"]


@dataclass(frozen=True)
class TaskScore:
    target_name: str
    method_name: str
    score_kind: ScoreKind
    start_budget: int
    budgets: tuple[int, ...]
    baseline_by_budget: tuple[str, ...]
    point_estimate: float
    gain: float
    headroom: float
    headroom_lcb: float
    headroom_positive: bool


def score_experiment_file(
    experiment_file: str | Path,
    *,
    methods: list[str] | None = None,
    bootstrap_replicates: int = 2_000,
    seed: int = 0,
    alpha: float = 0.05,
    oracle_mse_by_target: dict[str, float] | None = None,
    on_bootstrap: Callable[[], None] | None = None,
    output_file: str | Path | None = None,
    append: bool = False,
) -> list[TaskScore]:
    """Score every requested method/target from an experiment ``.npz`` file."""
    if bootstrap_replicates < 1:
        raise ValueError("bootstrap_replicates must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    records = _load_records(experiment_file, methods)
    targets = sorted({record.target_name for record in records})
    available_methods = sorted({record.method_name for record in records})
    methods = available_methods if methods is None else methods
    missing = set(methods) - set(available_methods)
    if missing:
        raise ValueError(f"Methods absent from experiment file: {sorted(missing)}")
    results: list[TaskScore] = []
    for target in targets:
        for method in methods:
            for score_kind in ("s2", "s4"):
                for start_index in range(3):
                    result = _score_one_with_bootstraps(
                        records, target, method, score_kind, start_index,
                        bootstrap_replicates, seed, alpha,
                        None if oracle_mse_by_target is None else oracle_mse_by_target.get(target),
                        on_bootstrap,
                    )
                    if result is not None:
                        results.append(result)
    if output_file is not None:
        _save_scores(output_file, results, append=append)
    return results


def _score_one_with_bootstraps(
    records: list["_Record"], target: str, method: str, score_kind: ScoreKind,
    start_index: int, bootstrap_replicates: int, seed: int, alpha: float,
    oracle_mse: float | None, on_bootstrap: Callable[[], None] | None,
) -> TaskScore | None:
    target_records = [record for record in records if record.target_name == target]
    source = _source_losses(target_records)
    target_only = _loss_matrices(target_records, "target_only_ols")
    adaptation = _loss_matrices(target_records, method)
    is_source_only = method in SOURCE_ONLY_METHOD_NAMES
    if source is None or not target_only or (not is_source_only and not adaptation):
        return None
    if is_source_only:
        if method == "source_only_ols":
            adaptation_source = source
        else:
            source_candidates = [row for matrix in adaptation.values() for row in matrix]
            if not source_candidates:
                return None
            adaptation_source = source_candidates[0]
            if any(not np.array_equal(adaptation_source, candidate) for candidate in source_candidates[1:]):
                raise ValueError(f"{method} losses differ across its source-only fits for {target}")
        budgets = tuple(sorted(target_only))
    else:
        adaptation_source = None
        budgets = tuple(sorted(set(target_only) & set(adaptation)))
    if len(budgets) < start_index + 2:
        return None
    budgets = budgets[start_index:]
    test_size = source.size
    if oracle_mse is None:
        reference = target_only[max(target_only)]
        if reference.shape[0] != 1:
            raise ValueError(f"Full-target target_only_ols must have one fit for {target}")
        _require_test_size(test_size, reference, target, "full-target reference")
    else:
        if not np.isfinite(oracle_mse) or oracle_mse <= 0.0:
            raise ValueError(f"Oracle MSE for {target} must be finite and positive")
        reference = np.full((1, test_size), oracle_mse, dtype=np.float64)
    baseline_names: list[str] = []
    for budget in budgets:
        _require_test_size(test_size, target_only[budget], target, "target_only_ols")
        if is_source_only:
            adaptation[budget] = np.broadcast_to(
                adaptation_source, (target_only[budget].shape[0], test_size)
            )
        _require_test_size(test_size, adaptation[budget], target, method)
        baseline_names.append(
            "source_only_ols"
            if float(np.mean(source)) <= float(np.mean(target_only[budget]))
            else "target_only_ols"
        )
    observed = _integrated_values(
        budgets, baseline_names, source, target_only, adaptation, reference[0], score_kind
    )
    if observed is None:
        return None
    gain, headroom = observed
    point_estimate = gain / headroom if headroom != 0 else float("nan")
    headroom_boot = np.empty(bootstrap_replicates)
    for replicate in range(bootstrap_replicates):
        # These streams omit method, score kind, and start index on purpose:
        # competing methods see the exact same resampled test rows and the
        # same resampled target-subset rows in every bootstrap replicate.
        columns = np.random.default_rng(
            _derived_seed(seed, target, "test-columns", replicate)
        ).integers(test_size, size=test_size)
        boot_target: dict[int, np.ndarray] = {}
        for budget in budgets:
            target_matrix = target_only[budget]
            rows = np.random.default_rng(
                _derived_seed(seed, target, budget, "subset-rows", replicate)
            ).integers(target_matrix.shape[0], size=target_matrix.shape[0])
            boot_target[budget] = target_matrix[rows][:, columns]
        boot_headroom = _integrated_headroom(
            budgets, baseline_names, source[columns], boot_target, reference[0, columns], score_kind,
        )
        if boot_headroom is None:
            return None
        headroom_boot[replicate] = boot_headroom
        if on_bootstrap is not None:
            on_bootstrap()
    headroom_lcb = float(np.quantile(headroom_boot, alpha))
    score = TaskScore(
        target_name=target, method_name=method, score_kind=score_kind,
        start_budget=budgets[0], budgets=budgets, baseline_by_budget=tuple(baseline_names),
        point_estimate=float(point_estimate), gain=float(gain), headroom=float(headroom),
        headroom_lcb=headroom_lcb, headroom_positive=bool(headroom_lcb > 0.0),
    )
    return score


def _integrated_values(
    budgets: tuple[int, ...], baseline_names: list[str], source: np.ndarray,
    target_only: dict[int, np.ndarray], adaptation: dict[int, np.ndarray],
    reference: np.ndarray, score_kind: ScoreKind,
) -> tuple[float, float] | None:
    gains: list[float] = []
    headrooms: list[float] = []
    for budget, baseline_name in zip(budgets, baseline_names, strict=True):
        base = float(np.mean(source)) if baseline_name == "source_only_ols" else float(np.mean(target_only[budget]))
        adapt = float(np.mean(source)) if adaptation[budget].shape[0] == 0 else float(np.mean(adaptation[budget]))
        full_target = float(np.mean(reference))
        if score_kind == "s2":
            if adapt == 0.0 or full_target == 0.0:
                return None
            gains.append(base / adapt - 1.0)
            headrooms.append(base / full_target - 1.0)
        else:
            if min(base, adapt, full_target) <= 0.0:
                return None
            gains.append(math.log(base / adapt))
            headrooms.append(math.log(base / full_target))
    x = np.log(np.asarray(budgets, dtype=np.float64))
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return float(integrate(gains, x=x)), float(integrate(headrooms, x=x))


def _integrated_headroom(
    budgets: tuple[int, ...], baseline_names: list[str], source: np.ndarray,
    target_only: dict[int, np.ndarray], reference: np.ndarray, score_kind: ScoreKind,
) -> float | None:
    values = _integrated_values(
        budgets, baseline_names, source, target_only,
        {budget: source[None, :] for budget in budgets}, reference, score_kind,
    )
    return None if values is None else values[1]


@dataclass(frozen=True)
class _Record:
    target_name: str
    method_name: str
    budget: int
    subset_number: int
    losses: np.ndarray


def _load_records(path: str | Path, methods: list[str] | tuple[str, ...] | None = None) -> list[_Record]:
    required_methods = (
        None if methods is None
        else set(methods) | {"source_only_ols", "target_only_ols"}
    )
    return [
        _Record(item.target_name, item.method_name, item.budget, item.subset_number,
                item.test_losses.copy())
        for item in load_experiment(path, method_names=required_methods)
    ]


def _source_losses(records: list[_Record]) -> np.ndarray | None:
    candidates = [record.losses for record in records if record.method_name == "source_only_ols"]
    if not candidates:
        return None
    if any(not np.array_equal(candidates[0], values) for values in candidates[1:]):
        raise ValueError("source_only_ols losses differ across tasks; expected one source fit per target")
    return candidates[0]


def _loss_matrices(records: list[_Record], method: str) -> dict[int, np.ndarray]:
    grouped: dict[int, list[_Record]] = {}
    for record in records:
        if record.method_name == method:
            grouped.setdefault(record.budget, []).append(record)
    return {
        budget: np.stack([record.losses for record in sorted(group, key=lambda item: item.subset_number)])
        for budget, group in grouped.items()
    }


def _require_test_size(size: int, matrix: np.ndarray, target: str, label: str) -> None:
    if matrix.ndim != 2 or matrix.shape[1] != size:
        raise ValueError(f"Inconsistent target-test loss vectors for {label} in {target}")


def _derived_seed(seed: int, *parts: object) -> int:
    text = ":".join((str(seed), *(str(part) for part in parts))).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big")


def _save_scores(path: str | Path, results: list[TaskScore], *, append: bool = False) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(result) for result in results]
    if append and destination.exists():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        updated_methods = {row["method_name"] for row in rows}
        rows = [row for row in existing if row["method_name"] not in updated_methods] + rows
    rows.sort(key=lambda row: (row["target_name"], row["method_name"], row["score_kind"], row["start_budget"]))
    destination.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def aggregate_task_first_scores(
    score_file: str | Path, *, methods: tuple[str, ...] | None = None,
    output_file: str | Path | None = None,
) -> dict:
    """Aggregate saved task-score point estimates on the positive-headroom cohort."""
    rows = json.loads(Path(score_file).read_text(encoding="utf-8"))
    if methods is not None:
        rows = [row for row in rows if row["method_name"] in methods]
    report = {"version": 3, "score_types": {}}
    for score_kind, start_budget in sorted({(r["score_kind"], r["start_budget"]) for r in rows}):
        group = [r for r in rows if r["score_kind"] == score_kind and r["start_budget"] == start_budget]
        headroom_rows = [r for r in group if r["method_name"] == "source_only_ols"]
        selected = {r["target_name"] for r in headroom_rows if r["headroom_positive"]}
        all_targets = {r["target_name"] for r in headroom_rows}
        method_report = {}
        for method in sorted({r["method_name"] for r in group}):
            values = np.asarray([r["point_estimate"] for r in group if r["method_name"] == method and r["target_name"] in selected], dtype=float)
            values = values[np.isfinite(values)]
            method_report[method] = {
                "mean_point_estimate": float(np.mean(values)) if values.size else None,
                "median_point_estimate": float(np.median(values)) if values.size else None,
            }
        report["score_types"][f"{score_kind}_start_{start_budget}"] = {
            "score_kind": score_kind, "start_budget": start_budget,
            "total_tasks": len(all_targets), "selected_tasks": len(selected),
            "selected_task_names": sorted(selected),
            "exclusions": {"headroom_lcb_not_positive": len(all_targets - selected)},
            "methods": method_report,
        }
    if output_file is not None:
        destination = Path(output_file); destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
