"""Distribution plots of baseline-to-method target-test MSE ratios."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiment_runner import load_experiment
from methods import SOURCE_ONLY_METHOD_NAMES


@dataclass(frozen=True)
class RatioPoint:
    target_name: str
    budget: int
    method_ratio: float
    oracle_ratio: float
    baseline_name: str


def plot_baseline_mse_ratios(
    loss_file: str | Path,
    method: str,
    output_file: str | Path,
    *,
    oracle_mse_by_target: dict[str, float] | None = None,
    title: str | None = None,
) -> list[RatioPoint]:
    """Plot per-task baseline/MSE(method) distributions by target budget.

    At each target and budget the baseline is selected once as the lower-MSE
    choice between source-only and the mean target-only fit.  Each dot is one
    target task (including its structural-draw identifier); target-subset
    repetitions are averaged before plotting.  If no oracle mapping is given,
    target-only OLS at the largest budget is used as the empirical reference.
    """
    import matplotlib.pyplot as plt

    records = _load_loss_records(loss_file)
    points = _build_ratio_points(records, method, oracle_mse_by_target)
    if not points:
        raise ValueError(f"No complete baseline/method records available for {method!r}")
    budgets = sorted({point.budget for point in points})
    ratios_by_budget = [[point.method_ratio for point in points if point.budget == budget] for budget in budgets]
    oracle_mean = [float(np.mean([point.oracle_ratio for point in points if point.budget == budget])) for budget in budgets]
    rng = np.random.default_rng(0)
    figure, axis = plt.subplots(figsize=(11, 6.5), constrained_layout=True)
    positions = np.arange(len(budgets), dtype=float)
    box = axis.boxplot(ratios_by_budget, positions=positions, widths=0.48, patch_artist=True, showfliers=False)
    for patch in box["boxes"]:
        patch.set(facecolor="white", edgecolor="black", linewidth=1.5)
    for key in ("medians", "whiskers", "caps"):
        for item in box[key]:
            item.set(color="black", linewidth=1.5)
    for index, values in enumerate(ratios_by_budget):
        jitter = rng.uniform(-0.16, 0.16, size=len(values))
        axis.scatter(
            positions[index] + jitter, values, s=22, color="#56B4E9", alpha=0.45,
            edgecolors="none", zorder=2,
        )
    means = [float(np.mean(values)) for values in ratios_by_budget]
    medians = [float(np.median(values)) for values in ratios_by_budget]
    axis.scatter(positions, means, marker="D", s=58, color="#D55E00", label="Mean", zorder=4)
    axis.plot(positions, medians, color="black", linewidth=2, label="Median", zorder=4)
    axis.plot(
        positions, oracle_mean, color="#6A3D9A", marker="*", markersize=11,
        linewidth=2.5, linestyle="--", label="Oracle ratio (mean)", zorder=5,
    )
    axis.axhline(1.0, color="black", linestyle="--", linewidth=1)
    axis.set_yscale("log")
    whisker_low, whisker_high = _boxplot_limits(ratios_by_budget)
    axis.set_ylim(whisker_low / 1.35, whisker_high * 1.35)
    axis.set_xticks(positions, [str(budget) for budget in budgets])
    axis.set_xlabel("Target training-sample budget")
    axis.set_ylabel("Target-test MSE ratio: selected baseline / method")
    axis.set_title(title or method.replace("_", " "))
    axis.grid(axis="y", alpha=0.25, which="both")
    axis.legend(loc="best")
    destination = Path(output_file)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return points


def plot_test_mse_distributions(
    loss_file: str | Path, method: str, output_file: str | Path,
    *, oracle_mse_by_target: dict[str, float] | None = None,
) -> None:
    """Plot the raw task-level target-test MSE distribution by budget."""
    import matplotlib.pyplot as plt

    records = _load_loss_records(loss_file)
    points = _build_ratio_points(records, method, oracle_mse_by_target)
    by_target_budget: dict[tuple[str, int], list[np.ndarray]] = {}
    for record in records:
        if record.method == method:
            by_target_budget.setdefault((record.target, record.budget), []).append(record.losses)
    budgets = sorted({point.budget for point in points})
    values = [[float(np.mean(np.concatenate(by_target_budget[(point.target_name, budget)]))) for point in points if point.budget == budget] for budget in budgets]
    figure, axis = plt.subplots(figsize=(11, 6.5), constrained_layout=True)
    positions = np.arange(len(budgets), dtype=float)
    box = axis.boxplot(values, positions=positions, widths=.48, patch_artist=True, showfliers=False)
    for patch in box["boxes"]:
        patch.set(facecolor="#D9D9D9", edgecolor="black", alpha=.28)
    rng = np.random.default_rng(0)
    for index, group in enumerate(values):
        axis.scatter(positions[index] + rng.uniform(-.16, .16, len(group)), group, color="#56B4E9", alpha=.5, s=22, edgecolors="none")
    axis.scatter(positions, [np.mean(group) for group in values], marker="D", color="#D55E00", label="Mean", zorder=4)
    axis.set_xticks(positions, [str(budget) for budget in budgets])
    axis.set_xlabel("Target training-sample budget")
    axis.set_ylabel("Target-test MSE")
    axis.set_title(method.replace("_", " ").title())
    axis.grid(axis="y", alpha=.25)
    axis.legend()
    destination = Path(output_file); destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180); plt.close(figure)


def _boxplot_limits(groups: list[list[float]]) -> tuple[float, float]:
    """Positive y limits from Tukey whiskers, deliberately ignoring outliers."""
    lows: list[float] = []
    highs: list[float] = []
    for group in groups:
        values = np.asarray(group, dtype=float)
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        inliers = values[(values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)]
        inliers = inliers[inliers > 0]
        if inliers.size:
            lows.append(float(np.min(inliers)))
            highs.append(float(np.max(inliers)))
    if not lows:
        return 0.5, 2.0
    return min(lows), max(highs)


@dataclass(frozen=True)
class _LossRecord:
    target: str
    method: str
    budget: int
    losses: np.ndarray


def _load_loss_records(path: str | Path) -> list[_LossRecord]:
    return [
        _LossRecord(item.target_name, item.method_name, item.budget, item.test_losses)
        for item in load_experiment(path)
    ]


def _build_ratio_points(
    records: list[_LossRecord], method: str, oracle_mapping: dict[str, float] | None,
) -> list[RatioPoint]:
    points: list[RatioPoint] = []
    for target in sorted({record.target for record in records}):
        by_method_budget: dict[tuple[str, int], list[np.ndarray]] = {}
        for record in records:
            if record.target == target:
                by_method_budget.setdefault((record.method, record.budget), []).append(record.losses)
        source_arrays = [values for (name, _budget), group in by_method_budget.items() if name == "source_only_ols" for values in group]
        if not source_arrays:
            continue
        source_mse = float(np.mean(source_arrays[0]))
        target_budgets = sorted(budget for name, budget in by_method_budget if name == "target_only_ols")
        if not target_budgets:
            continue
        reference_mse = (
            oracle_mapping[target]
            if oracle_mapping is not None and target in oracle_mapping
            else float(np.mean(np.concatenate(by_method_budget[("target_only_ols", max(target_budgets))])))
        )
        if not np.isfinite(reference_mse) or reference_mse <= 0:
            continue
        for budget in target_budgets:
            target_arrays = by_method_budget[("target_only_ols", budget)]
            method_arrays = by_method_budget.get((method, budget))
            if method_arrays is None and method in SOURCE_ONLY_METHOD_NAMES:
                method_arrays = [
                    values
                    for (name, _budget), group in by_method_budget.items()
                    if name == method
                    for values in group
                ]
            if not method_arrays:
                continue
            target_mse = float(np.mean(np.concatenate(target_arrays)))
            method_mse = float(np.mean(np.concatenate(method_arrays)))
            if not np.isfinite(method_mse) or method_mse <= 0:
                continue
            baseline_name, baseline_mse = (
                ("source_only_ols", source_mse)
                if source_mse <= target_mse else ("target_only_ols", target_mse)
            )
            points.append(RatioPoint(
                target_name=target, budget=budget,
                method_ratio=baseline_mse / method_mse,
                oracle_ratio=baseline_mse / reference_mse,
                baseline_name=baseline_name,
            ))
    return points
