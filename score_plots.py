"""Post-hoc visualizations of saved task-score reports."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def plot_score_distributions(
    score_file: str | Path, output_dir: str | Path, *, methods: set[str] | None = None,
) -> list[Path]:
    """Create one point/boxplot per score type and integration start.

    Only tasks whose headroom lower confidence bound is positive enter the
    distribution, matching the agreed aggregation rule.  Each dot is a task
    (target environment plus structural draw); the title records its eligible
    count, so exclusions remain visible rather than silently disappearing.
    """
    import matplotlib.pyplot as plt

    rows = json.loads(Path(score_file).read_text(encoding="utf-8"))
    if methods is not None:
        rows = [row for row in rows if row["method_name"] in methods]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_aggregate_report(rows, output)
    destinations: list[Path] = []
    groups = sorted({(row["score_kind"], row["start_budget"]) for row in rows})
    rng = np.random.default_rng(0)
    for score_kind, start_budget in groups:
        group = [row for row in rows if row["score_kind"] == score_kind and row["start_budget"] == start_budget]
        methods = sorted({row["method_name"] for row in group})
        values = [[
            float(row["point_estimate"]) for row in group
            if row["method_name"] == method
            and _exclusion_reason(row) is None
            and np.isfinite(row["point_estimate"])
        ] for method in methods]
        if not any(values):
            continue
        figure, axis = plt.subplots(figsize=(max(7, 2.2 * len(methods)), 6), constrained_layout=True)
        positions = np.arange(len(methods), dtype=float)
        nonempty_positions = [position for position, value in zip(positions, values) if value]
        nonempty_values = [value for value in values if value]
        box = axis.boxplot(nonempty_values, positions=nonempty_positions, widths=0.5, patch_artist=True, showfliers=False)
        for patch in box["boxes"]:
            patch.set(facecolor="#D9D9D9", edgecolor="black", linewidth=1.4, alpha=0.28)
        for key in ("medians", "whiskers", "caps"):
            for item in box[key]:
                item.set(color="black", linewidth=1.4)
        for position, value in zip(positions, values):
            if value:
                axis.scatter(position + rng.uniform(-0.15, 0.15, len(value)), value, color="#56B4E9", alpha=0.55, s=28, edgecolors="none")
        axis.axhline(0.0, color="black", linestyle="--", linewidth=1)
        axis.set_xticks(positions, [method.replace("_", "\n") for method in methods])
        axis.set_ylabel("Task score point estimate")
        axis.set_title(f"{score_kind} score distribution (integration starts at budget {start_budget})")
        counts = [
            f"{len(value)}/{sum(row['method_name'] == method for row in group)} eligible"
            for method, value in zip(methods, values)
        ]
        axis.set_xlabel("   ".join(counts))
        axis.grid(axis="y", alpha=0.25)
        destination = output / f"{score_kind}_start_{start_budget}_distribution.png"
        figure.savefig(destination, dpi=180)
        plt.close(figure)
        destinations.append(destination)
    return destinations


def plot_aggregate_score_histograms(score_file: str | Path, output_dir: str | Path) -> list[Path]:
    """Histogram each method's aggregate-eligible task score estimates."""
    import matplotlib.pyplot as plt

    rows = json.loads(Path(score_file).read_text(encoding="utf-8"))
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    destinations: list[Path] = []
    for score_kind, start_budget in sorted({(row["score_kind"], row["start_budget"]) for row in rows}):
        group = [row for row in rows if row["score_kind"] == score_kind and row["start_budget"] == start_budget]
        for method in sorted({row["method_name"] for row in group}):
            values = [float(row["point_estimate"]) for row in group if row["method_name"] == method and _exclusion_reason(row) is None and np.isfinite(row["point_estimate"])]
            if not values:
                continue
            figure, axis = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
            axis.hist(values, bins="auto", color="#56B4E9", edgecolor="white", alpha=.85)
            axis.axvline(float(np.mean(values)), color="#D55E00", linewidth=2, label=f"Mean = {np.mean(values):.2f}")
            axis.axvline(float(np.median(values)), color="black", linestyle="--", linewidth=2, label=f"Median = {np.median(values):.2f}")
            axis.set_title(f"{method}: {score_kind}, start {start_budget} ({len(values)} eligible tasks)")
            axis.set_xlabel("Task score point estimate")
            axis.set_ylabel("Task count")
            axis.legend()
            destination = output / f"{method}_{score_kind}_start_{start_budget}_histogram.png"
            figure.savefig(destination, dpi=180); plt.close(figure)
            destinations.append(destination)
    return destinations


def plot_task_first_aggregate_histograms(
    aggregate_file: str | Path, output_dir: str | Path, *, selected_methods: set[str] | None = None,
) -> list[Path]:
    """Plot aggregate task-first scores as grouped bars with 95% intervals."""
    import matplotlib.pyplot as plt

    report = json.loads(Path(aggregate_file).read_text(encoding="utf-8"))
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    destinations: list[Path] = []
    sections_by_start: dict[int | None, dict[str, dict]] = {}
    for section in report["score_types"].values():
        sections_by_start.setdefault(section["start_budget"], {})[section["score_kind"]] = section
    # The scoring stage records every evaluated method.  Derive the columns
    # from that artifact rather than privileging the original three methods,
    # and retain one consistent order across all integration starts.
    methods = tuple(sorted({
        method
        for sections in sections_by_start.values()
        for section in sections.values()
        for method in section["methods"]
    }))
    if selected_methods is not None:
        methods = tuple(method for method in methods if method in selected_methods)
    colors = {"s2": "#56B4E9", "s4": "#D55E00"}
    for start_budget, sections in sorted(sections_by_start.items(), key=lambda item: item[0] is None or item[0]):
      for label, value_key in (("mean", "mean_point_estimate"), ("median", "median_point_estimate")):
        figure, axis = plt.subplots(figsize=(max(9, 1.35 * len(methods)), 5.5), constrained_layout=True)
        positions = np.arange(len(methods), dtype=float)
        width = 0.34
        for score_index, score_kind in enumerate(("s2", "s4")):
            section = sections.get(score_kind)
            if section is None:
                continue
            heights, lower_errors, upper_errors = [], [], []
            for method in methods:
                item = section["methods"].get(method, {})
                value = item.get(value_key)
                heights.append(np.nan if value is None else value)
                lower_errors.append(0.0)
                upper_errors.append(0.0)
            offset = (score_index - 0.5) * width
            axis.bar(positions + offset, heights, width,
                     color=colors[score_kind], alpha=.82, label=score_kind)
        diagnostics = []
        for score_kind in ("s2", "s4"):
            section = sections.get(score_kind)
            if section is None:
                continue
            excluded = section["exclusions"]
            diagnostics.append(f"{score_kind}: {section['selected_tasks']}/{section['total_tasks']} selected; "
                               f"H {excluded['headroom_lcb_not_positive']}")
        axis.text(.02, .98, "\n".join(diagnostics), transform=axis.transAxes, va="top", fontsize=9,
                  bbox={"facecolor": "white", "alpha": .85, "edgecolor": "#999999"})
        axis.axhline(0.0, color="black", linestyle="--", linewidth=1)
        axis.set_xticks(positions, [method.replace("_", " ") for method in methods])
        axis.set_title(f"Task-first {label} aggregate scores, integration starts at budget {start_budget}")
        axis.set_ylabel(f"Aggregate {label} task score")
        axis.legend()
        destination = output / f"aggregate_start_{start_budget}_{label}_scores.png"
        figure.savefig(destination, dpi=180); plt.close(figure)
        destinations.append(destination)
    return destinations


def _exclusion_reason(row: dict) -> str | None:
    if not row["headroom_positive"]:
        return "headroom_lcb_not_positive"
    return None


def _write_aggregate_report(rows: list[dict], output: Path) -> None:
    report: list[dict] = []
    for score_kind, start_budget, method in sorted({(r["score_kind"], r["start_budget"], r["method_name"]) for r in rows}):
        group = [r for r in rows if (r["score_kind"], r["start_budget"], r["method_name"]) == (score_kind, start_budget, method)]
        reasons = [_exclusion_reason(row) for row in group]
        values = [float(row["point_estimate"]) for row, reason in zip(group, reasons) if reason is None and np.isfinite(row["point_estimate"])]
        report.append({
            "method": method, "score_kind": score_kind, "start_budget": start_budget,
            "total_tasks": len(group),
            "eligible_tasks": len(values),
            "discarded_headroom_lcb_not_positive": reasons.count("headroom_lcb_not_positive"),
            "mean_score": float(np.mean(values)) if values else None,
            "median_score": float(np.median(values)) if values else None,
        })
    (output / "aggregate_score_eligibility.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
