"""Stage 3 (general): render figures from saved experiment artifacts only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_runner import load_experiment
from performance_plots import plot_baseline_mse_ratios
from score_plots import plot_score_distributions, plot_task_first_aggregate_histograms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("theoretical", "csv", "causal_chamber"), required=True)
    loss = parser.add_mutually_exclusive_group(required=True)
    loss.add_argument("--loss-file", type=Path, help="One legacy combined loss artifact.")
    loss.add_argument("--loss-dir", type=Path, help="Directory of immutable per-method loss artifacts.")
    parser.add_argument("--score-file", type=Path, required=True)
    parser.add_argument("--aggregate-file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metadata-file", type=Path)
    parser.add_argument("--sigma-squared", type=float)
    parser.add_argument("--methods", nargs="+", help="Render only these methods.")
    args = parser.parse_args()
    loss_input = args.loss_file if args.loss_file is not None else args.loss_dir
    sigma = args.sigma_squared
    if sigma is None and args.metadata_file is not None:
        sigma = json.loads(args.metadata_file.read_text()).get("sigma_squared")
    if sigma is None and args.loss_dir is not None:
        metadata_files = sorted(args.loss_dir.glob("*.metadata.json"))
        if metadata_files:
            sigma = json.loads(metadata_files[0].read_text()).get("sigma_squared")
    if args.experiment == "theoretical" and sigma is None:
        parser.error("Theoretical plots require --sigma-squared or --metadata-file")
    selected_methods = None if args.methods is None else set(args.methods)
    evaluations = load_experiment(loss_input)
    available_methods = {item.method_name for item in evaluations}
    if selected_methods is not None:
        missing = selected_methods - available_methods
        if missing:
            parser.error(f"Methods absent from loss artifacts: {sorted(missing)}")
    oracle = {item.target_name: sigma for item in evaluations} if sigma is not None else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plotted_methods = available_methods - {"source_only_ols", "target_only_ols"}
    if selected_methods is not None:
        plotted_methods &= selected_methods
    for method in sorted(plotted_methods):
        plot_baseline_mse_ratios(loss_input, method,
                                 args.output_dir / f"{method}_vs_selected_baseline.png",
                                 oracle_mse_by_target=oracle, title=method.replace("_", " ").title())
    plot_score_distributions(args.score_file, args.output_dir / "score_distributions", methods=selected_methods)
    if args.aggregate_file is not None:
        plot_task_first_aggregate_histograms(
            args.aggregate_file, args.output_dir / "aggregate_score_histograms",
            selected_methods=selected_methods,
        )
    print(f"Wrote plots to {args.output_dir}.")


if __name__ == "__main__":
    main()
