"""Stage 1 (general): fit an experiment and save only loss/model artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from adaptation_loop import iter_adaptation_tasks, iter_tasks_from_directory
from data_loading import (
    load_causal_chamber_test_environments,
    load_causal_chamber_train_environments,
    load_test_environments,
)
from experiment_runner import run_experiment, save_experiment
from methods import SOURCE_ONLY_METHOD_NAMES
from theoretical_linear_gaussian.experiment import run_theoretical_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("theoretical", "csv", "causal_chamber"), required=True)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output-file", type=Path,
                        help="Legacy combined loss artifact.")
    output.add_argument("--output-dir", type=Path,
                        help="Directory for immutable, one-method-per-file loss artifacts.")
    parser.add_argument(
        "--methods", nargs="+",
        default=["source_only_ols", "target_only_ols", "mixed_risk"],
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subset-seed", type=int, default=0)
    parser.add_argument("--n-subsets", type=int, default=5)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--target-column")
    parser.add_argument("--response", nargs="+", choices=("ir_1", "ir_2", "ir_3", "all"),
                        help="Causal Chamber response column(s), or 'all'.")
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--train-fraction", type=float, default=.8)
    parser.add_argument("--num-beta0-draws", type=int, default=20)
    parser.add_argument("--source-samples-per-environment", type=int, default=3456)
    parser.add_argument("--target-train-samples", type=int, default=3456)
    parser.add_argument("--test-samples-per-environment", type=int, default=4000)
    parser.add_argument("--log10-sigma-squared", type=float, default=.4)
    parser.add_argument("--log10-tau-squared", type=float, default=-.12493873660829995)
    args = parser.parse_args()
    metadata: dict
    if args.experiment == "theoretical":
        result = run_theoretical_experiment(
            output_file=args.output_file if args.output_file is not None else args.output_dir / ".unused.npz",
            per_method_output_dir=args.output_dir, methods=tuple(args.methods), seed=args.seed,
            subset_seed=args.subset_seed, n_subsets=args.n_subsets,
            num_beta0_draws=args.num_beta0_draws,
            source_samples_per_environment=args.source_samples_per_environment,
            target_train_samples=args.target_train_samples,
            test_samples_per_environment=args.test_samples_per_environment,
            log10_sigma_squared=args.log10_sigma_squared,
            log10_tau_squared=args.log10_tau_squared, evaluate=False, plots=False,
        )
        metadata = {"experiment": "theoretical", "sigma_squared": result.data.sigma_squared,
                    "tau_squared": result.data.tau_squared, "seed": args.seed,
                    "subset_seed": args.subset_seed}
        destinations = [args.output_file] if args.output_file is not None else [args.output_dir / f"{method}.npz" for method in args.methods]
        for destination in destinations:
            _write_metadata(destination, metadata)
            print(f"Saved loss artifact to {destination}.")
    elif args.experiment == "csv":
        if args.data_dir is None or args.target_column is None:
            parser.error("--experiment csv requires --data-dir and --target-column")
        test = load_test_environments(
            args.data_dir, args.target_column, split_file=args.split_file,
            seed=args.seed, train_fraction=args.train_fraction,
        )
        metadata = {"experiment": "csv", "seed": args.seed, "subset_seed": args.subset_seed}
        tasks = iter_tasks_from_directory(
            args.data_dir, args.target_column, n_subsets=args.n_subsets,
            seed=args.subset_seed, split_seed=args.seed, split_file=args.split_file,
            train_fraction=args.train_fraction,
        )
        evaluations = _run_with_training_progress(tasks, test, args.methods)
        destinations = [args.output_file] if args.output_file is not None else [args.output_dir / f"{method}.npz" for method in args.methods]
        for destination, method in zip(destinations, args.methods if args.output_dir is not None else [None], strict=True):
            saved = evaluations if method is None else [item for item in evaluations if item.method_name == method]
            save_experiment(destination, saved, loss="mse", optimizer="pseudoinverse")
            _write_metadata(destination, metadata)
            print(f"Saved loss artifact to {destination}.")
    else:
        if args.data_dir is None or args.response is None:
            parser.error("--experiment causal_chamber requires --data-dir and --response")
        if "all" in args.response and len(args.response) != 1:
            parser.error("--response all cannot be combined with individual responses")
        responses = ("ir_1", "ir_2", "ir_3") if args.response == ["all"] else tuple(args.response)
        if len(responses) > 1 and args.output_file is not None:
            parser.error("Multiple Causal Chamber responses require --output-dir, not --output-file")
        for response in responses:
            _run_causal_chamber_response(
                args, response,
                response_output_dir=(args.output_dir / response / "losses") if len(responses) > 1 else args.output_dir,
            )


def _write_metadata(loss_file: Path, metadata: dict) -> None:
    loss_file.parent.mkdir(parents=True, exist_ok=True)
    loss_file.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def _run_causal_chamber_response(args: argparse.Namespace, response: str,
                                 response_output_dir: Path | None) -> None:
    """Train one response; multi-response runs call this with isolated paths."""
    print(f"Preparing Causal Chamber response {response}...", flush=True)
    test = load_causal_chamber_test_environments(
        args.data_dir, response, split_file=args.split_file,
        seed=args.seed, train_fraction=args.train_fraction,
    )
    train = load_causal_chamber_train_environments(
        args.data_dir, response, split_file=args.split_file,
        seed=args.seed, train_fraction=args.train_fraction,
    )
    metadata = {
        "experiment": "causal_chamber", "response": response,
        "seed": args.seed, "subset_seed": args.subset_seed,
        "train_fraction": args.train_fraction, "max_rows_per_environment": 1000,
    }
    evaluations = _run_with_training_progress(
        iter_adaptation_tasks(train, n_subsets=args.n_subsets, seed=args.subset_seed),
        test, args.methods,
    )
    destinations = (
        [args.output_file]
        if args.output_file is not None
        else [response_output_dir / f"{method}.npz" for method in args.methods]
    )
    for destination, method in zip(
        destinations, args.methods if response_output_dir is not None else [None], strict=True,
    ):
        saved = evaluations if method is None else [item for item in evaluations if item.method_name == method]
        save_experiment(destination, saved, loss="mse", optimizer="pseudoinverse")
        _write_metadata(destination, metadata)
        print(f"Saved loss artifact to {destination}.")


def _run_with_training_progress(tasks, test, methods: list[str]):
    """Materialize a deterministic schedule once to report true fit progress."""
    scheduled = list(tasks)
    target_count = len({task.target_name for task in scheduled})
    source_only_count = len(set(methods) & SOURCE_ONLY_METHOD_NAMES) * target_count
    target_adaptive_count = len([method for method in methods if method not in SOURCE_ONLY_METHOD_NAMES]) * len(scheduled)
    progress = _ProgressBar("Training", source_only_count + target_adaptive_count)
    evaluations = run_experiment(
        scheduled, test, methods, on_evaluation=lambda _evaluation: progress.update(),
    )
    progress.close()
    return evaluations


class _ProgressBar:
    def __init__(self, label: str, total: int) -> None:
        self.label, self.total, self.count = label, max(1, total), 0
        self.start = self.last = time.monotonic()
        self._render(True)

    def update(self) -> None:
        self.count += 1
        self._render(False)

    def close(self) -> None:
        self._render(True)
        sys.stdout.write("\n")

    def _render(self, force: bool) -> None:
        now = time.monotonic()
        if not force and now - self.last < .2:
            return
        self.last = now
        completed = min(self.count, self.total)
        elapsed = now - self.start
        eta = elapsed / completed * (self.total - completed) if completed else None
        width = 24
        filled = int(width * completed / self.total)
        clock = "--:--" if eta is None else f"{round(eta) // 60:02d}:{round(eta) % 60:02d}"
        sys.stdout.write(
            f"\r{self.label}: [{'#' * filled}{'.' * (width - filled)}] "
            f"{completed}/{self.total} elapsed {round(elapsed) // 60:02d}:{round(elapsed) % 60:02d} ETA {clock}"
        )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
