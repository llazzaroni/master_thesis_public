"""Stage 2 (general): compute score and optional aggregate-score artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from experiment_runner import load_experiment
from scoring import aggregate_task_first_scores, score_experiment_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("theoretical", "csv", "causal_chamber"), required=True)
    loss = parser.add_mutually_exclusive_group(required=True)
    loss.add_argument("--loss-file", type=Path, help="One legacy combined loss artifact.")
    loss.add_argument("--loss-dir", type=Path, help="Directory of immutable per-method loss artifacts.")
    parser.add_argument("--score-file", type=Path, required=True)
    parser.add_argument("--aggregate-file", type=Path)
    parser.add_argument("--metadata-file", type=Path)
    parser.add_argument("--sigma-squared", type=float)
    parser.add_argument("--response", nargs="+", choices=("ir_1", "ir_2", "ir_3", "all"),
                        help="Causal Chamber response column(s), or 'all'.")
    parser.add_argument("--methods", nargs="+",
                        help="Score only these methods; task-score rows replace prior rows for them.")
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--combine-only", action="store_true",
                        help="Merge existing per-response Causal Chamber score files without bootstrapping.")
    args = parser.parse_args()
    if args.response is not None and args.experiment != "causal_chamber":
        parser.error("--response is only valid for --experiment causal_chamber")
    if args.response is not None and "all" in args.response and len(args.response) != 1:
        parser.error("--response all cannot be combined with individual responses")
    if args.combine_only and not (args.experiment == "causal_chamber" and args.response == ["all"]):
        parser.error("--combine-only requires --experiment causal_chamber --response all")
    if args.experiment == "causal_chamber" and args.response is not None and len(args.response) != 1:
        if args.loss_file is not None:
            parser.error("Multiple Causal Chamber responses require --loss-dir, not --loss-file")
        for response in args.response:
            _score_one(
                args,
                args.loss_dir / response / "losses",
                args.score_file / response / "scores.json",
                None if args.aggregate_file is None else args.aggregate_file / response / "aggregate_scores.json",
            )
        return
    if args.experiment == "causal_chamber" and args.response == ["all"]:
        if args.loss_file is not None:
            parser.error("--response all requires --loss-dir, not --loss-file")
        if not args.combine_only:
            for response in ("ir_1", "ir_2", "ir_3"):
                _score_one(
                    args,
                    args.loss_dir / response / "losses",
                    args.score_file / response / "scores.json",
                    None,
                )
        _combine_causal_chamber_scores(args.score_file, args.aggregate_file)
        return
    _score_one(args, args.loss_file if args.loss_file is not None else args.loss_dir,
               args.score_file, args.aggregate_file)


def _score_one(args: argparse.Namespace, loss_input: Path, score_file: Path,
               aggregate_file: Path | None) -> None:
    """Score one artifact directory; multi-response mode invokes this per IR task."""
    sigma = args.sigma_squared
    if sigma is None and args.metadata_file is not None:
        sigma = json.loads(args.metadata_file.read_text()).get("sigma_squared")
    if sigma is None and loss_input.is_dir():
        metadata_files = sorted(loss_input.glob("*.metadata.json"))
        if metadata_files:
            sigma = json.loads(metadata_files[0].read_text()).get("sigma_squared")
    if args.experiment == "theoretical" and sigma is None:
        parser.error("Theoretical scoring requires --sigma-squared or --metadata-file")
    required_methods = (
        None if args.methods is None
        else set(args.methods) | {"source_only_ols", "target_only_ols"}
    )
    artifact_count = (
        len([path for path in loss_input.glob("*.npz") if required_methods is None or path.stem in required_methods])
        if loss_input.is_dir() else 1
    )
    loading_progress = _ProgressBar("Loading loss artifacts", artifact_count)
    evaluations = load_experiment(
        loss_input, method_names=required_methods, on_artifact_loaded=loading_progress.update
    )
    loading_progress.close()
    oracle = {item.target_name: sigma for item in evaluations} if sigma is not None else None
    available_methods = sorted({item.method_name for item in evaluations})
    methods = available_methods if args.methods is None else args.methods
    missing = set(methods) - set(available_methods)
    if missing:
        parser.error(f"Methods absent from loss artifacts: {sorted(missing)}")
    methods_to_score = list(methods)
    # The positive-headroom cohort is defined by source-only OLS.  When a
    # score artifact is being created for the first time, make sure its
    # source-only rows are present even if the requested method is different.
    # On later append-only runs those rows are already immutable, so avoid
    # needlessly repeating their bootstrap work.
    if (
        args.methods is not None
        and "source_only_ols" not in methods_to_score
        and not _score_file_has_method(score_file, "source_only_ols")
    ):
        methods_to_score.append("source_only_ols")
    target_count = len({item.target_name for item in evaluations})
    task_progress = _ProgressBar(
        "Task scoring", target_count * len(methods_to_score) * 2 * 3 * args.bootstrap_replicates
    )
    score_experiment_file(loss_input, methods=methods_to_score, oracle_mse_by_target=oracle,
                          bootstrap_replicates=args.bootstrap_replicates, seed=args.seed,
                          on_bootstrap=task_progress.update, output_file=score_file,
                          append=True)
    task_progress.close()
    if aggregate_file is not None:
        aggregate_task_first_scores(
            score_file, output_file=aggregate_file,
        )
    print(f"Saved task scores to {score_file}.")


def _score_file_has_method(path: Path, method: str) -> bool:
    """Whether an append-only score artifact already contains one method."""
    if not path.exists():
        return False
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read existing score file {path}") from error
    return any(row.get("method_name") == method for row in rows)


def _combine_causal_chamber_scores(score_root: Path, aggregate_root: Path | None) -> None:
    """Pool response/environment task scores into one global causal cohort."""
    rows: list[dict] = []
    for response in ("ir_1", "ir_2", "ir_3"):
        source = score_root / response / "scores.json"
        if not source.exists():
            raise FileNotFoundError(
                f"Missing {source}; score every response before creating the pooled aggregate"
            )
        response_rows = json.loads(source.read_text(encoding="utf-8"))
        for row in response_rows:
            row = dict(row)
            row["target_name"] = f"{response}/{row['target_name']}"
            rows.append(row)
    destination = score_root / "scores.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda row: (
        row["target_name"], row["method_name"], row["score_kind"], row["start_budget"]
    ))
    destination.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if aggregate_root is not None:
        aggregate_destination = aggregate_root / "aggregate_scores.json"
        aggregate_task_first_scores(destination, output_file=aggregate_destination)
    print(f"Saved pooled Causal Chamber task scores to {destination}.")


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
        fraction = completed / self.total
        elapsed = now - self.start
        eta = elapsed / completed * (self.total - completed) if completed else None
        width = 24; filled = int(width * fraction)
        def clock(value: float | None) -> str:
            if value is None: return "--:--"
            seconds = round(value); return f"{seconds // 60:02d}:{seconds % 60:02d}"
        sys.stdout.write(f"\r{self.label}: [{'#' * filled}{'.' * (width - filled)}] {completed}/{self.total} ETA {clock(eta)}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
