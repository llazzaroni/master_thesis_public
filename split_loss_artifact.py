"""Split one legacy combined loss artifact into immutable per-method files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_runner import load_experiment, save_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    evaluations = load_experiment(args.input_file)
    metadata_path = args.input_file.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    for method in sorted({item.method_name for item in evaluations}):
        destination = args.output_dir / f"{method}.npz"
        method_evaluations = [item for item in evaluations if item.method_name == method]
        save_experiment(destination, method_evaluations, loss="mse", optimizer="pseudoinverse")
        if metadata is not None:
            destination.with_suffix(".metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
        print(f"Wrote {len(method_evaluations)} evaluations to {destination}.")


if __name__ == "__main__":
    main()
