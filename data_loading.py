"""Deterministic, environment-wise loading for domain-adaptation experiments.

Each CSV below ``data_dir`` is one environment.  The first call creates a
split manifest; later calls reuse it and refuse to run if a CSV changed.  This
makes train/test membership independent of the order in which experiments are
run.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class Environment:
    """Feature matrix and target vector for one named environment."""

    name: str
    x: np.ndarray
    y: np.ndarray

    @property
    def n_samples(self) -> int:
        return int(self.x.shape[0])


EnvironmentSet = dict[str, Environment]


def load_train_environments(
    data_dir: str | Path,
    target_column: str,
    *,
    split_file: str | Path | None = None,
    seed: int = 0,
    train_fraction: float = 0.8,
    feature_columns: Sequence[str] | None = None,
) -> EnvironmentSet:
    """Return the saved training rows as ``{environment_name: Environment}``.

    ``split_file`` is created atomically on the first call and subsequently
    reused.  If omitted, ``<data_dir.name>_splits.json`` is created in the
    current working directory.
    """
    return _load_split(
        data_dir, target_column, "train", split_file, seed, train_fraction, feature_columns
    )


def load_test_environments(
    data_dir: str | Path,
    target_column: str,
    *,
    split_file: str | Path | None = None,
    seed: int = 0,
    train_fraction: float = 0.8,
    feature_columns: Sequence[str] | None = None,
) -> EnvironmentSet:
    """Return the saved test rows as ``{environment_name: Environment}``."""
    return _load_split(
        data_dir, target_column, "test", split_file, seed, train_fraction, feature_columns
    )


def _load_split(
    data_dir: str | Path,
    target_column: str,
    split_name: str,
    split_file: str | Path | None,
    seed: int,
    train_fraction: float,
    feature_columns: Sequence[str] | None,
) -> EnvironmentSet:
    root = Path(data_dir).expanduser().resolve()
    manifest_path = (
        Path(split_file).expanduser().resolve()
        if split_file is not None
        else Path.cwd() / f"{root.name}_splits.json"
    )
    manifest = _create_or_load_manifest(root, manifest_path, seed, train_fraction)
    requested_features = _resolve_features(manifest, target_column, feature_columns)
    result: EnvironmentSet = {}
    for name, info in manifest["environments"].items():
        x, y = _read_csv(root / name, target_column, requested_features)
        result[name] = Environment(name=name, x=x[info["splits"][split_name]], y=y[info["splits"][split_name]])
    return result


def _resolve_features(
    manifest: Mapping, target_column: str, feature_columns: Sequence[str] | None
) -> tuple[str, ...]:
    environments = manifest["environments"]
    if feature_columns is not None:
        features = tuple(feature_columns)
        if not features or len(set(features)) != len(features):
            raise ValueError("feature_columns must be a nonempty sequence of unique names")
    else:
        first = next(iter(environments.values()))["columns"]
        features = tuple(column for column in first if column != target_column)
    if target_column in features:
        raise ValueError("target_column cannot also be a feature")
    required = set((*features, target_column))
    missing = {
        name: sorted(required - set(info["columns"]))
        for name, info in environments.items()
        if required - set(info["columns"])
    }
    if missing:
        raise ValueError(f"Target/features are missing from environments: {missing}")
    return features


def _create_or_load_manifest(
    data_dir: Path, manifest_path: Path, seed: int, train_fraction: float) -> dict:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be strictly between zero and one")
    files = _discover_csvs(data_dir)
    descriptions = {name: _describe_csv(path) for name, path in files.items()}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _verify_manifest(manifest, descriptions, seed, train_fraction)
        return manifest

    environments = {}
    for name, info in descriptions.items():
        n_train = int(info["num_rows"] * train_fraction)
        if n_train == 0 or n_train == info["num_rows"]:
            raise ValueError(f"{name} has too few rows for a nonempty train/test split")
        indices = np.arange(info["num_rows"], dtype=int)
        # Per-file entropy keeps assignments unchanged if another environment is added.
        file_seed = int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "big")
        np.random.default_rng(file_seed).shuffle(indices)
        environments[name] = {**info, "splits": {"train": indices[:n_train].tolist(), "test": indices[n_train:].tolist()}}
    manifest = {"version": 1, "seed": seed, "train_fraction": train_fraction, "environments": environments}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with manifest_path.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")
    except FileExistsError:
        # A concurrent process won the creation race; validate its manifest.
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _verify_manifest(manifest, descriptions, seed, train_fraction)
    return manifest


def _discover_csvs(data_dir: Path) -> dict[str, Path]:
    if not data_dir.is_dir():
        raise ValueError(f"Data directory does not exist: {data_dir}")
    files = {path.relative_to(data_dir).as_posix(): path for path in sorted(data_dir.rglob("*.csv"))}
    if not files:
        raise ValueError(f"No CSV environments found below {data_dir}")
    return files


def _describe_csv(path: Path) -> dict:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        columns = next(reader, None)
        if not columns or len(columns) != len(set(columns)):
            raise ValueError(f"Missing or duplicate headers in {path}")
        n_rows = sum(1 for row in reader if _require_width(row, len(columns), path))
    return {"sha256": digest, "columns": columns, "num_rows": n_rows}


def _require_width(row: list[str], width: int, path: Path) -> bool:
    if len(row) != width:
        raise ValueError(f"Invalid row width in {path}")
    return True


def _verify_manifest(manifest: Mapping, descriptions: Mapping[str, dict], seed: int, train_fraction: float) -> None:
    if manifest.get("version") != 1 or manifest.get("seed") != seed or manifest.get("train_fraction") != train_fraction:
        raise ValueError("Split manifest settings differ; choose its original seed and train_fraction")
    environments = manifest.get("environments")
    if not isinstance(environments, dict) or set(environments) != set(descriptions):
        raise ValueError("Environment files differ from the saved split manifest")
    for name, current in descriptions.items():
        saved = environments[name]
        if any(saved.get(key) != value for key, value in current.items()):
            raise ValueError(f"Environment data changed since the split was created: {name}")
        rows = saved.get("splits", {})
        all_indices = rows.get("train", []) + rows.get("test", [])
        if not rows.get("train") or not rows.get("test") or sorted(all_indices) != list(range(current["num_rows"])):
            raise ValueError(f"Invalid saved split for {name}")


def _read_csv(path: Path, target_column: str, feature_columns: tuple[str, ...] | None) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        features = feature_columns or tuple(column for column in columns if column != target_column)
        if not features or target_column not in columns or not set(features).issubset(columns) or target_column in features:
            raise ValueError(f"Invalid target/features for {path}")
        rows = []
        for index, row in enumerate(reader):
            try:
                rows.append([float(row[column]) for column in (*features, target_column)])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Nonnumeric or missing value in {path}, row {index}") from error
    matrix = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Non-finite value in {path}")
    return matrix[:, :-1], matrix[:, -1]
