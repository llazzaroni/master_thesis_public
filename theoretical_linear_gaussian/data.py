"""In-memory generator for the PDF's linear-Gaussian theoretical model.

For every environment e, the generator draws

    beta_e ~ Normal(beta_0, (tau_squared / d) I_d),
    x     ~ Normal(0, I_d),
    y     = x.T beta_e + epsilon,  epsilon ~ Normal(0, sigma_squared).

``beta_0`` is fixed within a generated dataset.  A collection contains any
requested number of independent beta_0 draws, each with independent source and
target environments.  Nothing is written to disk.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


DEFAULT_LOG10_SIGMA_SQUARED = 0.4
DEFAULT_LOG10_TAU_SQUARED = -0.12493873660829995  # log10(0.75)
DEFAULT_SOURCE_SAMPLES = 3_456
DEFAULT_NUM_SOURCE_ENVIRONMENTS = 5
DEFAULT_DIMENSION = 18


@dataclass(frozen=True)
class EnvironmentData:
    """One linear-Gaussian environment and its population coefficient."""

    name: str
    beta: np.ndarray
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class LinearGaussianDataset:
    """All environments sharing one design-level ``beta_0`` draw."""

    beta0_index: int
    beta0: np.ndarray
    source_environments: tuple[EnvironmentData, ...]
    source_test_environments: tuple[EnvironmentData, ...]
    target_train: EnvironmentData
    target_test: EnvironmentData
    sigma_squared: float
    tau_squared: float


@dataclass(frozen=True)
class LinearGaussianDatasetCollection:
    """Independent data-generating-process draws for repeated experiments."""

    datasets: tuple[LinearGaussianDataset, ...]
    seed: int
    dimension: int
    num_source_environments: int
    source_samples_per_environment: int
    sigma_squared: float
    tau_squared: float


def generate_datasets(
    *,
    target_train_samples: int,
    target_test_samples: int,
    source_test_samples: int | None = None,
    seed: int = 0,
    num_beta0_draws: int = 1,
    num_source_environments: int = DEFAULT_NUM_SOURCE_ENVIRONMENTS,
    source_samples_per_environment: int | None = None,
    dimension: int = DEFAULT_DIMENSION,
    log10_sigma_squared: float = DEFAULT_LOG10_SIGMA_SQUARED,
    log10_tau_squared: float = DEFAULT_LOG10_TAU_SQUARED,
    beta0_standard_deviation: float = 1.0,
) -> LinearGaussianDatasetCollection:
    """Generate deterministic datasets satisfying the theoretical assumptions.

    The default values implement ``sigma^2=10**0.4``, ``tau^2=0.75``,
    five source environments, ``N_s=3456``, and dimension 18.  Target train
    and test sizes are deliberately required: the theory does not prescribe
    them, while an empirical experiment must.

    ``beta0_standard_deviation`` controls the distribution used for repeated
    design draws, ``beta_0 ~ Normal(0, beta0_standard_deviation**2 I_d)``.
    Conditional on beta_0, the environment model is exactly the one in the
    PDF.  Set it to zero to hold beta_0 equal to the zero vector across draws.
    """
    source_samples = (
        DEFAULT_SOURCE_SAMPLES
        if source_samples_per_environment is None
        else source_samples_per_environment
    )
    source_test_samples = target_test_samples if source_test_samples is None else source_test_samples
    _validate_parameters(
        target_train_samples=target_train_samples,
        target_test_samples=target_test_samples,
        num_beta0_draws=num_beta0_draws,
        num_source_environments=num_source_environments,
        source_samples=source_samples,
        source_test_samples=source_test_samples,
        dimension=dimension,
        beta0_standard_deviation=beta0_standard_deviation,
    )
    sigma_squared = float(10.0**log10_sigma_squared)
    tau_squared = float(10.0**log10_tau_squared)
    if not np.isfinite(sigma_squared) or sigma_squared <= 0.0:
        raise ValueError("log10_sigma_squared must yield a finite positive value")
    if not np.isfinite(tau_squared) or tau_squared < 0.0:
        raise ValueError("log10_tau_squared must yield a finite nonnegative value")

    root_sequence = np.random.SeedSequence(seed)
    datasets = tuple(
        _generate_one_dataset(
            beta0_index=index,
            seed_sequence=child,
            target_train_samples=target_train_samples,
            target_test_samples=target_test_samples,
            num_source_environments=num_source_environments,
            source_samples=source_samples,
            source_test_samples=source_test_samples,
            dimension=dimension,
            sigma_squared=sigma_squared,
            tau_squared=tau_squared,
            beta0_standard_deviation=beta0_standard_deviation,
        )
        for index, child in enumerate(root_sequence.spawn(num_beta0_draws))
    )
    return LinearGaussianDatasetCollection(
        datasets=datasets,
        seed=seed,
        dimension=dimension,
        num_source_environments=num_source_environments,
        source_samples_per_environment=source_samples,
        sigma_squared=sigma_squared,
        tau_squared=tau_squared,
    )


def _generate_one_dataset(
    *,
    beta0_index: int,
    seed_sequence: np.random.SeedSequence,
    target_train_samples: int,
    target_test_samples: int,
    num_source_environments: int,
    source_samples: int,
    source_test_samples: int,
    dimension: int,
    sigma_squared: float,
    tau_squared: float,
    beta0_standard_deviation: float,
) -> LinearGaussianDataset:
    child_sequences = seed_sequence.spawn(num_source_environments + 4)
    beta_rng = np.random.default_rng(child_sequences[0])
    source_sequences = child_sequences[1:1 + num_source_environments]
    target_beta_sequence, target_train_sequence, target_test_sequence = child_sequences[-3:]
    beta0 = beta_rng.normal(scale=beta0_standard_deviation, size=dimension).astype(np.float64)
    coefficient_scale = np.sqrt(tau_squared / dimension)
    source_pairs = tuple(
        _generate_environment_pair(
            name=f"environment_{index}",
            rng=np.random.default_rng(source_sequences[index]),
            beta0=beta0,
            coefficient_scale=coefficient_scale,
            sigma_squared=sigma_squared,
            train_samples=source_samples,
            test_samples=source_test_samples,
        )
        for index in range(num_source_environments)
    )
    target_rng = np.random.default_rng(target_beta_sequence)
    target_beta = (beta0 + target_rng.normal(scale=coefficient_scale, size=dimension)).astype(np.float64)
    train_rng = np.random.default_rng(target_train_sequence)
    test_rng = np.random.default_rng(target_test_sequence)
    target_name = f"environment_{num_source_environments}"
    target_train = _sample_observations(
        target_name, target_beta, train_rng, sigma_squared, target_train_samples
    )
    target_test = _sample_observations(
        target_name, target_beta, test_rng, sigma_squared, target_test_samples
    )
    return LinearGaussianDataset(
        beta0_index=beta0_index,
        beta0=beta0,
        source_environments=tuple(pair[0] for pair in source_pairs),
        source_test_environments=tuple(pair[1] for pair in source_pairs),
        target_train=target_train,
        target_test=target_test,
        sigma_squared=sigma_squared,
        tau_squared=tau_squared,
    )


def _generate_environment_pair(
    *,
    name: str,
    rng: np.random.Generator,
    beta0: np.ndarray,
    coefficient_scale: float,
    sigma_squared: float,
    train_samples: int,
    test_samples: int,
) -> tuple[EnvironmentData, EnvironmentData]:
    beta = (beta0 + rng.normal(scale=coefficient_scale, size=beta0.shape[0])).astype(np.float64)
    return (
        _sample_observations(name, beta, rng, sigma_squared, train_samples),
        _sample_observations(name, beta, rng, sigma_squared, test_samples),
    )


def _sample_observations(
    name: str,
    beta: np.ndarray,
    rng: np.random.Generator,
    sigma_squared: float,
    num_samples: int,
) -> EnvironmentData:
    x = rng.normal(size=(num_samples, beta.shape[0])).astype(np.float64)
    noise = rng.normal(scale=np.sqrt(sigma_squared), size=num_samples).astype(np.float64)
    return EnvironmentData(name=name, beta=beta, x=x, y=(x @ beta + noise).astype(np.float64))


def _validate_parameters(**parameters: object) -> None:
    positive_integers = (
        "target_train_samples", "target_test_samples", "num_beta0_draws",
        "num_source_environments", "source_samples", "source_test_samples", "dimension",
    )
    for name in positive_integers:
        value = parameters[name]
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    beta0_standard_deviation = parameters["beta0_standard_deviation"]
    if not isinstance(beta0_standard_deviation, (int, float)) or beta0_standard_deviation < 0:
        raise ValueError("beta0_standard_deviation must be nonnegative")
