"""Linear-Gaussian environments used by the theoretical score analysis."""

from theoretical_linear_gaussian.data import (
    EnvironmentData,
    LinearGaussianDataset,
    LinearGaussianDatasetCollection,
    generate_datasets,
)
from theoretical_linear_gaussian.experiment import (
    run_theoretical_experiment,
    score_theoretical_experiment,
    plot_theoretical_experiment,
)

__all__ = [
    "EnvironmentData",
    "LinearGaussianDataset",
    "LinearGaussianDatasetCollection",
    "generate_datasets",
    "run_theoretical_experiment",
    "score_theoretical_experiment",
    "plot_theoretical_experiment",
]
