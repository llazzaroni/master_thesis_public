"""Initial regression methods for the adaptation experiment loop.

Methods consume an :class:`adaptation_loop.AdaptationTask` and return a model.
The registry lets a future launcher select a list of method names without
changing the loop itself.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Callable, Mapping, Protocol

import numpy as np

from adaptation_loop import AdaptationTask


LossName = str
OptimizerName = str


@dataclass(frozen=True)
class LinearModel:
    """A linear model with no intercept: ``prediction = x @ coefficients``."""

    coefficients: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.coefficients.shape[0]:
            raise ValueError("x must be a two-dimensional matrix with the fitted feature dimension")
        return x @ self.coefficients



class PredictiveModel(Protocol):
    """Minimal common interface for models evaluated by the experiment loop."""

    def predict(self, x: np.ndarray) -> np.ndarray: ...


Algorithm = Callable[..., PredictiveModel]

# These methods depend only on the sources selected by the held-out target,
# never on a target subset.  The experiment runner caches one fit per target.
SOURCE_ONLY_METHOD_NAMES = frozenset(("source_only_ols",))


@dataclass(frozen=True)
class TrAdaBoostR2Model:
    """Prediction-only wrapper around ``adapt``'s TrAdaBoost.R2 ensemble.

    The canonical weighted-median ensemble is not representable by one linear
    coefficient vector.  It is deliberately not serialized; reproducible
    experiment artifacts retain its test losses and the run configuration.
    """

    estimator: object

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        predictions = np.asarray(self.estimator.predict(x), dtype=np.float64)
        return predictions.reshape(-1)


def source_only_ols(
    task: AdaptationTask,
    *,
    loss: LossName = "mse",
    optimizer: OptimizerName = "pseudoinverse",
) -> LinearModel:
    """Fit OLS on every source environment's complete training data."""
    x_source = np.concatenate([environment.x for environment in task.source_environments.values()])
    y_source = np.concatenate([environment.y for environment in task.source_environments.values()])
    return fit_linear_regression(x_source, y_source, loss=loss, optimizer=optimizer)


def best_source_ols(
    task: AdaptationTask,
    *,
    loss: LossName = "mse",
    optimizer: OptimizerName = "pseudoinverse",
) -> LinearModel:
    """Select the single source OLS model with lowest selected-target MSE.

    Every source environment supplies one no-intercept OLS fit. The permitted
    target subset acts as validation data to select among them; the selected
    source beta is returned unchanged. This is intentionally target-adaptive,
    so it is refitted for every budget/subset rather than cached as source-only.
    """
    target_x, target_y = _validate_regression_data(task.target_x, task.target_y)
    candidates: list[np.ndarray] = []
    for name in sorted(task.source_environments):
        environment = task.source_environments[name]
        source_x, source_y = _validate_regression_data(environment.x, environment.y)
        if source_x.shape[1] != target_x.shape[1]:
            raise ValueError("All source and target environments must share a feature dimension")
        candidates.append(fit_linear_regression(source_x, source_y, loss=loss, optimizer=optimizer).coefficients)
    if not candidates:
        raise ValueError("best_source_ols requires at least one source environment")
    losses = [_mean_square_error(target_x @ coefficients, target_y) for coefficients in candidates]
    return LinearModel(coefficients=candidates[int(np.argmin(losses))])


def target_only_ols(
    task: AdaptationTask,
    *,
    loss: LossName = "mse",
    optimizer: OptimizerName = "pseudoinverse",
) -> LinearModel:
    """Fit OLS only on the target subset assigned to this task."""
    return fit_linear_regression(task.target_x, task.target_y, loss=loss, optimizer=optimizer)


def mixed_risk(
    task: AdaptationTask,
    *,
    loss: LossName = "mse",
    optimizer: OptimizerName = "pseudoinverse",
) -> LinearModel:
    """Cross-validated mixed empirical-risk regression.

    For a source-risk weight ``lambda`` this minimizes

    ``lambda * mean_source_squared_error + (1-lambda) * mean_target_squared_error``.

    A deterministic five-fold split of the permitted target subset selects
    ``lambda`` by target validation error.  Source rows remain in every fold's
    training objective and never enter validation.  The selected objective is
    then refitted on all permitted target rows.
    """
    if loss != "mse":
        raise ValueError(f"Unsupported loss {loss!r}; only 'mse' is available")
    if optimizer != "pseudoinverse":
        raise ValueError(f"Unsupported optimizer {optimizer!r}; only 'pseudoinverse' is available")
    from sklearn.model_selection import KFold

    target_x, target_y = _validate_regression_data(task.target_x, task.target_y)
    source_data = [
        _validate_regression_data(environment.x, environment.y)
        for environment in task.source_environments.values()
    ]
    if not source_data:
        raise ValueError("mixed_risk requires at least one source environment")
    if any(x.shape[1] != target_x.shape[1] for x, _ in source_data):
        raise ValueError("All source and target environments must share a feature dimension")
    source_x = np.concatenate([item[0] for item in source_data])
    source_y = np.concatenate([item[1] for item in source_data])
    lambdas = np.linspace(0.0, 1.0, 21)
    source_gram = source_x.T @ source_x / source_x.shape[0]
    source_cross = source_x.T @ source_y / source_x.shape[0]

    def fit(rows: np.ndarray, source_weight: float) -> np.ndarray:
        if source_weight == 0.0:
            return np.linalg.pinv(target_x[rows]) @ target_y[rows]
        if source_weight == 1.0:
            return np.linalg.pinv(source_x) @ source_y
        target_gram = target_x[rows].T @ target_x[rows] / rows.size
        target_cross = target_x[rows].T @ target_y[rows] / rows.size
        # These are the normal equations for the stated average-risk
        # objective. Computing them directly avoids repeatedly materializing
        # the large pooled source design for every fold and lambda.
        gram = source_weight * source_gram + (1.0 - source_weight) * target_gram
        cross = source_weight * source_cross + (1.0 - source_weight) * target_cross
        return np.linalg.pinv(gram) @ cross

    folds = min(5, target_x.shape[0])
    if folds < 2:
        return LinearModel(coefficients=fit(np.arange(target_x.shape[0]), 0.0))
    entropy = f"mixed-risk:{task.target_name}:{task.budget}:{task.subset_number}:{task.target_indices.tolist()}"
    seed = int.from_bytes(hashlib.sha256(entropy.encode()).digest()[:8], "big")
    validation_losses = np.zeros(lambdas.size, dtype=np.float64)
    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed % 2**32)
    for training_rows, validation in splitter.split(target_x):
        for index, source_weight in enumerate(lambdas):
            coefficients = fit(training_rows, float(source_weight))
            validation_losses[index] += np.sum((target_x[validation] @ coefficients - target_y[validation]) ** 2)
    selected = float(lambdas[int(np.argmin(validation_losses))])
    return LinearModel(coefficients=fit(np.arange(target_x.shape[0]), selected))


def pseudo_lasso_centered(
    task: AdaptationTask,
    *,
    loss: LossName = "mse",
    optimizer: OptimizerName = "pseudoinverse",
) -> LinearModel:
    """Centered Pseudo-Lasso from the existing causal-chamber implementation.

    Stable source coefficients define a sparse centre.  A target-only sklearn
    ``LassoCV`` correction is then allowed on every feature, including the
    centred coordinates.  The root framework deliberately uses no intercept.
    """
    if loss != "mse":
        raise ValueError(f"Unsupported loss {loss!r}; only 'mse' is available")
    if optimizer != "pseudoinverse":
        raise ValueError(f"Unsupported optimizer {optimizer!r}; only 'pseudoinverse' is available")
    from sklearn.linear_model import LassoCV
    from sklearn.model_selection import KFold

    target_x, target_y = _validate_regression_data(task.target_x, task.target_y)
    source_data = []
    for name in sorted(task.source_environments):
        environment = task.source_environments[name]
        source_x, source_y = _validate_regression_data(environment.x, environment.y)
        if source_x.shape[1] != target_x.shape[1]:
            raise ValueError("All source and target environments must share a feature dimension")
        source_data.append((source_x, source_y))
    if not source_data:
        raise ValueError("pseudo_lasso_centered requires at least one source environment")
    entropy = f"pseudo-lasso-centered:{task.target_name}:{task.budget}:{task.subset_number}:{task.target_indices.tolist()}"
    seed = int.from_bytes(hashlib.sha256(entropy.encode()).digest()[:8], "big")
    mean_source_coefficients, invariant_support = _screen_pseudo_lasso_sources(source_data)
    centre = np.zeros(target_x.shape[1], dtype=np.float64)
    centre[invariant_support] = mean_source_coefficients[invariant_support]
    residual = target_y - target_x @ centre
    lambda_max = float(np.max(np.abs(target_x.T @ residual / target_x.shape[0]), initial=0.0))
    if lambda_max == 0.0:
        return LinearModel(coefficients=centre)
    alphas = lambda_max * np.array((1.0, .3, .1, .03, .01, .003, .001))
    folds = KFold(n_splits=min(5, target_x.shape[0]), shuffle=True, random_state=seed % 2**32)
    correction = LassoCV(
        alphas=alphas, cv=folds, fit_intercept=False, max_iter=20_000,
    ).fit(target_x, residual)
    return LinearModel(coefficients=centre + np.asarray(correction.coef_, dtype=np.float64))


def _screen_pseudo_lasso_sources(
    source_data: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the no-intercept source screen used by centered Pseudo-Lasso.

    This is intentionally local to the main experiment code: one minimum-norm
    OLS estimate is obtained per source, and a coordinate is retained only if
    it is identified, sign-consistent, detectable, and stable across sources.
    It reproduces the prior causal-chamber screen's default thresholds without
    importing that experiment package.
    """
    coefficients, standard_errors, identified = [], [], []
    for x, y in source_data:
        scale = np.sqrt(np.mean(x ** 2, axis=0))
        scale[scale < 1e-12] = 1.0
        standardized_x = x / scale
        beta_standardized = np.linalg.pinv(standardized_x) @ y
        inverse = np.linalg.pinv(standardized_x)
        rank = int(np.linalg.matrix_rank(standardized_x))
        residual = y - standardized_x @ beta_standardized
        sigma_squared = float(residual @ residual) / max(x.shape[0] - rank, 1)
        coefficients.append(beta_standardized / scale)
        standard_errors.append(
            np.sqrt(sigma_squared * np.sum(inverse ** 2, axis=1)) / scale
        )
        identified.append(np.isclose(np.diag(inverse @ standardized_x), 1.0, atol=1e-7, rtol=0))
    coefficient_matrix = np.asarray(coefficients)
    error_matrix = np.asarray(standard_errors)
    identified_matrix = np.asarray(identified)
    invariant: list[int] = []
    for feature in range(coefficient_matrix.shape[1]):
        values = coefficient_matrix[:, feature]
        mean_absolute = float(np.mean(np.abs(values)))
        stability = float(np.std(values) / (mean_absolute + 1e-8))
        sign_consistent = bool(np.all(values > 0) or np.all(values < 0))
        # The original default has z_threshold=0, retaining every nonzero
        # coordinate subject to the remaining checks.
        detectable = bool(np.min(np.abs(values)) > 0.0 * np.max(error_matrix[:, feature]))
        if (
            bool(np.all(identified_matrix[:, feature]))
            and sign_consistent
            and detectable
            and stability <= 1.0
        ):
            invariant.append(feature)
    return np.mean(coefficient_matrix, axis=0), np.asarray(invariant, dtype=int)


def stability_centered_elastic_net(
    task: AdaptationTask,
    *,
    loss: LossName = "mse",
    optimizer: OptimizerName = "pseudoinverse",
) -> LinearModel:
    """Target-CV elastic-net version of the ICU stability-centred estimator.

    Separately fitted source coefficients provide a coordinatewise-median,
    robust centre.  The target subset then fits an elastic-net correction
    around that centre.  Target columns are scaled to unit empirical RMS, so
    the penalty acts on comparable coefficient changes.  ``ElasticNetCV``
    selects both the penalty and the L1/L2 balance by deterministic five-fold
    target validation.

    The ICU implementation additionally used reliability-weighted penalties
    and a bespoke coordinate-descent solver.  sklearn's ``ElasticNetCV`` has
    a common penalty, so this reusable implementation retains the stable
    source centre while using sklearn's validated elastic-net fit.
    """
    if loss != "mse":
        raise ValueError(f"Unsupported loss {loss!r}; only 'mse' is available")
    if optimizer != "pseudoinverse":
        raise ValueError(f"Unsupported optimizer {optimizer!r}; only 'pseudoinverse' is available")
    from sklearn.linear_model import ElasticNetCV
    from sklearn.model_selection import KFold

    target_x, target_y = _validate_regression_data(task.target_x, task.target_y)
    source_coefficients = []
    for name in sorted(task.source_environments):
        environment = task.source_environments[name]
        source_x, source_y = _validate_regression_data(environment.x, environment.y)
        if source_x.shape[1] != target_x.shape[1]:
            raise ValueError("All source and target environments must share a feature dimension")
        source_coefficients.append(np.linalg.pinv(source_x) @ source_y)
    if not source_coefficients:
        raise ValueError("stability_centered_elastic_net requires at least one source environment")

    centre = np.median(np.stack(source_coefficients), axis=0)
    residual = target_y - target_x @ centre
    scale = np.sqrt(np.mean(target_x ** 2, axis=0))
    scale[scale < 1e-12] = 1.0
    standardized_x = target_x / scale
    gradient_max = float(np.max(
        np.abs(standardized_x.T @ residual / target_x.shape[0]), initial=0.0
    ))
    if gradient_max == 0.0:
        return LinearModel(coefficients=centre)

    entropy = (
        f"stability-centered-elastic-net:{task.target_name}:{task.budget}:"
        f"{task.subset_number}:{task.target_indices.tolist()}"
    )
    seed = int.from_bytes(hashlib.sha256(entropy.encode()).digest()[:8], "big")
    folds = min(5, target_x.shape[0])
    if folds < 2:
        # CV is undefined for one point; this is the only meaningful
        # target-data fit in that degenerate case.
        return LinearModel(coefficients=centre + np.linalg.pinv(target_x) @ residual)
    l1_ratios = np.array((.1, .3, .5, .7, .9, .95, .99))
    # The common alpha grid must include the zero-correction threshold for
    # the smallest L1 ratio as well as much weaker regularization.
    alphas = gradient_max / np.min(l1_ratios) * np.array((1.0, .3, .1, .03, .01, .003, .001))
    correction = ElasticNetCV(
        l1_ratio=l1_ratios,
        alphas=alphas,
        cv=KFold(n_splits=folds, shuffle=True, random_state=seed % 2**32),
        fit_intercept=False,
        max_iter=20_000,
    ).fit(standardized_x, residual)
    return LinearModel(
        coefficients=centre + np.asarray(correction.coef_, dtype=np.float64) / scale
    )


def hypothesis_transfer_rls(
    task: AdaptationTask,
    *,
    loss: LossName = "mse",
    optimizer: OptimizerName = "pseudoinverse",
) -> LinearModel:
    """Hypothesis transfer by biased regularized least squares.

    This implements the linear, untruncated form of Algorithm 1 in
    Kuzborskij and Orabona (2013).  Each source environment first supplies an
    OLS hypothesis; their mean is the source hypothesis ``w0``.  On the
    selected target subset we fit a correction around ``w0`` and select its
    ridge parameter by closed-form leave-one-out target MSE.  Thus neither
    target test data nor source labels beyond the initial source hypotheses
    are used in the adaptation stage.
    """
    if loss != "mse":
        raise ValueError(f"Unsupported loss {loss!r}; only 'mse' is available")
    if optimizer != "pseudoinverse":
        raise ValueError(
            f"Unsupported optimizer {optimizer!r}; only 'pseudoinverse' is available"
        )
    target_x, target_y = _validate_regression_data(task.target_x, task.target_y)
    source_models = [
        fit_linear_regression(environment.x, environment.y, loss=loss, optimizer=optimizer)
        for environment in task.source_environments.values()
    ]
    if not source_models:
        raise ValueError("hypothesis_transfer_rls requires at least one source environment")
    source_coefficients = np.stack([model.coefficients for model in source_models])
    if source_coefficients.shape[1] != target_x.shape[1]:
        raise ValueError("All source and target environments must share a feature dimension")
    source_prior = np.mean(source_coefficients, axis=0)
    correction = _loo_ridge_correction(target_x, target_y - target_x @ source_prior)
    return LinearModel(coefficients=source_prior + correction)


def gart(
    task: AdaptationTask,
    *,
    loss: LossName = "mse",
    optimizer: OptimizerName = "pseudoinverse",
) -> LinearModel:
    """Low-dimensional plug-in GART (Guided Adversarial Robust Transfer).

    Each source supplies an OLS coefficient vector; a deterministic two-fold
    target split constructs the target-guided mixture constraint and the
    cross-fitted weighted initial estimator. The paper uses Lasso site
    estimators for high-dimensional data; this OLS-only framework uses their
    minimum-norm OLS counterparts instead.
    """
    if loss != "mse":
        raise ValueError(f"Unsupported loss {loss!r}; only 'mse' is available")
    if optimizer != "pseudoinverse":
        raise ValueError(f"Unsupported optimizer {optimizer!r}; only 'pseudoinverse' is available")
    try:
        from scipy.optimize import minimize
    except ImportError as error:  # pragma: no cover
        raise ImportError("gart requires scipy") from error
    target_x, target_y = _validate_regression_data(task.target_x, task.target_y)
    source_names = tuple(sorted(task.source_environments))
    if not source_names:
        raise ValueError("gart requires at least one source environment")
    source_betas = np.stack([
        fit_linear_regression(task.source_environments[name].x, task.source_environments[name].y,
                              loss=loss, optimizer=optimizer).coefficients
        for name in source_names
    ], axis=1)
    if source_betas.shape[0] != target_x.shape[1]:
        raise ValueError("All source and target environments must share a feature dimension")
    first, second = _gart_target_split(task)
    x_first, y_first = target_x[first], target_y[first]
    x_second, y_second = target_x[second], target_y[second]
    beta_first = fit_linear_regression(x_first, y_first, loss=loss, optimizer=optimizer).coefficients
    source_mix = source_betas @ _simplex_least_squares(x_first @ source_betas, y_first, minimize)
    sigma_squared = min(_mean_square_error(x_second @ beta_first, y_second),
                        _mean_square_error(x_second @ source_mix, y_second))
    beta_init = _gart_weighted_initial(target_x, target_y, first, second, source_betas,
                                       loss, optimizer, minimize)
    candidates = np.column_stack((beta_first, source_betas))
    predictions = target_x @ candidates
    # Paper default: tau=sigma_Q^2/n.  At finite samples the plug-in set may
    # be empty, so enlarge only to the best feasible mixture loss.
    threshold = sigma_squared * (1.0 + 1.0 / target_x.shape[0])
    threshold = max(threshold, _simplex_least_squares(predictions, target_y, minimize, return_loss=True))
    covariance = target_x.T @ target_x / target_x.shape[0]
    centered = candidates - beta_init[:, None]
    gamma = _gart_weights(predictions, target_y, centered.T @ covariance @ centered,
                          threshold, minimize)
    return LinearModel(coefficients=candidates @ gamma)


def translasso(
    task: AdaptationTask,
    *,
    loss: LossName = "mse",
    optimizer: OptimizerName = "pseudoinverse",
) -> LinearModel:
    """Adaptive multi-source Trans-Lasso with Q-aggregation.

    This is a Python port of Li, Cai, and Li (2022)'s released implementation.
    It reserves a deterministic third of the selected target rows for
    aggregation; ranks sources by screened marginal contrasts on the remaining
    target rows; creates nested source-set candidates; and applies the paper's
    two-stage Lasso bias correction before iterative Q-aggregation.
    """
    if loss != "mse":
        raise ValueError(f"Unsupported loss {loss!r}; only 'mse' is available")
    if optimizer != "pseudoinverse":
        raise ValueError(f"Unsupported optimizer {optimizer!r}; only 'pseudoinverse' is available")
    try:
        from sklearn.linear_model import Lasso, LassoCV
    except ImportError as error:  # pragma: no cover
        raise ImportError("translasso requires scikit-learn") from error
    target_x, target_y = _validate_regression_data(task.target_x, task.target_y)
    source_names = tuple(sorted(task.source_environments))
    if not source_names:
        raise ValueError("translasso requires at least one source environment")
    source_data = [(task.source_environments[name].x, task.source_environments[name].y)
                   for name in source_names]
    if any(x.shape[1] != target_x.shape[1] for x, _ in source_data):
        raise ValueError("All source and target environments must share a feature dimension")
    # The released glmnet implementation standardizes predictors.  The root
    # framework has no intercept, so use RMS scaling only (not centering) to
    # preserve the same linear model while preventing a large-unit Causal
    # Chamber feature from stalling coordinate descent.
    feature_scale = _translasso_feature_scale(target_x, source_data)
    target_x = target_x / feature_scale
    source_data = [(x / feature_scale, y) for x, y in source_data]
    train_rows, aggregation_rows = _translasso_target_split(task)
    x_target, y_target = target_x[train_rows], target_y[train_rows]
    x_aggregate, y_aggregate = target_x[aggregation_rows], target_y[aggregation_rows]
    lambda_constant = _translasso_lambda_constant(x_target, y_target, LassoCV)
    source_ranking = _translasso_rank_sources(x_target, y_target, source_data)
    candidates = [_translasso_oracle(x_target, y_target, [], source_data, lambda_constant, Lasso)]
    for size in _translasso_candidate_sizes(len(source_ranking)):
        selected = source_ranking[:size]
        candidates.append(
            _translasso_oracle(x_target, y_target, selected, source_data, lambda_constant, Lasso)
        )
    unique_candidates: list[np.ndarray] = []
    for candidate in candidates:
        if not any(np.allclose(candidate, existing, rtol=0.0, atol=1e-12) for existing in unique_candidates):
            unique_candidates.append(candidate)
    standardized_coefficients = _translasso_q_aggregate(
        np.column_stack(unique_candidates), x_aggregate, y_aggregate
    )
    return LinearModel(coefficients=standardized_coefficients / feature_scale)


def random_ridge(
    task: AdaptationTask,
    *,
    loss: LossName = "mse",
    optimizer: OptimizerName = "pseudoinverse",
) -> LinearModel:
    """Multi-source random-coefficient ridge transfer by empirical prediction risk.

    Each environment supplies a separately tuned ridge estimate.  The paper's
    population-optimal weights require externally estimated random-effect
    variances and cross-trait correlations; those are unavailable in our
    general interface.  We therefore use its empirical prediction-risk
    alternative: source predictions and cross-fitted target-ridge predictions
    are linearly combined to minimize target prediction MSE, then the target
    ridge is refitted on all selected target rows before combining coefficients.
    """
    if loss != "mse":
        raise ValueError(f"Unsupported loss {loss!r}; only 'mse' is available")
    if optimizer != "pseudoinverse":
        raise ValueError(f"Unsupported optimizer {optimizer!r}; only 'pseudoinverse' is available")
    try:
        from sklearn.linear_model import Ridge, RidgeCV
    except ImportError as error:  # pragma: no cover
        raise ImportError("random_ridge requires scikit-learn") from error
    target_x, target_y = _validate_regression_data(task.target_x, task.target_y)
    source_names = tuple(sorted(task.source_environments))
    if not source_names:
        raise ValueError("random_ridge requires at least one source environment")
    source_betas: list[np.ndarray] = []
    for name in source_names:
        environment = task.source_environments[name]
        x_source, y_source = _validate_regression_data(environment.x, environment.y)
        if x_source.shape[1] != target_x.shape[1]:
            raise ValueError("All source and target environments must share a feature dimension")
        alpha = _ridge_alpha(x_source, y_source, RidgeCV)
        source_betas.append(Ridge(alpha=alpha, fit_intercept=False).fit(x_source, y_source).coef_)
    target_alpha, target_out_of_fold = _ridge_target_cv_predictions(target_x, target_y, Ridge, task)
    prediction_columns = [target_out_of_fold]
    prediction_columns.extend(target_x @ beta for beta in source_betas)
    weights = np.linalg.pinv(np.column_stack(prediction_columns)) @ target_y
    target_beta = Ridge(alpha=target_alpha, fit_intercept=False).fit(target_x, target_y).coef_
    return LinearModel(coefficients=np.column_stack((target_beta, *source_betas)) @ weights)


def _ridge_penalty_grid(x: np.ndarray, *, num_alphas: int) -> np.ndarray:
    """Return a scale-adaptive ridge grid in sklearn's objective convention."""
    scale = float(np.trace(x.T @ x) / x.shape[1])
    scale = scale if np.isfinite(scale) and scale > 0 else 1.0
    return scale * np.logspace(-7, 5, num_alphas)


def _ridge_alpha(x: np.ndarray, y: np.ndarray, RidgeCV, *, num_alphas: int = 31) -> float:
    """Tune a scale-aware ridge penalty by deterministic generalized CV."""
    alphas = _ridge_penalty_grid(x, num_alphas=num_alphas)
    return float(RidgeCV(alphas=alphas, fit_intercept=False, gcv_mode="svd").fit(x, y).alpha_)


def _ridge_target_cv_predictions(x: np.ndarray, y: np.ndarray, Ridge,
                                 task: AdaptationTask) -> tuple[float, np.ndarray]:
    """Select target ridge penalty and return its five-fold OOF predictions."""
    count = x.shape[0]
    folds = min(5, count)
    entropy = f"random_ridge:{task.target_name}:{task.budget}:{task.subset_number}:{task.target_indices.tolist()}"
    seed = int.from_bytes(hashlib.sha256(entropy.encode()).digest()[:8], "big")
    permutation = np.random.default_rng(seed).permutation(count)
    validation_folds = np.array_split(permutation, folds)
    alphas = _ridge_penalty_grid(x, num_alphas=5)
    predictions = np.empty((count, len(alphas)), dtype=np.float64)
    losses = np.empty(len(alphas), dtype=np.float64)
    for alpha_index, alpha in enumerate(alphas):
        for validation in validation_folds:
            train_mask = np.ones(count, dtype=bool)
            train_mask[validation] = False
            model = Ridge(alpha=float(alpha), fit_intercept=False).fit(x[train_mask], y[train_mask])
            predictions[validation, alpha_index] = model.predict(x[validation])
        losses[alpha_index] = _mean_square_error(predictions[:, alpha_index], y)
    selected = int(np.argmin(losses))
    return float(alphas[selected]), predictions[:, selected]


def _translasso_target_split(task: AdaptationTask) -> tuple[np.ndarray, np.ndarray]:
    """Reserve one deterministic third of target rows for independent aggregation."""
    count = task.target_x.shape[0]
    if count < 3:
        raise ValueError("translasso requires at least three selected target samples")
    entropy = f"translasso:{task.target_name}:{task.budget}:{task.subset_number}:{task.target_indices.tolist()}"
    seed = int.from_bytes(hashlib.sha256(entropy.encode()).digest()[:8], "big")
    permutation = np.random.default_rng(seed).permutation(count)
    held_out = max(1, count // 3)
    return permutation[held_out:], permutation[:held_out]


def _translasso_lambda_constant(x: np.ndarray, y: np.ndarray, LassoCV) -> float:
    """Select the common paper-scale Lasso constant on target training rows."""
    count, dimension = x.shape
    base = np.sqrt(2.0 * np.log(max(dimension, 2)) / count)
    if count < 2:
        return 1.0
    alphas = np.linspace(1.0, 0.1, 20) * base
    fit = LassoCV(alphas=alphas, cv=min(5, count), fit_intercept=False,
                  random_state=0, max_iter=2_000, tol=1e-3).fit(x, y)
    return float(fit.alpha_ / base)


def _translasso_feature_scale(
    target_x: np.ndarray, source_data: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Common RMS feature scale for target and every candidate source set."""
    all_x = np.concatenate((target_x, *(x for x, _ in source_data)))
    scale = np.sqrt(np.mean(all_x ** 2, axis=0))
    scale[scale < 1e-12] = 1.0
    return scale


def _translasso_candidate_sizes(source_count: int) -> tuple[int, ...]:
    """Use logarithmically many ranked source prefixes, retaining the full set.

    The paper evaluates every prefix when there are few sources.  With dozens
    of Causal Chamber environments that becomes quadratic in pooled source
    rows per target task.  Powers of two retain the same small/medium/full
    transfer range with logarithmic cost.
    """
    if source_count < 1:
        return ()
    sizes: list[int] = []
    size = 1
    while size < source_count:
        sizes.append(size)
        size *= 2
    sizes.append(source_count)
    return tuple(sizes)


def _translasso_rank_sources(x_target: np.ndarray, y_target: np.ndarray,
                              source_data: list[tuple[np.ndarray, np.ndarray]]) -> tuple[int, ...]:
    """Rank sites using the screened marginal-contrast index of Algorithm 3."""
    target_marginal = x_target.T @ y_target / x_target.shape[0]
    screen_size = min(x_target.shape[1], max(1, round(x_target.shape[0] / 3)))
    scores = []
    for x_source, y_source in source_data:
        contrast = x_source.T @ y_source / x_source.shape[0] - target_marginal
        scores.append(float(np.sum(np.sort(np.abs(contrast))[::-1][:screen_size] ** 2)))
    return tuple(np.argsort(scores).tolist())


def _translasso_oracle(x_target: np.ndarray, y_target: np.ndarray, selected_sources: list[int],
                       source_data: list[tuple[np.ndarray, np.ndarray],], lambda_constant: float,
                       Lasso) -> np.ndarray:
    """Two-stage Oracle Trans-Lasso estimator for one candidate source set."""
    dimension = x_target.shape[1]
    target_alpha = lambda_constant * np.sqrt(2.0 * np.log(max(dimension, 2)) / x_target.shape[0])
    if not selected_sources:
        return Lasso(alpha=target_alpha, fit_intercept=False, max_iter=2_000, tol=1e-3).fit(x_target, y_target).coef_
    source_x = np.concatenate([source_data[index][0] for index in selected_sources])
    source_y = np.concatenate([source_data[index][1] for index in selected_sources])
    source_alpha = lambda_constant * np.sqrt(2.0 * np.log(max(dimension, 2)) / source_x.shape[0])
    initial = Lasso(alpha=source_alpha, fit_intercept=False, max_iter=2_000, tol=1e-3).fit(source_x, source_y).coef_
    correction = Lasso(alpha=target_alpha, fit_intercept=False, max_iter=2_000, tol=1e-3).fit(
        x_target, y_target - x_target @ initial
    ).coef_
    return initial + correction


def _translasso_q_aggregate(candidates: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Iterative Q-aggregation from the authors' released reference code."""
    prediction = x @ candidates
    squared_errors = np.sum((y[:, None] - prediction) ** 2, axis=0)
    weights = _softmax(-squared_errors / 2.0)
    beta = candidates @ weights
    for _ in range(10):
        distances = np.sum((x @ beta[:, None] - prediction) ** 2, axis=0)
        updated = _softmax(-squared_errors / 2.0 + distances / 8.0)
        beta = candidates @ updated / 4.0 + 3.0 * beta / 4.0
        if np.sum(np.abs(updated - weights)) < 1e-3:
            break
        weights = updated
    return beta


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    weights = np.exp(shifted)
    return weights / np.sum(weights)


def _gart_target_split(task: AdaptationTask) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic approximately equal two-fold target split."""
    count = task.target_x.shape[0]
    if count < 2:
        raise ValueError("gart requires at least two selected target samples")
    entropy = f"gart:{task.target_name}:{task.budget}:{task.subset_number}:{task.target_indices.tolist()}"
    seed = int.from_bytes(hashlib.sha256(entropy.encode()).digest()[:8], "big")
    permutation = np.random.default_rng(seed).permutation(count)
    midpoint = count // 2
    return permutation[:midpoint], permutation[midpoint:]


def _mean_square_error(prediction: np.ndarray, outcome: np.ndarray) -> float:
    return float(np.mean((prediction - outcome) ** 2))


def _simplex_least_squares(predictions: np.ndarray, outcome: np.ndarray, minimize, *,
                           return_loss: bool = False) -> np.ndarray | float:
    """Fit a convex combination of prediction columns on the probability simplex."""
    del minimize
    count, components = predictions.shape
    def objective(weights):
        residual = predictions @ weights - outcome
        return float(residual @ residual / count)
    gram = predictions.T @ predictions / count
    cross = predictions.T @ outcome / count
    largest_eigenvalue = float(np.linalg.eigvalsh(gram)[-1])
    if largest_eigenvalue <= 1e-15:
        weights = np.full(components, 1.0 / components)
        return objective(weights) if return_loss else weights
    # FISTA with exact projection onto the simplex solves this small convex
    # quadratic without SLSQP's line-search failures at low target budgets.
    weights = np.full(components, 1.0 / components)
    extrapolated = weights.copy()
    acceleration = 1.0
    step = 1.0 / (2.0 * largest_eigenvalue)
    for _ in range(2_000):
        next_weights = _project_probability_simplex(
            extrapolated - step * (2.0 * (gram @ extrapolated - cross))
        )
        if np.max(np.abs(next_weights - weights)) <= 1e-10:
            weights = next_weights
            break
        next_acceleration = (1.0 + np.sqrt(1.0 + 4.0 * acceleration**2)) / 2.0
        extrapolated = next_weights + ((acceleration - 1.0) / next_acceleration) * (next_weights - weights)
        weights, acceleration = next_weights, next_acceleration
    loss = objective(weights)
    return loss if return_loss else weights


def _project_probability_simplex(values: np.ndarray) -> np.ndarray:
    """Euclidean projection onto nonnegative vectors summing to one."""
    ordered = np.sort(np.asarray(values, dtype=np.float64))[::-1]
    offsets = (np.cumsum(ordered) - 1.0) / np.arange(1, ordered.size + 1)
    active = np.flatnonzero(ordered > offsets)
    threshold = offsets[active[-1]] if active.size else offsets[-1]
    return np.maximum(values - threshold, 0.0)


def _gart_weighted_initial(x: np.ndarray, y: np.ndarray, first: np.ndarray, second: np.ndarray,
                           source_betas: np.ndarray, loss: LossName, optimizer: OptimizerName,
                           minimize) -> np.ndarray:
    """Paper Eq. 18--19: a two-fold cross-fitted weighted initial model."""
    initials: list[np.ndarray] = []
    for train, validation in ((first, second), (second, first)):
        beta_target = fit_linear_regression(x[train], y[train], loss=loss, optimizer=optimizer).coefficients
        candidates = np.column_stack((beta_target, source_betas))
        prediction = x[validation] @ candidates
        count, components = prediction.shape
        def objective(weights):
            residual = prediction @ weights - y[validation]
            return float(residual @ residual / count)
        def jacobian(weights):
            return 2.0 * prediction.T @ (prediction @ weights - y[validation]) / count
        result = minimize(objective, np.zeros(components), jac=jacobian,
                          bounds=[(0.0, 1.0)] + [(-1.0, 1.0)] * (components - 1),
                          method="L-BFGS-B", options={"ftol": 1e-12, "maxiter": 500})
        weights = np.asarray(result.x, dtype=np.float64)
        feasible = (
            np.all(np.isfinite(weights))
            and -1e-7 <= weights[0] <= 1.0 + 1e-7
            and np.all(weights[1:] >= -1.0 - 1e-7)
            and np.all(weights[1:] <= 1.0 + 1e-7)
        )
        if not result.success and not feasible:
            raise RuntimeError(f"GART initial-model optimization failed: {result.message}")
        weights = np.clip(weights, -1.0, 1.0)
        weights[0] = np.clip(weights[0], 0.0, 1.0)
        initials.append(candidates @ weights)
    return np.mean(initials, axis=0)


def _gart_weights(predictions: np.ndarray, outcome: np.ndarray, objective_matrix: np.ndarray,
                  threshold: float, minimize) -> np.ndarray:
    """Solve the target-guided GART simplex quadratic program (paper Eq. 29)."""
    count, components = predictions.shape
    # Round-off can otherwise leave the least-squares starting point exactly
    # on, or microscopically outside, the estimated-loss constraint.  That is
    # enough for SLSQP to incorrectly diagnose incompatible inequalities.
    objective_matrix = (objective_matrix + objective_matrix.T) / 2.0
    def objective(weights):
        return float(weights @ objective_matrix @ weights)
    def jacobian(weights):
        return 2.0 * objective_matrix @ weights
    def loss_constraint(weights):
        return threshold - _mean_square_error(predictions @ weights, outcome)
    def loss_constraint_jacobian(weights):
        return -2.0 * predictions.T @ (predictions @ weights - outcome) / count
    initial = _simplex_least_squares(predictions, outcome, minimize)
    initial_loss = _mean_square_error(predictions @ initial, outcome)
    threshold = max(threshold, initial_loss) + 1e-8 * max(1.0, abs(threshold), initial_loss)
    result = minimize(
        objective, initial, jac=jacobian, bounds=[(0.0, 1.0)] * components,
        constraints=(
            {"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0,
             "jac": lambda weights: np.ones_like(weights)},
            {"type": "ineq", "fun": loss_constraint, "jac": loss_constraint_jacobian},
        ), method="SLSQP", options={"ftol": 1e-8, "maxiter": 2000},
    )
    weights = np.asarray(result.x, dtype=np.float64)
    feasible = (
        np.all(np.isfinite(weights))
        and np.min(weights) >= -1e-7
        and abs(np.sum(weights) - 1.0) <= 1e-7
        and _mean_square_error(predictions @ weights, outcome) <= threshold + 1e-7 * max(1.0, threshold)
    )
    # SLSQP can report a line-search/compatibility status at an otherwise
    # feasible solution of this convex quadratic program.
    if not result.success and not feasible:
        # ``threshold`` was explicitly enlarged to include the best simplex
        # prediction fit, so this fallback is always feasible. It trades a
        # failed variance-minimization step for a valid GART candidate instead
        # of terminating the entire experiment.
        return _simplex_least_squares(predictions, outcome, minimize)
    return weights


def _loo_ridge_correction(x: np.ndarray, residual_target: np.ndarray) -> np.ndarray:
    """Choose the RLS correction strength by exact leave-one-out MSE.

    For the objective ``mean((x @ u - residual_target)**2) + lambda*||u||²``,
    every positive lambda admits closed-form fitted and leave-one-out residuals.
    The grid is dimensionless relative to the average feature variance, making
    it applicable to both the standardized synthetic data and real datasets.
    """
    sample_count, dimension = x.shape
    scale = float(np.trace(x.T @ x) / (sample_count * dimension))
    scale = scale if np.isfinite(scale) and scale > 0 else 1.0
    lambdas = scale * np.logspace(-8, 5, num=41)
    gram = x.T @ x
    identity = np.eye(dimension)
    best_loss = np.inf
    best_correction: np.ndarray | None = None
    for regularization in lambdas:
        # The paper's objective has m * lambda on the normal-equation diagonal.
        inverse = np.linalg.solve(gram + sample_count * regularization * identity, identity)
        correction = inverse @ x.T @ residual_target
        fitted_residual = residual_target - x @ correction
        leverage = np.sum((x @ inverse) * x, axis=1)
        denominator = 1.0 - leverage
        if np.any(np.abs(denominator) < 1e-12):
            continue
        loo_loss = float(np.mean((fitted_residual / denominator) ** 2))
        if np.isfinite(loo_loss) and loo_loss < best_loss:
            best_loss = loo_loss
            best_correction = correction
    if best_correction is None:
        raise RuntimeError("Could not compute a finite leave-one-out RLS correction")
    return best_correction


def tradaboost_r2(
    task: AdaptationTask,
    *,
    loss: LossName = "mse",
    optimizer: OptimizerName = "pseudoinverse",
) -> TrAdaBoostR2Model:
    """Fit Pardoe--Stone TrAdaBoost.R2 with pooled labelled source rows.

    ``adapt`` implements the canonical final-half weighted-median ensemble.
    The selected target labels are intentionally supplied to the estimator:
    this is a supervised adaptation method.  Individual source rows are
    reweighted by the external implementation, so separate source blocks are
    not required.
    """
    if loss != "mse":
        raise ValueError(f"Unsupported loss {loss!r}; only 'mse' is available")
    if optimizer != "pseudoinverse":
        raise ValueError(
            f"Unsupported optimizer {optimizer!r}; only 'pseudoinverse' is available"
        )
    try:
        from adapt.instance_based import TrAdaBoostR2
        from sklearn.linear_model import LinearRegression
    except ImportError as error:  # pragma: no cover - depends on optional install
        raise ImportError(
            "tradaboost_r2 requires the optional 'adapt' and scikit-learn dependencies; "
            "install the project requirements first"
        ) from error

    target_x, target_y = _validate_regression_data(task.target_x, task.target_y)
    source_x = np.concatenate([task.source_environments[name].x for name in sorted(task.source_environments)])
    source_y = np.concatenate([task.source_environments[name].y for name in sorted(task.source_environments)])
    source_x, source_y = _validate_regression_data(source_x, source_y)
    if source_x.shape[1] != target_x.shape[1]:
        raise ValueError("All source and target environments must share a feature dimension")

    estimator = TrAdaBoostR2(
        estimator=LinearRegression(fit_intercept=False),
        Xt=target_x,
        yt=target_y,
        n_estimators=30,
        random_state=0,
        verbose=0,
    )
    estimator.fit(source_x, source_y)
    return TrAdaBoostR2Model(estimator=estimator)


ALGORITHMS: Mapping[str, Algorithm] = {
    "source_only_ols": source_only_ols,
    "best_source_ols": best_source_ols,
    "target_only_ols": target_only_ols,
    "pseudo_lasso_centered": pseudo_lasso_centered,
    "stability_centered_elastic_net": stability_centered_elastic_net,
    "hypothesis_transfer_rls": hypothesis_transfer_rls,
    "gart": gart,
    "translasso": translasso,
    "random_ridge": random_ridge,
    "tradaboost_r2": tradaboost_r2,
    "mixed_risk": mixed_risk,
}


def get_algorithms(names: list[str] | tuple[str, ...]) -> list[Algorithm]:
    """Resolve launcher-supplied algorithm names, rejecting unknown names."""
    unknown = [name for name in names if name not in ALGORITHMS]
    if unknown:
        raise ValueError(f"Unknown algorithms: {', '.join(unknown)}")
    if len(set(names)) != len(names):
        raise ValueError("Algorithm names must be distinct")
    return [ALGORITHMS[name] for name in names]


def fit_linear_regression(
    x: np.ndarray,
    y: np.ndarray,
    *,
    loss: LossName = "mse",
    optimizer: OptimizerName = "pseudoinverse",
) -> LinearModel:
    """Fit no-intercept OLS with the Moore--Penrose pseudoinverse.

    The SVD-based computation ``pinv(X) @ y`` returns the unique
    minimum-Euclidean-norm least-squares solution, including when there are
    fewer target rows than features or columns are numerically dependent.
    """
    if loss != "mse":
        raise ValueError(f"Unsupported loss {loss!r}; only 'mse' is available")
    if optimizer != "pseudoinverse":
        raise ValueError(
            f"Unsupported optimizer {optimizer!r}; only 'pseudoinverse' is available"
        )
    x, y = _validate_regression_data(x, y)
    coefficients = np.linalg.pinv(x) @ y
    return LinearModel(coefficients=coefficients)


def _validate_regression_data(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError("x must be a nonempty two-dimensional matrix")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError("y must be one-dimensional and have one entry per row of x")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("x and y must contain only finite values")
    return x, y
