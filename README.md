# Domain Adaptation Experiments

Public implementation of the synthetic, CIFAR-10-C, and Causal Chamber experiments in Chapters 3 and 4 of the thesis. ICU data, ICU foundation-model embeddings, trained models, and ICU-specific estimators are intentionally excluded.

## Setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy scipy scikit-learn pandas matplotlib torch Pillow
pip install -r requirements.txt
```

Run the commands below from the repository root. Results are written to caller-specified directories and are excluded from Git.

## Modular Linear-Regression Adaptation Experiments

The root-level modules implement reusable leave-one-environment-out
adaptation experiments.  At each task, one environment is target, all other
environments are sources, and the target training data are sampled
deterministically at every requested budget.  The target test set is never
used during training or method selection.

The workflow is deliberately split into three stages.  New training runs use
one immutable loss artifact per method, so methods can be fitted independently
without loading or rewriting one another's test losses:

1. `run_training` fits methods and writes one compressed loss artifact.
2. `run_scoring` bootstraps headroom support and computes aggregate point
   scores from that artifact.
3. `run_plots` renders figures from the saved artifacts alone.

This separation means scoring or figures can be changed without retraining.
All stages are available for `--experiment theoretical`; training can also use
headered numeric CSV files through `--experiment csv` and the intervention CSV
layout through `--experiment causal_chamber`.

### Available methods

- `source_only_ols`: OLS on all source rows.  It is fitted only once per
  target environment because it does not depend on the target subset.
- `best_source_ols`: fits one OLS model per source environment and returns the
  model with the lowest MSE on the permitted target subset. It is
  target-adaptive and therefore is refitted at every budget/subset.
- `target_only_ols`: OLS on the selected labelled target rows.
- `pseudo_lasso_centered`: multi-source centered Pseudo-Lasso.  It screens
  stable source coefficients to form a centre, then fits an all-feature Lasso
  target correction with deterministic five-fold target-subset `LassoCV` and
  no intercept for compatibility here. Its source screen is implemented in
  this project; it has no dependency on the separate `causal_chamber` code.
- `stability_centered_elastic_net`: elastic-net counterpart of the ICU
  stability-centred estimator. It uses the coordinatewise median of the
  separately fitted source coefficients as a robust centre, then fits a
  standardized target correction with deterministic five-fold `ElasticNetCV`,
  jointly selecting the penalty and L1/L2 balance. This reusable version does
  not carry over the ICU-specific reliability-weighted custom solver.
- `mixed_risk`: minimizes a weighted average of pooled-source and target MSE.
  Its source-risk weight is selected by deterministic five-fold target-only
  cross-validation; source rows are retained in every CV training fold and
  never used for validation. The theoretical experiment overrides this with
  its population-tuned version based on known generation parameters.
- `hypothesis_transfer_rls`: biased regularized least squares from
  Kuzborskij & Orabona (2013).  It averages the per-source OLS hypotheses and
  chooses a target correction ridge parameter by target-only leave-one-out
  MSE.
- `gart`: the low-dimensional plug-in Guided Adversarial Robust Transfer
  estimator of Xiong, Guo, and Cai.  It combines per-source OLS hypotheses
  through a target-guided constrained mixture, with deterministic two-fold
  target cross-fitting.  The paper's high-dimensional Lasso site estimators
  are replaced here by OLS because this framework currently supports only
  pseudoinverse linear regression.
- `translasso`: the adaptive multi-source Trans-Lasso of Li, Cai, and Li
  (2022).  It ranks sources by screened marginal contrasts, builds nested
  source-set candidates, applies two-stage Lasso bias correction, then uses
  Q-aggregation on a held-out deterministic target split.  Unlike the OLS
  methods, it uses RMS-standardized scikit-learn Lasso and Lasso
  cross-validation internally. With many source environments, it evaluates
  ranked source-prefix sizes `1, 2, 4, ...` and the full set rather than every
  prefix, keeping per-task runtime logarithmic in the number of sources.
- `random_ridge`: multi-source random-coefficient ridge transfer.  It fits a
  source-GCV-tuned ridge model per source and a five-fold target-CV ridge model;
  it learns unconstrained source and target mixing weights from cross-fitted
  target prediction risk.  The
  paper's population-optimal weights require externally supplied random-effect
  variances and genetic correlations, which are not assumed by this general
  data interface.
- `tradaboost_r2`: Pardoe & Stone's supervised TrAdaBoost.R2, implemented by
  the `adapt` package with no-intercept scikit-learn linear regression as the
  base learner.  It is an ensemble, so its artifact retains per-test-point
  losses but deliberately does not persist one beta vector.

All OLS fits use the Moore--Penrose pseudoinverse and therefore return the
minimum-norm solution when the target problem is underdetermined.

### Causal Chamber example

Use `--experiment causal_chamber` for
`lt_interventions_standard_v1`. Every CSV below `--data-dir` is one
environment. For each response (`ir_1`, `ir_2`, or `ir_3`), timestamp/config
metadata are excluded but the other two IR sensors remain predictors. The
persistent split manifest deterministically caps an oversized environment at
1,000 rows before splitting: with the default `--train-fraction .8`, it
therefore contributes exactly 800 train and 200 test rows.

```bash
python -m run_training \
  --experiment causal_chamber \
  --data-dir /cluster/scratch/llazzaroni/causal_chamber_data/lt_interventions_standard_v1 \
  --response ir_1 \
  --split-file results/causal_chamber/splits.json \
  --output-dir results/causal_chamber/ir_1/losses \
  --methods source_only_ols target_only_ols pseudo_lasso_centered \
  --seed 42 \
  --subset-seed 7
```

Run the same command with `--response ir_2` and `--response ir_3`, using a
separate output directory but the same split manifest. Scoring and plotting
then use `--experiment causal_chamber` with the usual loss, score, aggregate,
and output paths.

Score all three completed response experiments in one sequential command by
passing their common parent paths. This retains each response's task-score
rows beneath its own directory, then writes one response-prefixed pooled
`scores.json` and `aggregate_scores.json` at the common parent. The latter is
the final aggregate across every response/environment task:

```bash
python -m run_scoring \
  --experiment causal_chamber \
  --response all \
  --loss-dir /cluster/scratch/llazzaroni/causal_chamber \
  --score-file /cluster/scratch/llazzaroni/causal_chamber \
  --aggregate-file /cluster/scratch/llazzaroni/causal_chamber \
  --methods tradaboost_r2 \
  --bootstrap-replicates 500 \
  --seed 42
```

If the per-response score files already exist, recreate only the pooled score
and aggregate artifacts without bootstrapping again by adding `--combine-only`
to that command.

Render all response-specific relative-MSE plots plus one pooled set of score
distributions and aggregate bars with:

```bash
python -m run_plots \
  --experiment causal_chamber \
  --response all \
  --loss-dir /cluster/scratch/llazzaroni/causal_chamber \
  --score-file /cluster/scratch/llazzaroni/causal_chamber \
  --aggregate-file /cluster/scratch/llazzaroni/causal_chamber \
  --output-dir /cluster/scratch/llazzaroni/causal_chamber
```

To train all three response tasks sequentially in one command, use
`--response all` and make `--output-dir` their common parent. Artifacts are
written beneath `<output-dir>/<response>/losses/` to prevent task-name
collisions:

```bash
python -m run_training \
  --experiment causal_chamber \
  --data-dir /cluster/scratch/llazzaroni/causal_chamber_data/lt_interventions_standard_v1 \
  --response all \
  --split-file results/causal_chamber/splits.json \
  --output-dir results/causal_chamber \
  --methods source_only_ols target_only_ols pseudo_lasso_centered \
  --seed 42 \
  --subset-seed 7
```

### Theoretical linear-Gaussian example

Train the default theoretical methods and save separate loss artifacts:

```bash
python -m run_training \
  --experiment theoretical \
  --output-dir results/theoretical/losses \
  --seed 42 \
  --subset-seed 7
```

Fit one additional method without reading or rewriting saved baselines:

```bash
python -m run_training \
  --experiment theoretical \
  --output-dir results/theoretical/losses \
  --methods hypothesis_transfer_rls \
  --seed 42 \
  --subset-seed 7
```

`tradaboost_r2` is intentionally opt-in because it performs 30 weighted OLS
fits per target subset and is substantially slower:

```bash
python -m run_training \
  --experiment theoretical \
  --output-dir results/theoretical/losses \
  --methods tradaboost_r2 \
  --seed 42 \
  --subset-seed 7
```

Compute scores and aggregate point summaries.  The progress bar covers
task-level headroom bootstrapping:

```bash
python -m run_scoring \
  --experiment theoretical \
  --loss-dir results/theoretical/losses \
  --score-file results/theoretical/scores.json \
  --aggregate-file results/theoretical/aggregate_scores.json \
  --bootstrap-replicates 500 \
  --seed 42
```

Pass `--methods` to score or rescore only a subset.  Their rows replace only
those methods in the saved score and aggregate artifacts; the bootstrap seed
streams are method-independent, so matching target/budget/subset replicates
remain identical whether methods are scored together or later.

Render plots without retraining or rescoring:

```bash
python -m run_plots \
  --experiment theoretical \
  --loss-dir results/theoretical/losses \
  --score-file results/theoretical/scores.json \
  --aggregate-file results/theoretical/aggregate_scores.json \
  --output-dir results/theoretical/plots
```

The aggregate-score bar chart includes every method recorded in the aggregate
artifact; each method is evaluated on the same positive-headroom task cohort.

Legacy combined artifacts remain supported.  Split one into the new layout
without deleting the original with `python -m split_loss_artifact --input-file
results/theoretical/losses.npz --output-dir results/theoretical/losses`.

The synthetic generator uses a deterministic seed, creates fresh structural
draws for every `beta_0` repetition, and evaluates every environment as the
target.  Its test-loss oracle is the known noise variance rather than a fitted
full-target reference.

## Anti-Causal Synthetic Experiment

`synthetic_anti_causal/` implements Section 4.1: 20 covariates, 10 source environments with 1,000 labelled observations each, 100 target environments, five stable and 15 unstable coordinates, six target budgets `100, 200, 400, 800, 1200, 1500`, a 400-observation target test set, five structural draws, and a 2,000-replicate hierarchical paired bootstrap.

```bash
python -m synthetic_anti_causal.run_penalty_effect_sweep \
  --output-dir results/synthetic_anti_causal
```

Run the unlabeled-target-budget sensitivity analysis with:

```bash
python -m synthetic_anti_causal.run_unlabeled_budget_sweep \
  --output-dir results/synthetic_anti_causal_unlabeled_budget
```

## Shared-Support Synthetic Experiment

`synthetic_shared_support/` implements Section 4.4: source-only OLS, target-only OLS, mixed estimation, and Pseudo Lasso. Defaults are eight source environments with 1,000 observations each; 40 predictors; 20 shared, five source-specific, and five target-specific coefficients; 50 draws; a 1,000-observation test set; a 2,000-observation full-target OLS reference; and budgets `5, 10, 20, 30, 50, 100, 200, 400, 800`.

```bash
python -m synthetic_shared_support.run_experiment \
  --output-json results/synthetic_shared_support/results.json \
  --output-dir results/synthetic_shared_support/reported
```

The support screen requires source-coefficient sign agreement and relative standard error below `0.35`; the target correction penalty is selected by five-fold target cross-validation. Replot saved output with:

```bash
python -m synthetic_shared_support.replot_results \
  --results-json results/synthetic_shared_support/results.json \
  --output-dir results/synthetic_shared_support/reported
```

## Environment-Disjoint CIFAR-10-C

`CIFAR-10-C/` assigns every underlying CIFAR identity to exactly one of 19 corruption environments. IDs are shared across severity blocks only within their assigned environment. The split used for the reported experiments is class-stratified **70%/15%/15% train/validation/test**, yielding the recorded `370/80/80` or `360/80/80` base-image counts per environment.

This differs from the thesis text, which says a fixed 20% test split. The code below intentionally preserves the actual 70/15/15 experimental design, so the thesis should be corrected rather than regenerating the reported experiments.

The retained methods are source OLS and the anti-causal moment penalty, evaluated as ten one-vs-rest tasks at severity 5. Pixel inputs and frozen 384-dimensional DINOv2 ViT-S/14 embeddings are each reduced to PCA dimension 20. Unlabelled target budgets are `50, 100, 200, 300, all` (`-1`).

Create the reusable split:

```bash
python CIFAR-10-C/create_disjoint_environment_splits.py \
  --data-dir /path/to/CIFAR-10-C \
  --output results/cifar10c_disjoint_splits_seed_42.npz \
  --seed 42
```

Run the pixel PCA-20 source baseline and anti-causal penalty:

```bash
CIFAR-10-C/disjoint_source_baseline/run_source_baseline.sh \
  --data-dir /path/to/CIFAR-10-C \
  --split-file results/cifar10c_disjoint_splits_seed_42.npz \
  --severity 5 \
  --n-components 20 \
  --output-root results/cifar_pixel_pca20_source

CIFAR-10-C/disjoint_anti_causal_penalty/run_anti_causal_penalty.sh \
  --data-dir /path/to/CIFAR-10-C \
  --split-file results/cifar10c_disjoint_splits_seed_42.npz \
  --severity 5 \
  --n-components 20 \
  --budget 50,100,200,300,-1 \
  --baseline-root results/cifar_pixel_pca20_source \
  --output-root results/cifar_pixel_pca20_penalty
```

Extract DINO embeddings once. On an offline compute node, pass a local DINOv2 clone and checkpoint:

```bash
CIFAR-10-C/run_extract_dinov2_vits14_embeddings.sh \
  --data-dir /path/to/CIFAR-10-C \
  --output-root results/dinov2_vits14_embeddings \
  --model-repo /path/to/dinov2 \
  --weights-path /path/to/dinov2_vits14_pretrain.pth \
  --batch-size 512
```

Run DINO PCA-20 source baseline and penalty:

```bash
CIFAR-10-C/disjoint_source_baseline/run_source_baseline.sh \
  --data-dir /path/to/CIFAR-10-C \
  --split-file results/cifar10c_disjoint_splits_seed_42.npz \
  --severity 5 \
  --embedding-root results/dinov2_vits14_embeddings \
  --embedding-pca-components 20 \
  --output-root results/cifar_dinov2_pca20_source

CIFAR-10-C/disjoint_anti_causal_penalty/run_anti_causal_penalty.sh \
  --data-dir /path/to/CIFAR-10-C \
  --split-file results/cifar10c_disjoint_splits_seed_42.npz \
  --severity 5 \
  --embedding-root results/dinov2_vits14_embeddings \
  --embedding-pca-components 20 \
  --budget 50,100,200,300,-1 \
  --baseline-root results/cifar_dinov2_pca20_source \
  --output-root results/cifar_dinov2_pca20_penalty
```

Create aggregate curves and the task-by-environment heatmap with:

```bash
CIFAR-10-C/plot_anti_causal_penalty.sh \
  --data-root results \
  --baseline-dir cifar_pixel_pca20_source \
  --penalty-dir cifar_pixel_pca20_penalty \
  --penalty-label "Anti-causal penalty" \
  --aggregate-only
```

Use the DINO output names for the embedding plots. Add `--metric mse` for MSE summaries.

## Causal Chamber

`causal_chamber/` implements Section 4.5. It evaluates responses `ir_1`, `ir_2`, and `ir_3` over the intervention environments. Data are split 60%/20%/20% train/validation/test; train plus validation supply the 800 labelled target observations, and test contains 200 observations. Target budgets are `30, 50, 100, 200, 400, 800`, with three target-subset seeds.

The final implementation excludes all `ir_1`, `ir_2`, and `ir_3` columns from predictors. This differs from the thesis wording that says only the response is excluded and therefore reports 39 predictors. Update that wording before publication.

```bash
DATA_DIR=/path/to/lt_interventions_standard_v1
OUT_DIR=results/causal_chamber
MANIFEST="$OUT_DIR/splits.json"

for RESPONSE in ir_1 ir_2 ir_3; do
  python -m causal_chamber.run_experiment \
    --data-dir "$DATA_DIR" \
    --manifest "$MANIFEST" \
    --response "$RESPONSE" \
    --budgets 30 50 100 200 400 800 \
    --methods source_only_ols target_only_ols pseudo_lasso_centered mixed_estimator \
    --ranked-feature-counts 5 10 15 \
    --cv-folds 5 \
    --subset-seeds 0 1 2 \
    --output-root "$OUT_DIR" \
    --experiment-name "${RESPONSE}_3seeds"
done
```

The centered Pseudo Lasso and mixed estimator select their hyperparameters through five-fold target-data cross-validation. Pool the three response experiments with:

```bash
python -m causal_chamber.plot_results \
  --experiment-dir \
    results/causal_chamber/ir_1_3seeds \
    results/causal_chamber/ir_2_3seeds \
    results/causal_chamber/ir_3_3seeds \
  --pool-tasks \
  --integration-min-budget 30 \
  --output-dir results/causal_chamber/pooled
```
