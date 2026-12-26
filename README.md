# Machine Learning — Ensemble Learning

University assignment on ensemble learning for classification with scikit-learn: Bagging, Random
Subspace, AdaBoost, Gradient Boosting, Random Forest and Stacking compared with CART, kNN, SVM and
Logistic Regression on real (wine, breast_cancer, digits 8-vs-rest) and synthetic
(`make_classification`) datasets.

## Status

| Question | Topic | Status |
|----------|-------|--------|
| Q1 | Base learners vs ensembles, macro/micro-F1, significance tests | ✅ done |
| Q2 | ROC analysis (breast_cancer) | ✅ done |
| Q3 | Bagging with CART / kNN / SVM, 2–20 estimators | ✅ done |
| Q4 | Random Subspace with CART / kNN / SVM, 2–20 estimators | ✅ done |
| Q5 | Stacking | ✅ done |
| Q6 | Stacking on synthetic data vs `class_sep` | ✅ done |

## Evaluation protocol

- Every model is `StandardScaler → model` in a scikit-learn `Pipeline`, so standardization is fitted
  on the training part of each fold only. In stacking, each base learner has its own scaler, so it is
  also refitted inside every inner-CV training fold.
- `RepeatedStratifiedKFold(n_splits=10, n_repeats=10)`; all models on a dataset share the same splits.
- macro-F1 and micro-F1 are computed per repetition from the pooled out-of-fold predictions and
  reported as mean ± sample standard deviation over the 10 repetitions; all 100 fold-level values are
  kept for statistical testing.
- Best-vs-rest comparisons use the corrected repeated k-fold CV paired t-test (Nadeau & Bengio, 2003;
  Bouckaert & Frank, 2004) with Holm's correction.
- Hyper-parameters are scikit-learn defaults except where the assignment specifies otherwise.
- ROC analysis (Q2) reuses the stored Q1 out-of-fold scores of one CV repetition (no refitting),
  with malignant as the positive class; AUC is cross-checked three independent ways.
- The random seed (`config.toml`) is used for the CV splitter and every model; results are bit-for-bit
  reproducible and independent of the number of parallel workers.

## Layout

```
config.toml              seed, k, N, parallel workers, cache directory
src/ensemble_lab/        data loaders, model factories, CV engine, statistics, ROC analysis,
                         plotting, cache, experiments
tests/                   unit tests and smoke tests
notebooks/               one notebook per question (runs or loads the experiments)
results/tables/          generated tables (CSV + Markdown)
results/figures/         generated figures
```

## Setup

Requires Python 3.14 (versions verified in `requirements.txt`).

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-deps
```

## Running

```bash
.venv/bin/python -m pytest              # unit tests
.venv/bin/python -m pytest -m smoke -s  # end-to-end smoke runs (one CV repetition)
.venv/bin/python -m ensemble_lab.experiments q1 [--force]   # run Q1, write results/tables/
.venv/bin/python -m ensemble_lab.experiments q2             # ROC analysis from cached Q1 results
.venv/bin/python -m ensemble_lab.experiments q3 [--force]   # Bagging sweep (171 configurations)
.venv/bin/python -m ensemble_lab.experiments q4 [--force]   # Random Subspace sweep + comparison with Q3
.venv/bin/python -m ensemble_lab.experiments q5 [--force]   # Stacking (base learners reused from Q1)
.venv/bin/python -m ensemble_lab.experiments q6 [--force]   # Stacking on 25 synthetic datasets vs class_sep
.venv/bin/jupyter lab notebooks/        # notebooks; FORCE_RECOMPUTE(_Q1) = True reruns from scratch
```

Raw CV results are cached in `results/cache/` (not versioned). The cache key covers the dataset and
model configuration, seed, CV settings, library versions and the relevant source code, so stale
results are never reused; `--force` / `FORCE_RECOMPUTE = True` recomputes everything.

Timing columns are measured inside parallel worker processes and vary between runs; they indicate
relative cost only.
