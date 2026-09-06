"""Hyperparameter search with nested cross-validation.

Tuning on cross-validation and then reporting that same cross-validation score is
the most common way to overstate a small-sample model. The inner loop here picks
hyperparameters; the outer loop scores a model whose hyperparameters were chosen
without ever seeing the fold it is scored on. The outer number is the one that
goes on the model card.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge
from sklearn.model_selection import GridSearchCV, KFold, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

RANDOM_STATE = 20260905


# ---------------------------------------------------------------------------
# Search spaces
# ---------------------------------------------------------------------------

def classifier_spaces() -> dict[str, tuple[Any, dict]]:
    """Each entry is (estimator, grid). Grids are deliberately small: with a few
    hundred rows, a large grid buys overfitting rather than performance."""
    return {
        "logistic_l2": (
            LogisticRegression(penalty="l2", class_weight="balanced",
                               max_iter=5000, solver="lbfgs",
                               random_state=RANDOM_STATE),
            {"model__C": [0.03, 0.1, 0.3, 1.0, 3.0]},
        ),
        "logistic_l1": (
            LogisticRegression(penalty="l1", class_weight="balanced",
                               max_iter=5000, solver="liblinear",
                               random_state=RANDOM_STATE),
            {"model__C": [0.03, 0.1, 0.3, 1.0, 3.0]},
        ),
        "elasticnet": (
            LogisticRegression(penalty="elasticnet", class_weight="balanced",
                               max_iter=5000, solver="saga",
                               random_state=RANDOM_STATE),
            {"model__C": [0.1, 0.5, 2.0], "model__l1_ratio": [0.2, 0.5, 0.8]},
        ),
        "hist_gb": (
            HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            {"model__max_depth": [2, 3], "model__learning_rate": [0.03, 0.08],
             "model__max_iter": [150, 300], "model__min_samples_leaf": [10, 25],
             "model__l2_regularization": [1.0]},
        ),
        "random_forest": (
            RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                   n_jobs=-1, random_state=RANDOM_STATE),
            {"model__max_depth": [3, 6, None], "model__min_samples_leaf": [3, 10]},
        ),
        "extra_trees": (
            ExtraTreesClassifier(n_estimators=400, class_weight="balanced",
                                 n_jobs=-1, random_state=RANDOM_STATE),
            {"model__max_depth": [6, None], "model__min_samples_leaf": [3, 10]},
        ),
        "svm_rbf": (
            SVC(kernel="rbf", probability=True, class_weight="balanced",
                random_state=RANDOM_STATE),
            {"model__C": [0.5, 2.0, 8.0], "model__gamma": ["scale", 0.02]},
        ),
    }


def regressor_spaces() -> dict[str, tuple[Any, dict]]:
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    return {
        "poisson": (PoissonRegressor(max_iter=5000),
                    {"model__alpha": [0.1, 0.5, 1.0, 3.0]}),
        "ridge": (Ridge(random_state=RANDOM_STATE),
                  {"model__alpha": [0.5, 2.0, 10.0, 50.0]}),
        "hist_gb": (HistGradientBoostingRegressor(random_state=RANDOM_STATE),
                    {"model__max_depth": [2, 3], "model__learning_rate": [0.03, 0.08],
                     "model__max_iter": [150, 300], "model__min_samples_leaf": [10, 25]}),
        "random_forest": (RandomForestRegressor(n_estimators=300, n_jobs=-1,
                                                random_state=RANDOM_STATE),
                          {"model__max_depth": [4, 8, None],
                           "model__min_samples_leaf": [3, 10]}),
    }


@dataclass
class NestedResult:
    family: str
    outer_mean: float
    outer_sd: float
    metric: str
    best_params: dict
    param_stability: dict = field(default_factory=dict)
    outer_scores: list[float] = field(default_factory=list)

    def as_row(self) -> dict:
        return {"family": self.family, "score": round(self.outer_mean, 4),
                "sd": round(self.outer_sd, 4), "metric": self.metric,
                "best_params": self.best_params}


def nested_cv(
    preprocessor,
    estimator,
    grid: dict,
    X: pd.DataFrame,
    y: pd.Series,
    kind: str = "binary",
    scoring: str | None = None,
    outer_splits: int = 5,
    outer_repeats: int = 2,
    inner_splits: int = 3,
) -> NestedResult:
    """Outer loop scores; inner loop tunes. The outer score is unbiased by tuning."""
    if scoring is None:
        scoring = "roc_auc" if kind == "binary" else "neg_mean_absolute_error"

    pipeline = Pipeline([("prep", clone(preprocessor)), ("model", estimator)])

    if kind == "binary":
        outer = RepeatedStratifiedKFold(n_splits=outer_splits, n_repeats=outer_repeats,
                                        random_state=RANDOM_STATE)
        splits = outer.split(X, y)
    else:
        splits = []
        for repeat in range(outer_repeats):
            kf = KFold(n_splits=outer_splits, shuffle=True,
                       random_state=RANDOM_STATE + repeat)
            splits.extend(kf.split(X))

    scores: list[float] = []
    chosen: list[tuple] = []

    for train_idx, test_idx in splits:
        inner = (KFold(n_splits=inner_splits, shuffle=True, random_state=RANDOM_STATE)
                 if kind != "binary" else inner_splits)
        search = GridSearchCV(clone(pipeline), grid, scoring=scoring, cv=inner,
                              n_jobs=-1, refit=True, error_score="raise")
        search.fit(X.iloc[train_idx], y.iloc[train_idx])
        best = search.best_estimator_

        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        if kind == "binary":
            if y_test.nunique() < 2:
                continue
            from sklearn.metrics import roc_auc_score
            scores.append(roc_auc_score(y_test, best.predict_proba(X_test)[:, 1]))
        else:
            from scipy.stats import spearmanr
            rho = spearmanr(y_test, best.predict(X_test)).statistic
            if not np.isnan(rho):
                scores.append(float(rho))
        chosen.append(tuple(sorted(search.best_params_.items())))

    stability: dict[str, int] = {}
    for params in chosen:
        stability[str(dict(params))] = stability.get(str(dict(params)), 0) + 1

    # The most frequently selected setting across outer folds is the one to refit on.
    best_params = dict(max(chosen, key=lambda p: stability[str(dict(p))])) if chosen else {}

    return NestedResult(
        family="",
        outer_mean=float(np.mean(scores)) if scores else 0.0,
        outer_sd=float(np.std(scores)) if scores else 0.0,
        metric="roc_auc" if kind == "binary" else "spearman",
        best_params=best_params,
        param_stability=stability,
        outer_scores=scores,
    )


def search_all(
    preprocessor,
    X: pd.DataFrame,
    y: pd.Series,
    kind: str = "binary",
    families: list[str] | None = None,
) -> list[NestedResult]:
    spaces = classifier_spaces() if kind == "binary" else regressor_spaces()
    if families:
        spaces = {k: v for k, v in spaces.items() if k in families}

    results: list[NestedResult] = []
    for name, (estimator, grid) in spaces.items():
        try:
            result = nested_cv(preprocessor, estimator, grid, X, y, kind=kind)
            result.family = name
            results.append(result)
        except Exception as exc:  # a family that will not fit is not fatal
            failed = NestedResult(family=name, outer_mean=0.0, outer_sd=0.0,
                                  metric="error", best_params={"error": str(exc)[:150]})
            results.append(failed)
    results.sort(key=lambda r: r.outer_mean, reverse=True)
    return results
