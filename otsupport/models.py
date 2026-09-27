"""Model fitting and evaluation.

Two principles run through this module.

First, parsimony wins ties. At these sample sizes a gradient-boosted model
rarely beats a regularised linear one by more than noise, and a therapist can
read the linear one. The selector only prefers the complex model when it clears
the simple one by more than the cross-validation standard deviation.

Second, every reported number is accompanied by the checks that would expose it
as an artifact: a dummy floor, a label-permutation null, and a contrast against
training on the quarantined rows.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import (
    average_precision_score, brier_score_loss, mean_absolute_error,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, KFold
from sklearn.pipeline import Pipeline

from . import features as featmod
from .schema import TargetSpec

warnings.filterwarnings("ignore", category=FutureWarning)

MODEL_DIR = Path("models")
RANDOM_STATE = 20260905


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------

def candidate_classifiers() -> dict[str, Any]:
    return {
        # C=0.03 and alpha=3.0 come from the nested-CV sweep in `otsupport tune`
        # (reports/tuning_sweep.json). Stronger regularisation than the defaults,
        # which is what a few hundred rows against ~50 features should want.
        "logistic": LogisticRegression(
            penalty="l2", C=0.03, class_weight="balanced",
            max_iter=5000, solver="lbfgs", random_state=RANDOM_STATE,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_depth=3, max_iter=200, learning_rate=0.06,
            min_samples_leaf=15, l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }


def candidate_regressors() -> dict[str, Any]:
    return {
        "poisson": PoissonRegressor(alpha=3.0, max_iter=5000),
        "gradient_boosting": HistGradientBoostingRegressor(
            max_depth=3, max_iter=200, learning_rate=0.06,
            min_samples_leaf=15, l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }


@dataclass
class CVResult:
    model: str
    metrics: dict[str, float]
    per_fold: dict[str, list[float]] = field(default_factory=dict)

    def headline(self, kind: str) -> float:
        return self.metrics.get("pr_auc" if kind == "binary" else "spearman", 0.0)


@dataclass
class TrainedModel:
    target: str
    kind: str
    algorithm: str
    pipeline: Any
    metrics: dict[str, float]
    baseline: dict[str, float]
    permutation: dict[str, float]
    n_rows: int
    n_features: int
    feature_names: list[str]
    numeric: list[str]
    categorical: list[str]
    explanation: list[dict]
    calibration: dict[str, list[float]]
    candidates: dict[str, dict[str, float]]
    operating_points: dict[str, dict] = field(default_factory=dict)
    curves: dict = field(default_factory=dict)
    trained_on: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    notes: list[str] = field(default_factory=list)

    def save(self, directory: Path = MODEL_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.target}.joblib"
        joblib.dump(self, path)
        meta = {k: v for k, v in asdict(self).items() if k != "pipeline"}
        (directory / f"{self.target}.json").write_text(
            json.dumps(meta, indent=2, default=str), encoding="utf-8"
        )
        return path

    @staticmethod
    def load(target: str, directory: Path = MODEL_DIR) -> "TrainedModel":
        return joblib.load(directory / f"{target}.joblib")


# ---------------------------------------------------------------------------
# Cross-validated evaluation
# ---------------------------------------------------------------------------

def _cv_classifier(pipeline, X, y, n_splits=5, n_repeats=10) -> CVResult:
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                 random_state=RANDOM_STATE)
    roc, pr, brier = [], [], []
    for train_idx, test_idx in cv.split(X, y):
        model = clone(pipeline)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = model.predict_proba(X.iloc[test_idx])[:, 1]
        truth = y.iloc[test_idx]
        if truth.nunique() < 2:
            continue
        roc.append(roc_auc_score(truth, proba))
        pr.append(average_precision_score(truth, proba))
        brier.append(brier_score_loss(truth, proba))
    return CVResult(
        model="",
        metrics={
            "roc_auc": float(np.mean(roc)), "roc_auc_sd": float(np.std(roc)),
            "pr_auc": float(np.mean(pr)), "pr_auc_sd": float(np.std(pr)),
            "brier": float(np.mean(brier)),
            "positive_rate": float(np.mean(y)),
        },
        per_fold={"roc_auc": roc, "pr_auc": pr},
    )


def _cv_regressor(pipeline, X, y, n_splits=5, n_repeats=5) -> CVResult:
    from scipy.stats import spearmanr
    maes, rhos = [], []
    for repeat in range(n_repeats):
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE + repeat)
        for train_idx, test_idx in cv.split(X):
            model = clone(pipeline)
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            pred = model.predict(X.iloc[test_idx])
            truth = y.iloc[test_idx]
            maes.append(mean_absolute_error(truth, pred))
            if truth.nunique() > 1:
                rho = spearmanr(truth, pred).statistic
                if not np.isnan(rho):
                    rhos.append(rho)
    return CVResult(
        model="",
        metrics={
            "mae": float(np.mean(maes)), "mae_sd": float(np.std(maes)),
            "spearman": float(np.mean(rhos)) if rhos else 0.0,
            "spearman_sd": float(np.std(rhos)) if rhos else 0.0,
            "mean_target": float(np.mean(y)),
        },
        per_fold={"mae": maes},
    )


def permutation_null(pipeline, X, y, kind: str, n_permutations: int = 25) -> dict[str, float]:
    """Refit on shuffled labels. A real model collapses to chance here.

    This is the check that would have caught the default-vector artifact if the
    quality gate had not: a model learning data-entry structure still scores
    above chance on permuted clinical labels only if the split itself leaks.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    scores = []
    for _ in range(n_permutations):
        shuffled = pd.Series(rng.permutation(y.values), index=y.index)
        if kind == "binary":
            result = _cv_classifier(pipeline, X, shuffled, n_splits=5, n_repeats=1)
            scores.append(result.metrics["pr_auc"])
        else:
            result = _cv_regressor(pipeline, X, shuffled, n_splits=5, n_repeats=1)
            scores.append(result.metrics["spearman"])
    return {
        "mean": float(np.mean(scores)),
        "p95": float(np.percentile(scores, 95)),
        "n_permutations": n_permutations,
    }


def dummy_floor(X, y, kind: str) -> dict[str, float]:
    if kind != "binary":
        return {"mae": float(np.mean(np.abs(y - y.mean()))), "spearman": 0.0}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pr, roc = [], []
    for train_idx, test_idx in cv.split(X, y):
        dummy = DummyClassifier(strategy="prior").fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = dummy.predict_proba(X.iloc[test_idx])[:, 1]
        pr.append(average_precision_score(y.iloc[test_idx], proba))
        roc.append(0.5)
    return {"pr_auc": float(np.mean(pr)), "roc_auc": float(np.mean(roc))}


# ---------------------------------------------------------------------------
# Explanation
# ---------------------------------------------------------------------------

def _feature_names(pipeline: Pipeline, numeric: list[str], categorical: list[str]) -> list[str]:
    try:
        return list(pipeline.named_steps["prep"].get_feature_names_out())
    except Exception:
        return numeric + categorical


def explain(pipeline: Pipeline, X, y, numeric, categorical, kind: str,
            top_k: int = 15) -> list[dict]:
    """Coefficients when linear, permutation importance otherwise."""
    names = _feature_names(pipeline, numeric, categorical)
    estimator = pipeline.named_steps["model"]

    if hasattr(estimator, "coef_"):
        coefs = np.ravel(estimator.coef_)
        rows = [
            {"feature": n, "label": featmod.pretty_name(n),
             "weight": float(c), "direction": "increases" if c > 0 else "decreases"}
            for n, c in zip(names, coefs)
        ]
        rows.sort(key=lambda r: abs(r["weight"]), reverse=True)
        return rows[:top_k]

    from sklearn.inspection import permutation_importance
    scoring = "average_precision" if kind == "binary" else "neg_mean_absolute_error"
    result = permutation_importance(pipeline, X, y, n_repeats=8,
                                    random_state=RANDOM_STATE, scoring=scoring)
    rows = [
        {"feature": n, "label": featmod.pretty_name(n),
         "weight": float(m), "direction": "contributes"}
        for n, m in zip(numeric + categorical, result.importances_mean)
    ]
    rows.sort(key=lambda r: abs(r["weight"]), reverse=True)
    return rows[:top_k]


def out_of_fold_proba(pipeline, X, y, n_splits: int = 5) -> np.ndarray:
    """Predicted probability for every row, from a model that never saw it.

    Everything reported downstream - precision, recall, F1, the ROC and PR
    curves, the confusion matrix - is derived from these, so no number on the
    dashboard is an in-sample number.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y), dtype=float)
    for train_idx, test_idx in cv.split(X, y):
        model = clone(pipeline).fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
    return oof


def classification_metrics(y, proba, threshold: float = 0.5) -> dict[str, float]:
    """Precision, recall, F1 and the confusion matrix at one operating point."""
    truth = np.asarray(y).astype(int)
    predicted = (np.asarray(proba) >= threshold).astype(int)

    tp = int(((predicted == 1) & (truth == 1)).sum())
    fp = int(((predicted == 1) & (truth == 0)).sum())
    fn = int(((predicted == 0) & (truth == 1)).sum())
    tn = int(((predicted == 0) & (truth == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    balanced = (recall + specificity) / 2

    return {
        "threshold": round(float(threshold), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "specificity": round(specificity, 4),
        "balanced_accuracy": round(balanced, 4),
        "accuracy": round((tp + tn) / max(len(truth), 1), 4),
        "npv": round(tn / (tn + fn), 4) if (tn + fn) else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n": int(len(truth)),
        "positives": int(truth.sum()),
    }


def _thin(points: list[tuple[float, float]], limit: int = 120) -> list[tuple[float, float]]:
    """Even sample of a curve - a chart cannot use 566 coordinates."""
    if len(points) <= limit:
        return points
    step = len(points) / limit
    sampled = [points[int(i * step)] for i in range(limit)]
    if sampled[-1] != points[-1]:
        sampled.append(points[-1])
    return sampled


def curve_data(y, proba) -> dict:
    """ROC, precision-recall, and a threshold sweep, all from out-of-fold scores."""
    from sklearn.metrics import precision_recall_curve, roc_curve

    truth = np.asarray(y).astype(int)
    scores = np.asarray(proba, dtype=float)

    fpr, tpr, _ = roc_curve(truth, scores)
    precision, recall, pr_thresholds = precision_recall_curve(truth, scores)

    # Confusion counts travel with each threshold so the interface can move the
    # operating point without needing the raw out-of-fold scores.
    sweep = []
    for threshold in np.round(np.arange(0.05, 0.96, 0.05), 2):
        metrics = classification_metrics(truth, scores, float(threshold))
        sweep.append({"threshold": float(threshold),
                      "precision": metrics["precision"],
                      "recall": metrics["recall"],
                      "f1": metrics["f1"],
                      "specificity": metrics["specificity"],
                      "accuracy": metrics["accuracy"],
                      "balanced_accuracy": metrics["balanced_accuracy"],
                      "tp": metrics["tp"], "fp": metrics["fp"],
                      "fn": metrics["fn"], "tn": metrics["tn"]})

    best = max(sweep, key=lambda row: row["f1"]) if sweep else {"threshold": 0.5}

    return {
        "roc": [{"x": round(float(a), 4), "y": round(float(b), 4)}
                for a, b in _thin(list(zip(fpr, tpr)))],
        "pr": [{"x": round(float(a), 4), "y": round(float(b), 4)}
               for a, b in _thin(list(zip(recall, precision)))],
        "sweep": sweep,
        "best_f1_threshold": float(best["threshold"]),
        "prevalence": round(float(truth.mean()), 4),
    }


def calibration_points(pipeline, X, y, n_bins: int = 8) -> dict[str, list[float]]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y), dtype=float)
    for train_idx, test_idx in cv.split(X, y):
        model = clone(pipeline).fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
    try:
        observed, predicted = calibration_curve(y, oof, n_bins=n_bins, strategy="quantile")
        return {"predicted": [float(v) for v in predicted],
                "observed": [float(v) for v in observed]}
    except Exception:
        return {"predicted": [], "observed": []}


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------

def train(
    df: pd.DataFrame,
    target: TargetSpec,
    blocked: list[str] | None = None,
    notes: list[str] | None = None,
) -> TrainedModel:
    X, y, numeric, categorical = featmod.prepare(df, target, blocked)
    if len(X) < target.min_rows:
        raise ValueError(
            f"target '{target.name}': {len(X)} labelled rows, need {target.min_rows}"
        )

    kind = "binary" if target.kind == "binary" else "count"
    candidates = candidate_classifiers() if kind == "binary" else candidate_regressors()
    prep = featmod.build_preprocessor(numeric, categorical)

    results: dict[str, CVResult] = {}
    for name, estimator in candidates.items():
        pipeline = Pipeline([("prep", clone(prep)), ("model", estimator)])
        result = _cv_classifier(pipeline, X, y) if kind == "binary" else _cv_regressor(pipeline, X, y)
        result.model = name
        results[name] = result

    # Parsimony rule: the complex model must clear the simple one by more than
    # one cross-validation standard deviation to be worth its opacity.
    simple = "logistic" if kind == "binary" else "poisson"
    complex_ = "gradient_boosting"
    metric = "pr_auc" if kind == "binary" else "spearman"
    sd_key = f"{metric}_sd"
    simple_score = results[simple].metrics[metric]
    complex_score = results[complex_].metrics[metric]
    margin = results[simple].metrics.get(sd_key, 0.0)
    chosen = complex_ if complex_score > simple_score + margin else simple

    pipeline = Pipeline([("prep", clone(prep)), ("model", candidates[chosen])])
    pipeline.fit(X, y)

    # Threshold-dependent metrics come from out-of-fold scores so that the
    # precision and recall on the dashboard are not in-sample numbers.
    operating_points: dict[str, dict] = {}
    curves: dict = {}
    if kind == "binary":
        oof = out_of_fold_proba(pipeline, X, y)
        curves = curve_data(y, oof)
        operating_points = {
            "default": classification_metrics(y, oof, 0.5),
            "best_f1": classification_metrics(y, oof, curves["best_f1_threshold"]),
        }

    note_list = list(notes or [])
    if chosen == simple:
        note_list.append(
            f"Linear model retained: gradient boosting scored {complex_score:.3f} "
            f"vs {simple_score:.3f}, inside one CV standard deviation ({margin:.3f})."
        )

    return TrainedModel(
        target=target.name,
        kind=target.kind,
        algorithm=chosen,
        pipeline=pipeline,
        metrics=results[chosen].metrics,
        baseline=dummy_floor(X, y, kind),
        permutation=permutation_null(pipeline, X, y, kind),
        n_rows=len(X),
        n_features=len(numeric) + len(categorical),
        feature_names=_feature_names(pipeline, numeric, categorical),
        numeric=numeric,
        categorical=categorical,
        explanation=explain(pipeline, X, y, numeric, categorical, kind),
        calibration=calibration_points(pipeline, X, y) if kind == "binary" else {},
        candidates={name: r.metrics for name, r in results.items()},
        operating_points=operating_points,
        curves=curves,
        notes=note_list,
    )


def stub_contrast(
    clean: pd.DataFrame,
    full: pd.DataFrame,
    target: TargetSpec,
) -> dict[str, float]:
    """Score the same recipe on quarantined-included data.

    Reported alongside the real number so the inflation is visible rather than
    something a reader has to take on trust.
    """
    out: dict[str, float] = {}
    for label, frame in (("clean", clean), ("with_stubs", full)):
        try:
            X, y, numeric, categorical = featmod.prepare(frame, target)
            if len(X) < 50 or (target.kind == "binary" and y.nunique() < 2):
                continue
            prep = featmod.build_preprocessor(numeric, categorical)
            estimator = (candidate_classifiers()["logistic"] if target.kind == "binary"
                         else candidate_regressors()["poisson"])
            pipeline = Pipeline([("prep", prep), ("model", estimator)])
            if target.kind == "binary":
                res = _cv_classifier(pipeline, X, y, n_repeats=3)
                out[f"{label}_pr_auc"] = round(res.metrics["pr_auc"], 4)
                out[f"{label}_roc_auc"] = round(res.metrics["roc_auc"], 4)
            else:
                res = _cv_regressor(pipeline, X, y, n_repeats=2)
                out[f"{label}_spearman"] = round(res.metrics["spearman"], 4)
            out[f"{label}_n"] = len(X)
        except Exception as exc:  # pragma: no cover - diagnostic path
            out[f"{label}_error"] = str(exc)[:120]
    return out


# ---------------------------------------------------------------------------
# Survival
# ---------------------------------------------------------------------------

@dataclass
class SurvivalModel:
    target: str
    fitter: Any
    preprocessor: Any
    feature_names: list[str]
    c_index: float
    c_index_sd: float
    n_rows: int
    n_events: int
    explanation: list[dict]
    # The columns the preprocessor was fitted on. Serving must use these rather
    # than re-deriving them from one row, where the coverage filter would drop
    # every field that happens to be blank for that child.
    numeric: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    trained_on: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    notes: list[str] = field(default_factory=list)

    def save(self, directory: Path = MODEL_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.target}.joblib"
        joblib.dump(self, path)
        meta = {k: v for k, v in asdict(self).items()
                if k not in {"fitter", "preprocessor"}}
        (directory / f"{self.target}.json").write_text(
            json.dumps(meta, indent=2, default=str), encoding="utf-8"
        )
        return path


def train_survival(df: pd.DataFrame, target: TargetSpec, penalizer: float = 0.3) -> SurvivalModel:
    """Cox proportional hazards on baseline features only.

    Binary classification would be wrong here: a child admitted last month has
    not "stayed", they are censored. Treating censoring as a negative label is
    the mistake that makes this target look easier than it is.
    """
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index

    frame = featmod.add_domain_summaries(featmod.add_milestone_features(df))
    duration = pd.to_numeric(frame[target.duration_column], errors="coerce")
    event = frame[target.event_column]
    mask = duration.notna() & event.notna() & (duration >= 0)
    frame, duration, event = frame.loc[mask], duration.loc[mask], event.loc[mask].astype(int)

    numeric, categorical = featmod.select_features(frame, target)
    X = frame[numeric + categorical].copy()
    for col in numeric:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
    for col in categorical:
        X[col] = X[col].astype("string").fillna("unknown")

    prep = featmod.build_preprocessor(numeric, categorical)
    design = prep.fit_transform(X)
    names = list(prep.get_feature_names_out())
    design_df = pd.DataFrame(design, columns=names, index=X.index)

    # Drop degenerate columns. Cox will not invert a singular design matrix, and
    # a near-constant column (e.g. a missing-indicator with two non-zero rows)
    # produces separation rather than a usable coefficient.
    keep = []
    for c in names:
        col = design_df[c]
        if col.std() <= 1e-8:
            continue
        if col.nunique() <= 2:
            minority = int(min(col.value_counts()))
            if minority < 10:
                continue
        keep.append(c)
    design_df = design_df[keep]

    fit_frame = design_df.copy()
    fit_frame["_duration"] = duration.values
    fit_frame["_event"] = event.values

    c_scores: list[float] = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for train_idx, test_idx in cv.split(fit_frame, event):
        try:
            fold = CoxPHFitter(penalizer=penalizer)
            fold.fit(fit_frame.iloc[train_idx], duration_col="_duration", event_col="_event")
            risk = fold.predict_partial_hazard(fit_frame.iloc[test_idx])
            c_scores.append(concordance_index(
                fit_frame.iloc[test_idx]["_duration"], -risk,
                fit_frame.iloc[test_idx]["_event"]))
        except Exception:
            continue

    fitter = CoxPHFitter(penalizer=penalizer)
    fitter.fit(fit_frame, duration_col="_duration", event_col="_event")

    summary = fitter.summary.sort_values("coef", key=abs, ascending=False)
    explanation = [
        {"feature": idx, "label": featmod.pretty_name(idx),
         "weight": float(row["coef"]), "hazard_ratio": float(row["exp(coef)"]),
         "p_value": float(row["p"]),
         "direction": "increases" if row["coef"] > 0 else "decreases"}
        for idx, row in summary.head(15).iterrows()
    ]

    return SurvivalModel(
        target=target.name,
        fitter=fitter,
        preprocessor=prep,
        feature_names=keep,
        numeric=numeric,
        categorical=categorical,
        c_index=float(np.mean(c_scores)) if c_scores else float("nan"),
        c_index_sd=float(np.std(c_scores)) if c_scores else float("nan"),
        n_rows=len(fit_frame),
        n_events=int(event.sum()),
        explanation=explanation,
        notes=[
            "Right-censored: children still attending are censored, not negatives.",
            "Attendance-derived columns are blocked from the feature set as "
            "definitionally circular with the outcome.",
        ],
    )
