"""Feature construction.

Reads canonical columns only, so the same builder works for any adapter. Every
transformation is inside a scikit-learn pipeline so that what is fitted on the
training fold is exactly what is applied at serving time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import schema
from .schema import TargetSpec
from .targets import CORE_ADL

CATEGORICAL = [
    "child.guardian_relationship",
    "child.delivery_mode",
    "child.payment_status",
]

# Never features: administrative, identifying, or quality-control artifacts.
ALWAYS_EXCLUDE = {
    "child.id", "child.site", "child.date_of_birth", "child.assessed_on",
    "child.admitted_on", "qa.source", "qa.is_default_vector",
    "qa.customisation_score", "qa.performance_completeness",
}


def add_domain_summaries(df: pd.DataFrame) -> pd.DataFrame:
    """Mean severity per performance domain.

    Cheap, robust, and clinically legible - a therapist reads "gross motor 0.7"
    immediately, and it gives the linear model a strong signal at low variance
    cost when individual items are missing.
    """
    df = df.copy()
    for domain, items in schema.PERFORMANCE_DOMAINS.items():
        cols = [schema.perf_col(domain, i) for i in items
                if schema.perf_col(domain, i) in df.columns]
        if cols:
            df[f"summary.{domain}"] = df[cols].mean(axis=1, skipna=True)
    perf = [c for c in schema.all_performance_columns() if c in df.columns]
    if perf:
        df["summary.overall_severity"] = df[perf].mean(axis=1, skipna=True)
    dx = [c for c in schema.all_dx_columns() if c in df.columns]
    if dx:
        df["summary.n_diagnoses"] = df[dx].astype(float).sum(axis=1)
    return df


MIN_COVERAGE = 0.05


MAX_OVERDUE = 4.0


def add_milestone_features(df: pd.DataFrame) -> pd.DataFrame:
    """Express severity relative to the age the milestone is normally reached.

    Raw severity is confounded with age: infants in this cohort average 0.70 on
    walking simply because they are infants. `delay.<item>` scales severity by how
    overdue the milestone is, so an unmet milestone counts for little at four
    months and a great deal at four years.
    """
    df = df.copy()
    # An adapter that does not map date of birth leaves no age column at all;
    # pd.to_numeric(None) yields a scalar NaN rather than None, so test for the
    # column rather than for a falsy value.
    if "child.age_months" not in df.columns:
        return df
    age = pd.to_numeric(df["child.age_months"], errors="coerce")
    if age.isna().all():
        return df

    produced: list[str] = []
    for domain, items in schema.PERFORMANCE_DOMAINS.items():
        for item in items:
            norm = schema.MILESTONE_NORMS.get(item)
            col = schema.perf_col(domain, item)
            if norm is None or col not in df.columns:
                continue
            overdue = (age / float(norm)).clip(upper=MAX_OVERDUE)
            name = f"delay.{item}"
            df[name] = pd.to_numeric(df[col], errors="coerce") * overdue
            produced.append(name)

    if produced:
        df["summary.delay_index"] = df[produced].mean(axis=1, skipna=True)
    return df


def select_features(
    df: pd.DataFrame,
    target: TargetSpec,
    blocked: list[str] | None = None,
    include_adl: bool | None = None,
    min_coverage: float = MIN_COVERAGE,
) -> tuple[list[str], list[str]]:
    """Choose numeric and categorical feature columns for a target.

    Columns observed for almost nobody (in this export, ADL play/leisure has two
    values in 909 rows) are dropped rather than imputed. Imputing a column that
    is 99.8% missing manufactures a constant and tells the model nothing.
    """
    blocked_set = set(blocked or []) | set(target.leakage_blocklist) | ALWAYS_EXCLUDE
    blocked_set.add(target.column)

    # ADL columns are the label for the ADL targets; they are features elsewhere.
    if include_adl is None:
        include_adl = not target.name.startswith("adl")
    if not include_adl:
        blocked_set |= set(schema.all_adl_columns())
        blocked_set |= {"outcome.adl_support_level", "outcome.adl_high_support"}

    numeric: list[str] = []
    for col in df.columns:
        if col in blocked_set or col in CATEGORICAL:
            continue
        if col.startswith(("text.", "raw.")):
            continue
        if col.startswith("outcome.") and col != target.column:
            # Outcomes other than the target are not available at assessment time.
            continue
        if col.startswith(("perf.", "dx.", "flag.", "summary.", "adl.", "delay.")):
            numeric.append(col)
        elif col == "child.age_months":
            numeric.append(col)

    if include_adl:
        numeric = [c for c in numeric if c not in
                   {"outcome.adl_support_level", "outcome.adl_high_support"}]

    if min_coverage > 0 and len(df):
        numeric = [c for c in numeric if df[c].notna().mean() >= min_coverage]

    categorical = [c for c in CATEGORICAL if c in df.columns and c not in blocked_set]
    return sorted(set(numeric)), categorical


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=10,
                                 sparse_output=False)),
    ])
    transformers = []
    if numeric:
        transformers.append(("num", numeric_pipe, numeric))
    if categorical:
        transformers.append(("cat", categorical_pipe, categorical))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def prepare(
    df: pd.DataFrame,
    target: TargetSpec,
    blocked: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Return (X, y, numeric_cols, categorical_cols) restricted to labelled rows."""
    frame = add_domain_summaries(add_milestone_features(df))
    numeric, categorical = select_features(frame, target, blocked)

    if target.kind == "survival":
        mask = frame[target.event_column].notna() & frame[target.duration_column].notna()
    else:
        mask = frame[target.column].notna()

    frame = frame.loc[mask]
    X = frame[numeric + categorical].copy()
    for col in numeric:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
    for col in categorical:
        X[col] = X[col].astype("string").fillna("unknown")

    y = frame[target.column]
    if target.kind == "binary":
        y = y.astype(bool).astype(int)
    elif target.kind == "count":
        y = pd.to_numeric(y, errors="coerce").astype(int)

    return X, y, numeric, categorical


def pretty_name(column: str) -> str:
    """Human-readable label for reports and the clinician UI."""
    mapping = {
        "child.age_months": "Age (months)",
        "summary.overall_severity": "Overall severity",
        "summary.gross_motor": "Gross motor (mean)",
        "summary.fine_motor": "Fine motor (mean)",
        "summary.sensory": "Sensory (mean)",
        "summary.n_diagnoses": "Number of diagnoses",
        "summary.delay_index": "Milestone delay index",
    }
    if column in mapping:
        return mapping[column]
    # OneHotEncoder folds rare categories into a bucket with this internal name.
    column = column.replace("infrequent_sklearn", "other (rare)")
    leaf = column.split(".")[-1].replace("_", " ")
    if column.startswith("delay."):
        return f"Delay: {leaf} (vs age)"
    if column.startswith("dx."):
        return f"Dx: {leaf.title()}"
    if column.startswith("flag."):
        return f"Flag: {leaf.title()}"
    if column.startswith("adl."):
        return f"ADL: {leaf.title()}"
    if column.startswith("perf."):
        domain = column.split(".")[1].replace("_", " ")
        return f"{domain.title()}: {leaf}"
    if column.endswith("_missing") or "missingindicator" in column.lower():
        return f"{leaf.title()} (not recorded)"
    return leaf.title()
