"""Quality gate.

Every check here is dataset-agnostic. The gate runs before any training and can
refuse to train, because the most expensive failure mode in this domain is a
model that scores well on an artifact of data entry.

The default-vector check earns its place: in the Furaha export, 38% of rows sit
at the form default on every clinical item. Those rows are data-migration stubs,
not children with typical profiles, and they carry an almost constant label. A
model trained on them learns to detect backfill, not clinical need. Any
form-entered clinical dataset can have this problem.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from . import schema
from .schema import TargetSpec

Level = Literal["pass", "warn", "fail"]


@dataclass
class Check:
    id: str
    level: Level
    message: str
    detail: dict = field(default_factory=dict)


@dataclass
class QualityReport:
    source: str
    n_rows: int
    checks: list[Check] = field(default_factory=list)

    def add(self, check: Check) -> None:
        self.checks.append(check)

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if c.level == "fail"]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if c.level == "warn"]

    def ok(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "n_rows": self.n_rows,
            "passed": self.ok(),
            "n_failures": len(self.failures),
            "n_warnings": len(self.warnings),
            "checks": [asdict(c) for c in self.checks],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")

    def render(self) -> str:
        icons = {"pass": "[ok]  ", "warn": "[warn]", "fail": "[FAIL]"}
        lines = [f"Quality gate - {self.source} ({self.n_rows} rows)", "=" * 64]
        for c in self.checks:
            lines.append(f"{icons[c.level]} {c.id:24s} {c.message}")
        lines.append("=" * 64)
        lines.append(
            f"{'PASSED' if self.ok() else 'BLOCKED'} - "
            f"{len(self.failures)} failure(s), {len(self.warnings)} warning(s)"
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Default-vector detection
# ---------------------------------------------------------------------------

def detect_default_vector(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    tolerance: int = 0,
) -> tuple[pd.Series, pd.Series, dict]:
    """Identify rows that sit at the modal value of every clinical item.

    Returns (customisation_score, is_default_vector, modal_vector).
    `tolerance` allows rows differing on up to N items to still count as stubs;
    the default of 0 is the strict, defensible reading.
    """
    if columns is None:
        # Prefer the un-mapped source categories. A form default is a property
        # of the data-entry screen, not of the severity scale it maps onto, and
        # severity mapping is many-to-one.
        raw_cols = [c for c in df.columns if c.startswith("raw.perf.")]
        columns = raw_cols or schema.all_performance_columns()
    cols = [c for c in columns if c in df.columns]
    if not cols:
        empty = pd.Series(np.nan, index=df.index)
        return empty, pd.Series(False, index=df.index), {}

    modal = {}
    for c in cols:
        mode = df[c].mode(dropna=True)
        modal[c] = mode.iloc[0] if len(mode) else None

    matches = pd.DataFrame(
        {c: df[c].eq(modal[c]) for c in cols}, index=df.index
    )
    n_default = matches.sum(axis=1)
    score = len(cols) - n_default          # higher = more individualised
    is_default = n_default >= (len(cols) - tolerance)
    return score, is_default, modal


def check_default_vector(df: pd.DataFrame, report: QualityReport) -> pd.DataFrame:
    score, is_default, modal = detect_default_vector(df)
    df = df.copy()
    df["qa.customisation_score"] = score
    df["qa.is_default_vector"] = is_default

    share = float(is_default.mean()) if len(df) else 0.0
    detail = {
        "n_default_rows": int(is_default.sum()),
        "share": round(share, 4),
        "modal_vector": {k.split(".")[-1]: v for k, v in modal.items()},
    }
    if share >= 0.25:
        level, msg = "fail", (
            f"{is_default.sum()} rows ({share:.1%}) sit at the form default on every "
            f"clinical item - quarantined from training"
        )
    elif share >= 0.05:
        level, msg = "warn", f"{is_default.sum()} rows ({share:.1%}) look like form defaults"
    else:
        level, msg = "pass", f"no material default-vector cluster ({share:.1%})"
    report.add(Check("default_vector", level, msg, detail))
    return df


# ---------------------------------------------------------------------------
# Completeness, sanity, balance, leakage
# ---------------------------------------------------------------------------

def check_completeness(df: pd.DataFrame, report: QualityReport) -> pd.DataFrame:
    df = df.copy()
    perf = [c for c in schema.all_performance_columns() if c in df.columns]
    df["qa.performance_completeness"] = df[perf].notna().mean(axis=1) if perf else np.nan

    blocks = {
        "performance": perf,
        "adl": [c for c in schema.all_adl_columns() if c in df.columns],
        "diagnosis": [c for c in schema.all_dx_columns() if c in df.columns],
    }
    detail = {}
    for name, cols in blocks.items():
        if not cols:
            continue
        detail[name] = round(float(df[cols].notna().mean().mean()), 4)

    perf_fill = detail.get("performance", 0.0)
    if perf_fill < 0.5:
        level, msg = "fail", f"performance block only {perf_fill:.0%} complete"
    elif perf_fill < 0.8:
        level, msg = "warn", f"performance block {perf_fill:.0%} complete"
    else:
        level, msg = "pass", f"performance block {perf_fill:.0%} complete"
    report.add(Check("completeness", level, msg, detail))
    return df


def check_date_sanity(df: pd.DataFrame, report: QualityReport) -> None:
    issues = {}
    if "child.age_months" in df.columns:
        age = pd.to_numeric(df["child.age_months"], errors="coerce")
        issues["age_missing"] = int(age.isna().sum())
        issues["age_median_months"] = round(float(age.median()), 1) if age.notna().any() else None
        issues["age_over_18y"] = int((age > 216).sum())
    n_missing = issues.get("age_missing", 0)
    share = n_missing / max(len(df), 1)
    if share > 0.5:
        level, msg = "fail", f"age underivable for {share:.0%} of rows"
    elif share > 0.1:
        level, msg = "warn", f"age underivable for {n_missing} rows ({share:.0%}) - bad or missing dates"
    else:
        level, msg = "pass", "dates within plausible range"
    report.add(Check("date_sanity", level, msg, issues))


def check_target(df: pd.DataFrame, target: TargetSpec, report: QualityReport) -> None:
    if target.column not in df.columns:
        report.add(Check(f"target:{target.name}", "fail",
                         f"target column '{target.column}' absent"))
        return

    values = df[target.column].dropna()
    detail: dict = {"n_labelled": int(len(values))}

    if target.kind in {"binary", "survival"}:
        as_bool = values.astype(bool)
        n_pos, n_neg = int(as_bool.sum()), int((~as_bool).sum())
        detail.update({"n_positive": n_pos, "n_negative": n_neg,
                       "positive_rate": round(n_pos / max(len(as_bool), 1), 4)})
        minority = min(n_pos, n_neg)
        if len(values) < target.min_rows:
            level, msg = "fail", f"only {len(values)} labelled rows (need {target.min_rows})"
        elif minority < target.min_positive:
            level, msg = "fail", f"minority class has {minority} rows (need {target.min_positive})"
        elif minority / max(len(as_bool), 1) < 0.10:
            level, msg = "warn", f"severe imbalance: {minority}/{len(as_bool)} minority"
        else:
            level, msg = "pass", f"{len(values)} labelled, {n_pos} positive ({n_pos/len(as_bool):.0%})"
    else:
        detail.update({"mean": round(float(values.mean()), 3),
                       "distribution": {str(k): int(v) for k, v in
                                        values.value_counts().sort_index().items()}})
        if len(values) < target.min_rows:
            level, msg = "fail", f"only {len(values)} labelled rows (need {target.min_rows})"
        else:
            level, msg = "pass", f"{len(values)} labelled rows"

    report.add(Check(f"target:{target.name}", level, msg, detail))


def check_leakage(
    df: pd.DataFrame,
    target: TargetSpec,
    feature_columns: list[str],
    report: QualityReport,
    threshold: float = 0.95,
) -> list[str]:
    """Flag features almost perfectly determined by the target.

    Catches the circular-feature mistake generically: any column whose absolute
    correlation with the label exceeds `threshold` is almost certainly derived
    from it rather than predictive of it.
    """
    if target.column not in df.columns:
        return []

    y = df[target.column]
    if y.dtype == bool or set(pd.unique(y.dropna())) <= {0, 1, True, False}:
        y = y.astype(float)
    else:
        y = pd.to_numeric(y, errors="coerce")

    suspects: list[str] = []
    detail: dict[str, float] = {}
    for col in feature_columns:
        if col not in df.columns:
            continue
        x = pd.to_numeric(df[col], errors="coerce")
        joint = pd.concat([x, y], axis=1).dropna()
        if len(joint) < 30 or joint.iloc[:, 0].nunique() < 2:
            continue
        corr = abs(float(joint.corr().iloc[0, 1]))
        if not np.isnan(corr) and corr >= threshold:
            suspects.append(col)
            detail[col] = round(corr, 4)

    blocked = sorted(set(suspects) | set(target.leakage_blocklist))
    if suspects:
        report.add(Check(f"leakage:{target.name}", "warn",
                         f"{len(suspects)} feature(s) near-perfectly correlated with target - excluded",
                         detail))
    else:
        report.add(Check(f"leakage:{target.name}", "pass",
                         "no definitional leakage detected",
                         {"blocklisted": target.leakage_blocklist}))
    return blocked


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_gate(
    df: pd.DataFrame,
    source: str,
    targets: list[TargetSpec] | None = None,
) -> tuple[pd.DataFrame, QualityReport]:
    report = QualityReport(source=source, n_rows=len(df))
    df = check_default_vector(df, report)
    df = check_completeness(df, report)
    check_date_sanity(df, report)
    for target in targets or []:
        check_target(df, target, report)
    return df, report


def analysis_frame(df: pd.DataFrame, drop_defaults: bool = True) -> pd.DataFrame:
    """The rows the gate considers safe to model on."""
    if drop_defaults and "qa.is_default_vector" in df.columns:
        return df.loc[~df["qa.is_default_vector"].fillna(False)].copy()
    return df.copy()
