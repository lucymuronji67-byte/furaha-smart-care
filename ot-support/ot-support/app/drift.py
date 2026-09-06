"""Drift and field performance.

A model fitted once on a frozen export starts decaying the moment the clinic
changes. This module answers three questions the training report cannot:

  1. Does the population still look like the training cohort?
  2. Do therapists still agree with the predictions?
  3. When an outcome is finally observed, was the prediction right?

None of these can be computed from cross-validation. They need the field data
the feedback loop collects, so early on they will say "not enough evidence yet" -
which is the honest answer, and better than a number computed from four rows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from app import live

# Below this, any statistic is noise. Saying so is more useful than a number.
MIN_FOR_SIGNAL = 20
# Population shift large enough to be worth a human look, in standard deviations.
SHIFT_WARN = 0.5
SHIFT_ALERT = 1.0
# Agreement below this suggests the model and the clinic have diverged.
AGREEMENT_WARN = 0.70


@dataclass
class DriftFinding:
    id: str
    level: str            # ok | watch | alert | insufficient
    message: str
    detail: dict = field(default_factory=dict)


def population_shift(training: pd.DataFrame, live_frame: pd.DataFrame,
                     columns: list[str] | None = None) -> list[DriftFinding]:
    """Standardised mean difference per feature, training versus live.

    SMD rather than a KS test: it is interpretable without a p-value, it does not
    become "significant" merely because n grew, and a therapist can read
    "0.6 standard deviations older" without a statistics course.
    """
    if live_frame is None or not len(live_frame):
        return [DriftFinding("population", "insufficient",
                             "No live records yet - nothing to compare.")]

    candidates = columns or [
        c for c in training.columns
        if c.startswith(("perf.", "summary.", "adl.")) or c == "child.age_months"
    ]

    findings: list[DriftFinding] = []
    shifts: dict[str, float] = {}
    for column in candidates:
        if column not in live_frame.columns:
            continue
        base = pd.to_numeric(training[column], errors="coerce").dropna()
        current = pd.to_numeric(live_frame[column], errors="coerce").dropna()
        if len(base) < 30 or len(current) < 5:
            continue
        pooled = np.sqrt((base.var(ddof=1) + current.var(ddof=1)) / 2)
        if not np.isfinite(pooled) or pooled == 0:
            continue
        shifts[column] = float((current.mean() - base.mean()) / pooled)

    if not shifts:
        return [DriftFinding("population", "insufficient",
                             f"Only {len(live_frame)} live record(s) - too few to compare.",
                             {"n_live": len(live_frame)})]

    worst = sorted(shifts.items(), key=lambda kv: -abs(kv[1]))[:8]
    biggest = abs(worst[0][1])
    if len(live_frame) < MIN_FOR_SIGNAL:
        level = "insufficient"
        message = (f"{len(live_frame)} live records - below the {MIN_FOR_SIGNAL} "
                   f"needed before a shift means anything.")
    elif biggest >= SHIFT_ALERT:
        level = "alert"
        message = (f"{worst[0][0]} has moved {worst[0][1]:+.2f} SD from the training "
                   f"cohort - refit before trusting predictions on new children.")
    elif biggest >= SHIFT_WARN:
        level = "watch"
        message = f"{worst[0][0]} has moved {worst[0][1]:+.2f} SD from training."
    else:
        level = "ok"
        message = "Live population resembles the training cohort."

    findings.append(DriftFinding(
        "population", level, message,
        {"n_live": len(live_frame), "n_training": len(training),
         "shifts": [{"feature": k, "smd": round(v, 3)} for k, v in worst]}))
    return findings


def agreement_findings(summary: list[dict[str, Any]] | None = None
                       ) -> list[DriftFinding]:
    """Do clinicians still agree with the model?

    A falling agreement rate is the earliest available warning that something has
    changed - it arrives long before an outcome does.
    """
    summary = summary if summary is not None else live.agreement_summary()
    if not summary:
        return [DriftFinding(
            "agreement", "insufficient",
            "No prediction feedback recorded yet. Until therapists mark predictions "
            "agree/disagree, field performance is unmeasurable.")]

    findings: list[DriftFinding] = []
    for row in summary:
        n = int(row["n"] or 0)
        agreed = int(row["agreed"] or 0)
        rate = agreed / n if n else 0.0
        if n < MIN_FOR_SIGNAL:
            level = "insufficient"
            message = f"{n} rating(s) - need {MIN_FOR_SIGNAL} before this means anything."
        elif rate < AGREEMENT_WARN:
            level = "alert"
            message = (f"Therapists agree with only {rate:.0%} of predictions. "
                       f"Review the model or the threshold.")
        else:
            level = "ok"
            message = f"Therapists agree with {rate:.0%} of predictions."
        findings.append(DriftFinding(
            f"agreement:{row['target']}", level, message,
            {"target": row["target"], "n": n, "agreed": agreed,
             "disagreed": int(row["disagreed"] or 0), "rate": round(rate, 3),
             "first_seen": row["first_seen"], "last_seen": row["last_seen"]}))
    return findings


def outcome_findings(outcomes: list[dict[str, Any]] | None = None
                     ) -> list[DriftFinding]:
    """Observed outcomes against what was predicted, once any exist."""
    outcomes = outcomes if outcomes is not None else live.all_outcomes()
    if not outcomes:
        return [DriftFinding(
            "outcomes", "insufficient",
            "No observed outcomes recorded yet. Field accuracy cannot be computed "
            "from cross-validation - it needs outcomes captured as they happen.")]

    by_target: dict[str, int] = {}
    for row in outcomes:
        by_target[row["target"]] = by_target.get(row["target"], 0) + 1
    return [DriftFinding(
        "outcomes",
        "ok" if max(by_target.values()) >= MIN_FOR_SIGNAL else "insufficient",
        f"{len(outcomes)} outcome(s) recorded across {len(by_target)} target(s).",
        {"counts": by_target})]


def report(training: pd.DataFrame | None = None,
           live_frame: pd.DataFrame | None = None) -> dict[str, Any]:
    findings: list[DriftFinding] = []
    if training is not None:
        findings += population_shift(training, live_frame)
    findings += agreement_findings()
    findings += outcome_findings()

    worst = "ok"
    for finding in findings:
        if finding.level == "alert":
            worst = "alert"
            break
        if finding.level == "watch" and worst == "ok":
            worst = "watch"
    return {
        "status": worst,
        "findings": [f.__dict__ for f in findings],
        "min_for_signal": MIN_FOR_SIGNAL,
    }
