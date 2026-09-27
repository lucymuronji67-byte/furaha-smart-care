"""Modelling targets.

Declared centrally so a new dataset inherits the same clinical questions, and
so the honest framing of each one travels with it. Note what is deliberately
absent: "does this child need OT?". Every child in an OT clinic dataset was
already referred to OT, so that label has no negative class and no meaning.
"""
from __future__ import annotations

import pandas as pd

from .schema import TargetSpec

CORE_ADL = ["adl.feeding", "adl.dressing", "adl.toileting"]

TARGETS: dict[str, TargetSpec] = {
    "adl_support_level": TargetSpec(
        name="adl_support_level",
        column="outcome.adl_support_level",
        kind="count",
        description=(
            "Number of core ADL domains (feeding, dressing, toileting) in which "
            "the child is fully dependent, 0-3. A completion model: ADL status is "
            "unrecorded for most children, so this fills the gap from the motor, "
            "sensory and diagnostic profile."
        ),
        min_rows=100,
    ),
    "adl_high_support": TargetSpec(
        name="adl_high_support",
        column="outcome.adl_high_support",
        kind="binary",
        description=(
            "Child is fully dependent across all recorded core ADL domains. "
            "Concurrent estimation, not prognosis: the ADL note and the clinical "
            "items are recorded at the same visit by the same assessor."
        ),
        positive_label="high support need",
        min_rows=100,
        min_positive=30,
    ),
    "referral": TargetSpec(
        name="referral",
        column="outcome.referral",
        kind="binary",
        description=(
            "Therapist recommended referral on to a further service. Supports "
            "consistency of triage decisions across assessors; it does not "
            "replace the decision."
        ),
        positive_label="referral recommended",
        min_rows=150,
        min_positive=40,
    ),
    "disengagement": TargetSpec(
        name="disengagement",
        column="outcome.disengaged",
        kind="survival",
        description=(
            "Time in care before disengaging (>90 days without contact). The only "
            "genuinely prospective target here, and the highest operational value: "
            "most children with an attendance record stop attending."
        ),
        duration_column="outcome.days_in_care",
        event_column="outcome.disengaged",
        # These are definitionally the label. Excluding them by name as well as
        # by the correlation scan, because the scan can miss a censored variant.
        leakage_blocklist=[
            "outcome.days_since_last_visit",
            "outcome.days_in_care",
            "outcome.total_sessions",
            "outcome.has_attendance",
            "outcome.disengaged",
        ],
        min_rows=80,
        min_positive=25,
    ),
}


def derive_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Compute target columns that are composed from canonical fields."""
    df = df.copy()
    present = [c for c in CORE_ADL if c in df.columns]
    if present:
        recorded = df[present].notna().sum(axis=1)
        dependent = (df[present] == 2).sum(axis=1)

        # Support level is only meaningful when every core domain was assessed.
        level = dependent.where(recorded == len(present))
        df["outcome.adl_support_level"] = level

        # The binary variant tolerates partial records: "dependent in every
        # domain that was actually assessed", requiring at least one.
        independent_any = (df[present] == 0).sum(axis=1)
        high = (dependent == recorded) & (recorded >= 1) & (independent_any == 0)
        df["outcome.adl_high_support"] = high.where(recorded >= 1)
    return df


def get(name: str) -> TargetSpec:
    if name not in TARGETS:
        raise KeyError(f"unknown target '{name}'. available: {sorted(TARGETS)}")
    return TARGETS[name]


def available() -> list[str]:
    return list(TARGETS)
