"""Canonical clinical schema.

The contract between adapters and everything downstream. Source datasets differ;
this does not. Severity is always encoded 0.0 (typical) -> 1.0 (most impaired) so
that model coefficients read in a single, clinically obvious direction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# --------------------------------------------------------------------------
# Performance items, grouped by occupational performance domain.
# Adapters may populate any subset; the feature builder tolerates absences.
# --------------------------------------------------------------------------

GROSS_MOTOR = [
    "head_control", "trunk_stability", "rolling_over",
    "sitting", "crawling", "standing", "walking",
]

FINE_MOTOR = [
    "eye_tracking", "eye_hand_coordination", "bilateral_hand_use",
    "grasp", "manipulation", "release", "muscle_tone",
]

SENSORY = ["auditory", "vestibular", "visual", "tactile"]

PERFORMANCE_DOMAINS = {
    "gross_motor": GROSS_MOTOR,
    "fine_motor": FINE_MOTOR,
    "sensory": SENSORY,
}

# Age in months by which a typically-developing child achieves each milestone.
# Used to express severity relative to age: not walking at 4 months is normal,
# not walking at 4 years is not, and raw severity cannot tell the two apart.
# Items with no entry (muscle tone, every sensory channel) are not milestones -
# they are age-independent and deliberately excluded.
MILESTONE_NORMS: dict[str, float] = {
    "head_control": 3,
    "trunk_stability": 6,
    "rolling_over": 5,
    "sitting": 8,
    "crawling": 9,
    "standing": 11,
    "walking": 13,
    "eye_tracking": 3,
    "eye_hand_coordination": 6,
    "bilateral_hand_use": 6,
    "grasp": 6,
    "manipulation": 10,
    "release": 12,
}

# Activities of daily living. Ordinal dependence, 0 independent -> 2 dependent.
ADL_DOMAINS = [
    "feeding", "dressing", "toileting", "hygiene",
    "communication", "play_leisure", "school",
]

DEPENDENCE_LEVELS = {0: "independent", 1: "partial", 2: "dependent"}

# Canonical diagnosis vocabulary. Deliberately coarse: these are the clusters
# that carry different OT implications, not a full ICD mapping.
DX_CODES = [
    "cerebral_palsy", "autism_spectrum", "developmental_delay",
    "down_syndrome", "ADHD", "hydrocephalus", "microcephalus",
    "speech_language", "neuromuscular", "spina_bifida", "other",
]

# Comorbid problem flags carried as booleans.
PROBLEM_FLAGS = [
    "hearing", "speaking", "physical", "psychological", "skin", "allergy",
]


def perf_col(domain: str, item: str) -> str:
    return f"perf.{domain}.{item}"


def adl_col(domain: str) -> str:
    return f"adl.{domain}"


def dx_col(code: str) -> str:
    return f"dx.{code}"


def flag_col(name: str) -> str:
    return f"flag.{name}"


def all_performance_columns() -> list[str]:
    return [perf_col(d, i) for d, items in PERFORMANCE_DOMAINS.items() for i in items]


def all_adl_columns() -> list[str]:
    return [adl_col(d) for d in ADL_DOMAINS]


def all_dx_columns() -> list[str]:
    return [dx_col(c) for c in DX_CODES]


def all_flag_columns() -> list[str]:
    return [flag_col(f) for f in PROBLEM_FLAGS]


# Child-level descriptors
CHILD_COLUMNS = [
    "child.id", "child.site", "child.age_months", "child.sex",
    "child.assessed_on", "child.admitted_on", "child.guardian_relationship",
    "child.delivery_mode", "child.payment_status",
]

# Outcomes / labels
OUTCOME_COLUMNS = [
    "outcome.referral",              # bool  - referred on to another service
    "outcome.total_sessions",        # int   - therapy dose delivered
    "outcome.days_in_care",          # int   - first visit -> last visit
    "outcome.days_since_last_visit", # int   - as at export date
    "outcome.disengaged",            # bool  - event indicator for survival
    "outcome.has_attendance",        # bool  - attendance record exists at all
]

# Quality-assurance columns written by the quality gate, never by an adapter.
QA_COLUMNS = [
    "qa.customisation_score",   # count of performance items differing from modal vector
    "qa.is_default_vector",     # True when every item sits at its modal value
    "qa.performance_completeness",
    "qa.source",
]


@dataclass
class TargetSpec:
    """Declares a modelling target independently of any dataset."""

    name: str
    column: str
    kind: Literal["binary", "ordinal", "count", "survival"]
    description: str = ""
    positive_label: str = "positive"
    # Columns that must never enter the feature matrix for this target because
    # they are definitionally derived from it.
    leakage_blocklist: list[str] = field(default_factory=list)
    # For survival targets
    duration_column: str | None = None
    event_column: str | None = None
    min_rows: int = 80
    min_positive: int = 20


def canonical_columns() -> list[str]:
    return (
        CHILD_COLUMNS
        + all_performance_columns()
        + all_adl_columns()
        + all_dx_columns()
        + all_flag_columns()
        + OUTCOME_COLUMNS
        + QA_COLUMNS
    )
