"""Tests for the parts that would fail silently.

The priority here is not coverage percentage. It is the failures that would
produce a plausible-looking wrong answer: a normalizer that maps "independent"
onto "dependent", a default-vector detector that misses a stub cluster, or a
feature builder that lets the label into the features.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from otsupport import features, quality, schema, targets as targets_mod  # noqa: E402
from otsupport.adapter import Adapter  # noqa: E402
from otsupport.normalizers import norm_date, norm_dependence, norm_dx_cluster, norm_yesno  # noqa: E402


# ---------------------------------------------------------------------------
# Normalizers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("Independent", 0), ("independent", 0), ("Achieved", 0),
    ("Dependent", 2), ("dependent", 2), ("Depedent", 2), ("depedent", 2),
    ("dependent on caregiver", 2), ("Dependent on caregiver", 2),
    ("on diapers", 2), ("Still on diapers", 2), ("On diaper", 2),
    ("with assistance", 1), ("minimal support", 1), ("partial", 1),
    ("", None), (None, None), (np.nan, None),
])
def test_dependence_normalizer(text, expected):
    assert norm_dependence(text) == expected


def test_independent_is_not_read_as_dependent():
    """'independent' contains 'dependent' as a substring - the classic trap."""
    assert norm_dependence("Independent") == 0
    assert norm_dependence("fully independent") == 0
    assert norm_dependence("Dependent") == 2


@pytest.mark.parametrize("text,code", [
    ("C.P", "cerebral_palsy"), ("CP", "cerebral_palsy"),
    ("Cerebral palsy", "cerebral_palsy"), ("cerebral palsy", "cerebral_palsy"),
    ("Celebral palsy", "cerebral_palsy"),           # common misspelling
    ("Hemiplagia", "cerebral_palsy"),               # misspelling
    ("ASD", "autism_spectrum"), ("Autism", "autism_spectrum"),
    ("Delayed milestones", "developmental_delay"),
    ("DMS", "developmental_delay"), ("D.M.S", "developmental_delay"),
    ("Down syndrome", "down_syndrome"), ("ADHD", "adhd"),
])
def test_dx_clustering(text, code):
    assert code in norm_dx_cluster(text)


def test_dx_multilabel():
    assert set(norm_dx_cluster("ASD/ADHD")) == {"autism_spectrum", "adhd"}


def test_bells_palsy_is_not_cerebral_palsy():
    """A different condition that shares a word. Must not be swept into CP."""
    assert "cerebral_palsy" not in norm_dx_cluster("BELL'S PALSY")


def test_date_rejects_implausible_values():
    assert norm_date("2028-06-06") is None      # future
    assert norm_date("1802-01-01") is None      # far past
    assert norm_date("") is None
    assert norm_date("2024-03-15") is not None


def test_yesno():
    assert norm_yesno("Yes") is True
    assert norm_yesno("no") is False
    assert norm_yesno("maybe") is None


# ---------------------------------------------------------------------------
# Quality gate
# ---------------------------------------------------------------------------

def _synthetic_frame(n_real: int = 60, n_stub: int = 40) -> pd.DataFrame:
    """Real assessments plus a block of identical form-default rows."""
    rng = np.random.default_rng(7)
    cols = [f"raw.{c}" for c in schema.all_performance_columns()]
    default_row = {c: "Average" for c in cols}

    real = pd.DataFrame([
        {c: rng.choice(["Good", "Average", "Poor"]) for c in cols}
        for _ in range(n_real)
    ])
    stubs = pd.DataFrame([default_row] * n_stub)
    frame = pd.concat([real, stubs], ignore_index=True)
    for canonical in schema.all_performance_columns():
        frame[canonical] = rng.random(len(frame))
    return frame


def test_default_vector_detected():
    frame = _synthetic_frame(n_real=60, n_stub=40)
    score, is_default, modal = detect = quality.detect_default_vector(frame)
    # The 40 identical rows must be flagged; random rows must mostly not be.
    assert is_default.sum() >= 40
    assert is_default.sum() < 60
    assert all(v == "Average" for v in modal.values())


def test_default_vector_uses_raw_columns_when_present():
    """Severity mapping is many-to-one, so detection must use source values."""
    frame = _synthetic_frame()
    _, is_default_raw, _ = quality.detect_default_vector(frame)
    severity_only = frame[[c for c in frame.columns if not c.startswith("raw.")]]
    _, is_default_sev, _ = quality.detect_default_vector(severity_only)
    # Random severities should not collide into a default vector.
    assert is_default_raw.sum() > is_default_sev.sum()


def test_gate_fails_on_large_stub_cluster():
    frame = _synthetic_frame(n_real=50, n_stub=50)
    _, report = quality.run_gate(frame, "synthetic")
    assert not report.ok()
    assert any(c.id == "default_vector" and c.level == "fail" for c in report.checks)


def test_analysis_frame_excludes_quarantined():
    frame = _synthetic_frame(n_real=60, n_stub=40)
    annotated, _ = quality.run_gate(frame, "synthetic")
    analysis = quality.analysis_frame(annotated)
    assert len(analysis) < len(annotated)
    assert not analysis["qa.is_default_vector"].any()


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

def test_adapter_loads_and_declares_pii():
    adapter = Adapter.load("furaha_v1")
    assert adapter.site == "furaha"
    assert "ChildsName_First" in adapter.pii_columns
    assert len(adapter.fields) > 30


def test_adapter_maps_severity_direction():
    """Higher must always mean more impaired, or coefficients invert."""
    adapter = Adapter.load("furaha_v1")
    sitting = next(f for f in adapter.fields if f.to == "perf.gross_motor.sitting")
    assert sitting.values["Independent"] == 0.0
    assert sitting.values["Not Sitting"] == 1.0


def test_adapter_reports_missing_columns():
    adapter = Adapter.load("furaha_v1")
    problems = adapter.validate_against(pd.DataFrame({"nothing": [1]}))
    assert problems
    assert any("id column" in p for p in problems)


# ---------------------------------------------------------------------------
# Targets and features
# ---------------------------------------------------------------------------

def test_derive_targets_counts_dependence():
    frame = pd.DataFrame({
        "adl.feeding":   [2, 0, 2, np.nan],
        "adl.dressing":  [2, 0, 1, np.nan],
        "adl.toileting": [2, 2, 2, np.nan],
    })
    out = targets_mod.derive_targets(frame)
    assert out["outcome.adl_support_level"].tolist()[:3] == [3.0, 1.0, 2.0]
    assert bool(out["outcome.adl_high_support"].iloc[0]) is True
    assert bool(out["outcome.adl_high_support"].iloc[1]) is False
    assert pd.isna(out["outcome.adl_high_support"].iloc[3])


def test_features_exclude_the_target():
    spec = targets_mod.get("referral")
    frame = pd.DataFrame({
        "perf.gross_motor.sitting": [0.0, 0.5, 1.0, 0.5],
        "outcome.referral": [True, False, True, False],
        "child.id": list("abcd"),
    })
    numeric, categorical = features.select_features(frame, spec)
    assert "outcome.referral" not in numeric + categorical
    assert "child.id" not in numeric + categorical


def test_survival_features_exclude_attendance_columns():
    """These are definitionally the label; letting them through inflates c-index."""
    spec = targets_mod.get("disengagement")
    frame = pd.DataFrame({
        "perf.gross_motor.sitting": [0.0, 1.0],
        "outcome.days_since_last_visit": [10, 400],
        "outcome.total_sessions": [3, 20],
        "outcome.days_in_care": [30, 500],
        "outcome.disengaged": [False, True],
    })
    numeric, categorical = features.select_features(frame, spec)
    for blocked in spec.leakage_blocklist:
        assert blocked not in numeric + categorical


def test_adl_target_does_not_use_adl_features():
    spec = targets_mod.get("adl_high_support")
    frame = pd.DataFrame({
        "adl.feeding": [2, 0],
        "perf.gross_motor.sitting": [1.0, 0.0],
        "outcome.adl_high_support": [True, False],
    })
    numeric, categorical = features.select_features(frame, spec)
    assert "adl.feeding" not in numeric


def test_domain_summaries_added():
    frame = pd.DataFrame({schema.perf_col("gross_motor", i): [0.5]
                          for i in schema.GROSS_MOTOR})
    out = features.add_domain_summaries(frame)
    assert out["summary.gross_motor"].iloc[0] == pytest.approx(0.5)
