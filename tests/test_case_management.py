"""Tests for auditable clinical case-management workflows."""
from __future__ import annotations

import pytest

from app import live
from app import case_management as cases


@pytest.fixture()
def store(tmp_path):
    path = tmp_path / "cases.sqlite3"
    live.init_db(path)
    cases.init_db(path)
    child = live.register_child(display_ref="CASE-1", path=path)
    return path, child


def test_referral_lifecycle_is_scoped_and_audited(store):
    path, child = store
    referral_id = cases.create_referral(
        child, "School therapist", "school", "Needs functional assessment",
        "2026-12-01", "admin", priority="soon", due_on="2026-12-15",
        assigned_to="therapist-a", path=path,
    )
    assert cases.update_referral(
        referral_id, "accepted", "admin", "Accepted for intake", path=path
    )
    rows = cases.list_referrals(child, path=path)
    assert len(rows) == 1
    assert rows[0]["status"] == "accepted"
    assert rows[0]["assigned_to"] == "therapist-a"
    assert any(r["action"] == "case_referral.create"
               for r in live.recent_audit(path=path))
    assert any(r["action"] == "case_referral.update"
               for r in live.recent_audit(path=path))


def test_referral_rejects_invalid_dates_and_status(store):
    path, child = store
    with pytest.raises(ValueError, match="earlier"):
        cases.create_referral(
            child, "Parent", "family", "Referral", "2026-12-10",
            "admin", due_on="2026-12-01", path=path,
        )
    with pytest.raises(ValueError, match="priority"):
        cases.create_referral(
            child, "Parent", "family", "Referral", "2026-12-01",
            "admin", priority="emergency", path=path,
        )
    with pytest.raises(ValueError, match="status"):
        cases.update_referral(1, "unknown", "admin", path=path)


def test_team_assignments_can_be_ended_and_history_retained(store):
    path, child = store
    member_id = cases.assign_team_member(
        child, "therapist-a", "primary therapist", "2026-12-01",
        "admin", ends_on="2027-01-01", path=path,
    )
    assert len(cases.list_team(child, path=path)) == 1
    assert cases.end_team_assignment(member_id, "2026-12-20", "admin", path=path)
    assert cases.list_team(child, path=path) == []
    assert len(cases.list_team(child, active_only=False, path=path)) == 1


def test_consent_decisions_are_append_only(store):
    path, child = store
    first = cases.record_consent(
        child, "information_sharing", "granted", "guardian-a", "admin",
        "2026-12-01", expires_on="2027-01-01", scope_note="School team only",
        path=path,
    )
    second = cases.record_consent(
        child, "information_sharing", "withdrawn", "guardian-a", "admin",
        "2026-12-15", path=path,
    )
    history = cases.consent_history(child, "information_sharing", path=path)
    assert [row["id"] for row in history] == [first, second]
    assert [row["decision"] for row in history] == ["granted", "withdrawn"]


def test_reviews_and_incidents_feed_case_summary(store):
    path, child = store
    cases.record_case_review(
        child, "quarterly", "2026-12-01", "therapist-a",
        "Reviewed current goals", "admin", actions="Continue programme",
        next_review_on="2026-12-20", path=path,
    )
    incident_id = cases.report_incident(
        child, "fall", "2026-12-02", "2026-12-02", "therapist-a",
        "moderate", "Assessed and notified guardian",
        follow_up="Review environmental risks", path=path,
    )
    summary = cases.case_summary(child, as_of="2026-12-21", path=path)
    assert summary["reviews_due"] == 1
    assert summary["open_incidents"] == 1
    assert len(cases.list_case_reviews(child, path=path)) == 1
    assert cases.update_incident(
        incident_id, "closed", "admin", closed_on="2026-12-10", path=path
    )
    assert cases.list_incidents(child, status="closed", path=path)[0]["closed_by"] == "admin"
    assert cases.case_summary(child, as_of="2026-12-21", path=path)["open_incidents"] == 0


def test_all_case_records_reject_unknown_child(store):
    path, _ = store
    with pytest.raises(ValueError, match="does not exist"):
        cases.create_referral(
            "missing", "Parent", "family", "Reason", "2026-12-01",
            "admin", path=path,
        )
    with pytest.raises(ValueError, match="does not exist"):
        cases.case_summary("missing", path=path)
