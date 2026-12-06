"""Tests for safeguarding concern and response-plan workflows."""
import pytest

from app import live
from app import safeguarding as sg


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "safeguarding.sqlite3"
    live.init_db(path)
    sg.init_db(path)
    child = live.register_child(display_ref="SG-CHILD-1", path=path)
    return path, child


def report(path, child, risk="high"):
    return sg.report_concern(
        child, "environmental_safety", "A safety concern was reported for review.",
        risk, "staff-a", "Immediate local procedure followed", path=path,
    )


def test_report_assign_review_and_audit_history(store):
    path, child = store
    case_id = report(path, child)
    assert sg.assign_owner(case_id, "safeguarding-lead", "admin", path=path)
    review_id = sg.record_review(
        case_id, "2026-12-06", "safeguarding-lead", "moderate", "active",
        "Human review completed; continue monitoring.", "2026-12-13", path=path,
    )
    case = sg.get_case(case_id, path=path)
    assert case["reference"].startswith("SG-")
    assert case["lead_owner"] == "safeguarding-lead"
    assert case["risk_level"] == "moderate"
    assert case["reviews"][0]["id"] == review_id
    assert any(x["action"] == "safeguarding.concern.report"
               for x in live.recent_audit(path=path))


def test_report_validates_child_risk_and_required_content(store):
    path, child = store
    with pytest.raises(ValueError, match="does not exist"):
        sg.report_concern("unknown", "type", "description", "high", "staff", path=path)
    with pytest.raises(ValueError, match="risk_level"):
        sg.report_concern(child, "type", "description", "urgent", "staff", path=path)
    with pytest.raises(ValueError, match="description"):
        sg.report_concern(child, "type", "", "high", "staff", path=path)


def test_action_completion_and_case_closure_rules(store):
    path, child = store
    case_id = report(path, child)
    action_id = sg.add_action(case_id, "Complete documented follow-up",
                              "owner-a", "2026-12-20", "lead-a", path=path)
    with pytest.raises(ValueError, match="open actions"):
        sg.update_case_status(case_id, "closed", "lead-a",
                              "Reviewed and closed", path=path)
    with pytest.raises(ValueError, match="completion_note"):
        sg.update_action(action_id, "completed", "owner-a", path=path)
    assert sg.update_action(action_id, "completed", "owner-a",
                            "Follow-up recorded", path=path)
    assert sg.update_case_status(case_id, "closed", "lead-a",
                                 "Actions completed and reviewed", path=path)
    with pytest.raises(ValueError, match="cannot be reopened"):
        sg.update_case_status(case_id, "active", "lead-a", path=path)


def test_overdue_actions_and_summary(store):
    path, child = store
    case_id = report(path, child, "immediate")
    sg.add_action(case_id, "Confirm local escalation contact", "lead",
                  "2026-11-01", "admin", path=path)
    overdue = sg.overdue_actions("2026-12-06", path=path)
    assert len(overdue) == 1
    assert overdue[0]["risk_level"] == "immediate"
    summary = sg.safeguarding_summary(path=path)
    assert summary["active_cases_by_risk"]["immediate"] == 1
    assert summary["open_actions"] == 1


def test_closed_cases_cannot_receive_actions_or_reviews(store):
    path, child = store
    case_id = report(path, child)
    sg.update_case_status(case_id, "closed", "lead", "No further action", path=path)
    with pytest.raises(ValueError, match="closed case"):
        sg.add_action(case_id, "New action", "owner", "2026-12-10", "lead", path=path)
    with pytest.raises(ValueError, match="cannot be reviewed"):
        sg.record_review(case_id, "2026-12-06", "reviewer", "low", "active",
                         "Review", path=path)
