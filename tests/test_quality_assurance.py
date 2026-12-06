"""Quality assurance audit and corrective action workflow tests."""
import pytest

from app import live
from app import quality_assurance as qa


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "quality.sqlite3"
    live.init_db(path)
    qa.init_db(path)
    child = live.register_child(display_ref="QA-1", path=path)
    return path, child


def make_audit(path, child=None):
    return qa.create_audit(
        "Quarterly record quality review", "record_review", "clinical records",
        "reviewer-a", "2026-12-10", "admin", child_id=child,
        checklist=[
            {"item_key": "consent", "requirement": "Consent is current"},
            {"item_key": "plan", "requirement": "Plan has measurable goals"},
        ], path=path,
    )


def test_audit_checklist_lifecycle_and_audit_log(store):
    path, child = store
    audit_id = make_audit(path, child)
    audit = qa.get_audit(audit_id, path=path)
    assert audit["status"] == "planned"
    assert len(audit["checklist"]) == 2
    item_id = audit["checklist"][0]["id"]
    assert qa.set_audit_status(audit_id, "in_progress", "reviewer-a", path=path)
    assert qa.record_checklist_result(item_id, "pass", "reviewer-a",
                                      "Consent record reviewed", path=path)
    audit = qa.get_audit(audit_id, path=path)
    assert audit["checklist"][0]["result"] == "pass"
    assert audit["started_at"]
    assert any(x["action"] == "quality_audit.create"
               for x in live.recent_audit(path=path))


def test_audit_rejects_invalid_child_dates_and_duplicate_checklist(store):
    path, _ = store
    with pytest.raises(ValueError, match="does not exist"):
        qa.create_audit("Audit", "records", "scope", "lead", "2026-12-10",
                        "admin", child_id="missing", path=path)
    with pytest.raises(ValueError, match="ISO date"):
        qa.create_audit("Audit", "records", "scope", "lead", "tomorrow",
                        "admin", path=path)
    with pytest.raises(ValueError, match="duplicate"):
        qa.create_audit("Audit", "records", "scope", "lead", "2026-12-10",
                        "admin", checklist=[
                            {"item_key":"x","requirement":"X"},
                            {"item_key":"x","requirement":"Y"}], path=path)


def test_findings_actions_and_independent_verification(store):
    path, child = store
    audit_id = make_audit(path, child)
    finding_id = qa.raise_finding(
        audit_id, "documentation", "high", "A required review is missing",
        "reviewer-a", "Clinical lead notified", path=path,
    )
    action_id = qa.create_corrective_action(
        finding_id, "Complete review and update record", "therapist-a",
        "2026-12-20", "admin", path=path,
    )
    assert qa.update_corrective_action(
        action_id, "in_progress", "therapist-a",
        "Review scheduled", path=path,
    )
    with pytest.raises(ValueError, match="verified_by"):
        qa.update_corrective_action(action_id, "verified", "admin", path=path)
    assert qa.update_corrective_action(
        action_id, "verified", "admin", "Evidence checked", "reviewer-b", path=path,
    )
    action = qa.list_corrective_actions(path=path)[0]
    assert action["status"] == "verified"
    assert action["verified_by"] == "reviewer-b"
    assert action["child_id"] == child


def test_summary_counts_open_findings_failed_items_and_overdue_actions(store):
    path, child = store
    audit_id = make_audit(path, child)
    item_id = qa.get_audit(audit_id, path=path)["checklist"][0]["id"]
    qa.record_checklist_result(item_id, "fail", "reviewer", path=path)
    finding_id = qa.raise_finding(audit_id, "safety", "critical",
                                   "Escalation process unclear", "reviewer", path=path)
    qa.create_corrective_action(finding_id, "Clarify escalation ownership",
                                "manager", "2026-11-01", "admin", path=path)
    summary = qa.quality_summary(path=path, as_of="2026-12-06")
    assert summary["failed_checklist_items"] == 1
    assert summary["open_findings_by_severity"]["critical"] == 1
    assert summary["overdue_actions"] == 1


def test_closure_rules_and_invalid_transitions(store):
    path, _ = store
    audit_id = make_audit(path)
    assert qa.set_audit_status(audit_id, "completed", "admin", path=path)
    with pytest.raises(ValueError, match="cannot be reopened"):
        qa.set_audit_status(audit_id, "in_progress", "admin", path=path)
    with pytest.raises(ValueError, match="after audit closure"):
        qa.raise_finding(audit_id, "process", "low", "Late finding", "reviewer", path=path)
    with pytest.raises(ValueError, match="does not exist"):
        qa.create_corrective_action(999, "Action", "owner", "2026-12-10", "admin", path=path)
