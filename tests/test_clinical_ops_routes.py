"""HTTP tests for therapist-facing clinical operations workflows."""
from __future__ import annotations

from datetime import datetime, timedelta

from app import clinical_ops, live


def _child() -> str:
    return live.register_child(
        display_ref="OPS-UI",
        child_name="Clinical Operations Test",
        actor="pytest",
    )


def test_child_page_exposes_clinical_operations(client):
    child_id = _child()
    response = client.get(f"/live/{child_id}")
    assert response.status_code == 200
    assert "Clinical operations" in response.text
    assert "Save draft plan" in response.text
    assert "Record observation" in response.text
    assert "Schedule appointment" in response.text


def test_therapist_can_create_a_draft_plan_from_child_page(client):
    child_id = _child()
    response = client.post(
        f"/live/{child_id}/clinical-plan",
        data={
            "title": "Functional mobility",
            "goal": "Improve safe transfers at home",
            "start_on": "2026-12-05",
            "review_on": "2027-01-05",
            "activity": "Supported sit-to-stand",
            "domain": "gross_motor",
            "frequency_per_week": "3",
            "duration_minutes": "15",
            "success_criteria": "Completes five repetitions with one-person assistance",
        },
        follow_redirects=False,
    )
    assert response.status_code == 303
    plans = clinical_ops.list_therapy_plans(child_id)
    assert len(plans) == 1
    assert plans[0]["title"] == "Functional mobility"
    assert plans[0]["status"] == "draft"


def test_therapist_can_record_and_review_an_outcome(client):
    child_id = _child()
    response = client.post(
        f"/live/{child_id}/clinical-observation",
        data={
            "domain": "gross_motor",
            "measure": "independent_steps",
            "value": "4",
            "unit": "steps",
            "observed_on": "2026-12-05",
            "note": "Observed during supervised session",
        },
        follow_redirects=False,
    )
    assert response.status_code == 303
    timeline = clinical_ops.outcome_timeline(child_id)
    assert len(timeline) == 1
    assert timeline[0]["value"] == 4.0
    assert timeline[0]["unit"] == "steps"
    progress = clinical_ops.child_progress_summary(child_id)
    assert progress["observation_count"] == 1
    assert progress["measures"]["independent_steps"]["latest_value"] == 4.0


def test_appointment_booking_rejects_overlapping_child_sessions(client):
    child_id = _child()
    start = (datetime.now() + timedelta(days=4)).replace(
        second=0, microsecond=0
    )
    end = start + timedelta(minutes=45)
    data = {
        "therapist": "Therapist UI Test",
        "starts_at": start.isoformat(timespec="minutes"),
        "ends_at": end.isoformat(timespec="minutes"),
        "appointment_type": "therapy",
        "notes": "First booking",
    }
    first = client.post(
        f"/live/{child_id}/appointment", data=data, follow_redirects=False
    )
    assert first.status_code == 303
    second = client.post(
        f"/live/{child_id}/appointment", data=data, follow_redirects=False
    )
    assert second.status_code == 303
    page = client.get(second.headers["location"])
    assert "already has an appointment" in page.text
    appointments = clinical_ops.list_appointments(
        start.isoformat(timespec="minutes"),
        (end + timedelta(minutes=1)).isoformat(timespec="minutes"),
        child_id=child_id,
    )
    assert len(appointments) == 1
