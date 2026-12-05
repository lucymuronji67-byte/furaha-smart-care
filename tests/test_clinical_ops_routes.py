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


def test_plan_status_can_be_updated_and_is_child_scoped(client):
    child_id = _child()
    other_child_id = live.register_child(
        display_ref="OPS-OTHER", child_name="Other Test Child", actor="pytest"
    )
    plan_id = clinical_ops.create_therapy_plan(
        child_id, "Mobility", "Improve transfers", "2026-12-05", "pytest"
    )
    updated = client.post(
        f"/live/{child_id}/clinical-plan/{plan_id}/status",
        data={"status": "active"}, follow_redirects=False,
    )
    assert updated.status_code == 303
    assert clinical_ops.get_therapy_plan(plan_id)["status"] == "active"
    rejected = client.post(
        f"/live/{other_child_id}/clinical-plan/{plan_id}/status",
        data={"status": "completed"}, follow_redirects=False,
    )
    assert rejected.status_code == 303
    assert clinical_ops.get_therapy_plan(plan_id)["status"] == "active"


def test_appointment_status_can_be_updated_and_is_child_scoped(client):
    child_id = _child()
    other_child_id = live.register_child(
        display_ref="OPS-APPT-OTHER", child_name="Other Appointment Child",
        actor="pytest",
    )
    start = (datetime.now() + timedelta(days=6)).replace(
        second=0, microsecond=0
    )
    end = start + timedelta(minutes=30)
    appointment_id = clinical_ops.schedule_appointment(
        child_id, "Therapist Status Test", start.isoformat(),
        end.isoformat(), "pytest",
    )
    updated = client.post(
        f"/live/{child_id}/appointment/{appointment_id}/status",
        data={"status": "completed"}, follow_redirects=False,
    )
    assert updated.status_code == 303
    assert clinical_ops.get_appointment(appointment_id)["status"] == "completed"
    rejected = client.post(
        f"/live/{other_child_id}/appointment/{appointment_id}/status",
        data={"status": "cancelled"}, follow_redirects=False,
    )
    assert rejected.status_code == 303
    assert clinical_ops.get_appointment(appointment_id)["status"] == "completed"


def test_therapist_schedule_shows_appointments_and_filter(client):
    child_id = _child()
    start = (datetime.now() + timedelta(days=8)).replace(
        second=0, microsecond=0
    )
    clinical_ops.schedule_appointment(
        child_id, "Schedule View Therapist", start.isoformat(),
        (start + timedelta(minutes=30)).isoformat(), "pytest",
    )
    response = client.get("/clinical-schedule")
    assert response.status_code == 200
    assert "Clinical schedule" in response.text
    assert "Schedule View Therapist" in response.text
    filtered = client.get("/clinical-schedule?therapist=No%20Such%20Therapist")
    assert filtered.status_code == 200
    assert "No appointments match this filter" in filtered.text
    # The caseload summary is intentionally global, even when the appointment
    # table is filtered to a single therapist.



def test_child_page_renders_date_bounded_unit_safe_progress_report(client):
    child_id = _child()
    clinical_ops.record_observation(
        child_id, "fine_motor", "grasp", 3, "2026-10-01", "pytest",
        unit="reps",
    )
    clinical_ops.record_observation(
        child_id, "fine_motor", "grasp", 5, "2026-11-10", "pytest",
        unit="reps",
    )
    clinical_ops.record_observation(
        child_id, "fine_motor", "grasp", 0.7, "2026-11-15", "pytest",
        unit="score",
    )

    response = client.get(
        f"/live/{child_id}",
        params={"from_date": "2026-11-01", "to_date": "2026-11-30"},
    )
    assert response.status_code == 200
    assert "Longitudinal progress report" in response.text
    assert "2 observations in the selected date range" in response.text
    assert "Unit: reps" in response.text
    assert "Unit: score" in response.text
    assert "Numeric changes are descriptive only" in response.text

    invalid = client.get(
        f"/live/{child_id}",
        params={"from_date": "2026-12-01", "to_date": "2026-11-01"},
    )
    assert invalid.status_code == 200
    assert "to_date cannot be earlier than from_date" in invalid.text
