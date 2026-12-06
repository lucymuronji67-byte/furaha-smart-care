"""Tests for clinical operations plans, progress, validation and scheduling."""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from app import live
from app import clinical_ops as ops


@pytest.fixture()
def store(tmp_path):
    path = tmp_path / "clinical.sqlite3"
    live.init_db(path)
    ops.init_db(path)
    child = live.register_child(display_ref="OPS-1", path=path)
    return path, child


def test_plan_and_activities_are_saved_and_audited(store):
    path, child = store
    plan_id = ops.create_therapy_plan(
        child, "Fine motor foundations", "Improve functional grasp during play",
        "2026-12-01", "therapist-a", "2027-01-01",
        activities=[{
            "activity": "Peg transfer", "domain": "fine_motor",
            "frequency_per_week": 4, "duration_minutes": 12,
            "home_practice": True, "success_criteria": "Transfers 8 of 10 pegs",
        }], path=path,
    )
    plan = ops.get_therapy_plan(plan_id, path=path)
    assert plan["status"] == "draft"
    assert plan["activities"][0]["activity"] == "Peg transfer"
    assert plan["activities"][0]["frequency_per_week"] == 4
    assert any(row["action"] == "therapy_plan.create"
               for row in live.recent_audit(path=path))


def test_plan_rejects_invalid_dates_activity_frequency_and_unknown_child(store):
    path, child = store
    with pytest.raises(ValueError, match="earlier"):
        ops.create_therapy_plan(child, "Plan", "Goal", "2026-12-10",
                                "therapist", "2026-12-01", path=path)
    with pytest.raises(ValueError, match="between 1 and 14"):
        ops.create_therapy_plan(
            child, "Plan", "Goal", "2026-12-01", "therapist",
            activities=[{"activity":"Practice","domain":"adl",
                         "frequency_per_week":20,"success_criteria":"Criterion"}],
            path=path,
        )
    with pytest.raises(ValueError, match="does not exist"):
        ops.create_therapy_plan("missing", "Plan", "Goal", "2026-12-01",
                                "therapist", path=path)


def test_plan_status_transition_is_audited(store):
    path, child = store
    plan_id = ops.create_therapy_plan(child, "Plan", "Goal", "2026-12-01",
                                      "therapist", path=path)
    assert ops.change_plan_status(plan_id, "active", "therapist", path=path)
    assert ops.get_therapy_plan(plan_id, path=path)["status"] == "active"
    assert not ops.change_plan_status(9999, "completed", "therapist", path=path)
    with pytest.raises(ValueError):
        ops.change_plan_status(plan_id, "unknown", "therapist", path=path)


def test_assessment_validator_reports_range_and_type_errors():
    issues = ops.validate_assessment_payload({
        "perf.gross_motor.sitting": 1.2,
        "adl.feeding": "unknown",
        "child.age_months": 300,
        "perf.fine_motor.grasp": 0.5,
    })
    assert {(x["field"], x["code"]) for x in issues} == {
        ("perf.gross_motor.sitting", "range"),
        ("adl.feeding", "numeric"),
        ("child.age_months", "age_range"),
    }
    assert ops.validate_assessment_payload({
        "perf.gross_motor.sitting": 0.4,
        "adl.feeding": 2,
    }) == []
    assert ops.validate_assessment_payload({"adl.feeding": 3})[0]["code"] == "adl_range"
    assert ops.validate_assessment_payload({"adl.feeding": 1.5})[0]["code"] == "adl_range"


def test_observations_are_append_only_and_progress_summary_is_transparent(store):
    path, child = store
    ops.record_observation(child, "fine_motor", "grasp_repetitions", 3,
                           "2026-10-01", "therapist", unit="reps", path=path)
    ops.record_observation(child, "fine_motor", "grasp_repetitions", 7,
                           "2026-11-01", "therapist", unit="reps", path=path)
    summary = ops.child_progress_summary(child, path=path)
    measure = summary["measures"]["grasp_repetitions"]
    assert summary["observation_count"] == 2
    assert measure["numeric_change"] == 4
    assert measure["first_value"] == 3
    assert measure["latest_value"] == 7
    assert len(ops.outcome_timeline(child, path=path)) == 2


def test_observation_rejects_invalid_domain_date_and_value(store):
    path, child = store
    with pytest.raises(ValueError, match="unsupported"):
        ops.record_observation(child, "unknown-domain", "measure", 1,
                               "2026-10-01", "therapist", path=path)
    with pytest.raises(ValueError, match="ISO date"):
        ops.record_observation(child, "adl", "measure", 1,
                               "not-a-date", "therapist", path=path)
    with pytest.raises(ValueError, match="numeric range"):
        ops.record_observation(child, "adl", "measure", 1e20,
                               "2026-10-01", "therapist", path=path)


def test_therapist_and_child_overlapping_appointments_are_rejected(store):
    path, child = store
    ops.schedule_appointment(
        child, "therapist-a", "2026-12-10T09:00:00",
        "2026-12-10T10:00:00", "admin", path=path,
    )
    second_child = live.register_child(display_ref="OPS-2", path=path)
    with pytest.raises(ValueError, match="therapist already"):
        ops.schedule_appointment(
            second_child, "therapist-a", "2026-12-10T09:30:00",
            "2026-12-10T10:30:00", "admin", path=path,
        )
    with pytest.raises(ValueError, match="end must be after"):
        ops.schedule_appointment(
            second_child, "therapist-b", "2026-12-10T10:00:00",
            "2026-12-10T09:00:00", "admin", path=path,
        )


def test_cancelled_appointment_releases_slot_and_caseload_counts(store):
    path, child = store
    appointment_id = ops.schedule_appointment(
        child, "therapist-a", "2026-12-10T09:00:00",
        "2026-12-10T10:00:00", "admin", path=path,
    )
    assert ops.update_appointment_status(appointment_id, "cancelled", "admin", path=path)
    next_id = ops.schedule_appointment(
        child, "therapist-a", "2026-12-10T09:00:00",
        "2026-12-10T10:00:00", "admin", path=path,
    )
    assert next_id != appointment_id
    assert ops.caseload_summary(path=path) == [{
        "therapist": "therapist-a", "scheduled_appointments": 1, "children": 1
    }]


def test_csv_export_has_header_and_scoped_rows(store):
    path, child = store
    ops.record_observation(child, "adl", "feeding", 0.5, "2026-12-01",
                           "therapist", unit="score", path=path)
    output = ops.export_outcomes_csv(child, path=path)
    assert "child_id,domain,measure,value,unit,observed_on" in output
    assert child in output
    assert "feeding" in output



def test_assessment_validator_allows_missing_nan_but_rejects_non_finite_values():
    import math

    assert ops.validate_assessment_payload({
        "perf.gross_motor.sitting": float("nan"),
        "adl.feeding": float("nan"),
        "child.age_months": float("nan"),
    }) == []
    for value in (float("inf"), float("-inf")):
        issues = ops.validate_assessment_payload({
            "perf.gross_motor.sitting": value,
            "adl.feeding": value,
            "child.age_months": value,
        })
        assert {issue["code"] for issue in issues} == {"range", "adl_range", "age_range"}
    # NaN is the canonical representation for an unrecorded field. The form
    # parser separately rejects an explicitly submitted "NaN" string.
    assert ops.validate_assessment_payload({
        "perf.gross_motor.sitting": float("nan"),
        "adl.feeding": float("nan"),
        "child.age_months": float("nan"),
    }) == []
    assert ops.validate_assessment_payload({
        "perf.gross_motor.sitting": 1.01,
        "adl.feeding": 1.5,
        "child.age_months": 241,
    })



def test_longitudinal_report_is_date_bounded_and_groups_by_unit(store):
    path, child = store
    ops.record_observation(child, "fine_motor", "grasp", 3, "2026-10-01",
                          "therapist", unit="reps", path=path)
    ops.record_observation(child, "fine_motor", "grasp", 5, "2026-11-01",
                          "therapist", unit="reps", path=path)
    ops.record_observation(child, "fine_motor", "grasp", 0.7, "2026-11-15",
                          "therapist", unit="score", path=path)

    report = ops.longitudinal_progress_report(
        child, from_date="2026-11-01", to_date="2026-11-30", path=path
    )

    assert report["observation_count"] == 2
    assert report["series_count"] == 2
    by_unit = {item["unit"]: item for item in report["series"]}
    assert by_unit["reps"]["numeric_change"] == 0
    assert by_unit["reps"]["first_value"] == 5
    assert by_unit["score"]["latest_value"] == 0.7
    assert report["from_date"] == "2026-11-01"
    assert "do not indicate improvement" in report["interpretation"]


def test_longitudinal_report_rejects_invalid_or_reversed_dates(store):
    path, child = store
    with pytest.raises(ValueError, match="ISO date"):
        ops.longitudinal_progress_report(child, from_date="yesterday", path=path)
    with pytest.raises(ValueError, match="earlier"):
        ops.longitudinal_progress_report(
            child, from_date="2026-12-10", to_date="2026-12-01", path=path
        )


def test_observation_rejects_nan_and_infinite_values(store):
    path, child = store
    for value in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="numeric range"):
            ops.record_observation(child, "adl", "feeding", value,
                                   "2026-12-01", "therapist", path=path)


def test_home_programme_practice_is_append_only_and_reported(store):
    path, child = store
    plan_id = ops.create_therapy_plan(
        child, "Home motor programme", "Practise functional reach",
        "2026-12-01", "therapist",
        activities=[{
            "activity": "Targeted reaching", "domain": "fine_motor",
            "success_criteria": "Reaches five targets",
        }],
        path=path,
    )
    activity_id = ops.get_therapy_plan(plan_id, path=path)["activities"][0]["id"]
    ops.record_activity_practice(
        plan_id, activity_id, "2026-12-02", "completed", "caregiver",
        repetitions=5, duration_minutes=12, assistance_level="verbal cue",
        note="Completed after breakfast", path=path,
    )
    ops.record_activity_practice(
        plan_id, activity_id, "2026-12-03", "partial", "caregiver",
        repetitions=2, duration_minutes=6, path=path,
    )
    report = ops.activity_practice_report(child, path=path)
    activity = report["activities"][0]
    assert report["entry_count"] == 2
    assert activity["logged_entries"] == 2
    assert activity["completed"] == 1
    assert activity["partial"] == 1
    assert activity["skipped"] == 0
    assert activity["completion_percent"] == 50.0
    assert activity["completed_minutes"] == 12
    assert "Unrecorded days are unknown" in report["interpretation"]
    assert len([row for row in live.recent_audit(path=path)
                if row["action"] == "therapy_activity.practice"]) == 2


def test_home_programme_practice_validates_relationship_status_and_values(store):
    path, child = store
    plan_id = ops.create_therapy_plan(
        child, "Plan A", "Goal A", "2026-12-01", "therapist",
        activities=[{"activity": "Practice A", "domain": "adl",
                     "success_criteria": "Criterion"}], path=path,
    )
    other_plan = ops.create_therapy_plan(
        child, "Plan B", "Goal B", "2026-12-01", "therapist",
        activities=[{"activity": "Practice B", "domain": "adl",
                     "success_criteria": "Criterion"}], path=path,
    )
    activity_id = ops.get_therapy_plan(plan_id, path=path)["activities"][0]["id"]
    with pytest.raises(ValueError, match="does not belong"):
        ops.record_activity_practice(other_plan, activity_id, "2026-12-02",
                                     "completed", "caregiver", path=path)
    with pytest.raises(ValueError, match="whole number"):
        ops.record_activity_practice(plan_id, activity_id, "2026-12-02",
                                     "completed", "caregiver",
                                     repetitions=1.5, path=path)
    with pytest.raises(ValueError, match="between 0 and 10000"):
        ops.record_activity_practice(plan_id, activity_id, "2026-12-02",
                                     "completed", "caregiver",
                                     repetitions=10001, path=path)
    with pytest.raises(ValueError, match="skipped practice"):
        ops.record_activity_practice(plan_id, activity_id, "2026-12-02",
                                     "skipped", "caregiver",
                                     repetitions=1, path=path)


def test_home_programme_report_date_filter_keeps_unlogged_activities(store):
    path, child = store
    plan_id = ops.create_therapy_plan(
        child, "Plan", "Goal", "2026-12-01", "therapist",
        activities=[{"activity": "Unlogged activity", "domain": "play",
                     "success_criteria": "Criterion"}], path=path,
    )
    activity_id = ops.get_therapy_plan(plan_id, path=path)["activities"][0]["id"]
    ops.record_activity_practice(plan_id, activity_id, "2026-11-01",
                                 "completed", "caregiver", path=path)
    report = ops.activity_practice_report(
        child, from_date="2026-12-01", to_date="2026-12-31", path=path
    )
    assert report["entry_count"] == 0
    assert len(report["activities"]) == 1
    assert report["activities"][0]["logged_entries"] == 0
    assert report["activities"][0]["completion_percent"] is None



def test_practice_recording_route_is_child_scoped_and_visible_to_therapist(client):
    """Exercise the authenticated HTTP path and the rendered child report."""
    from app import live

    child_id = live.register_child(display_ref="PRACTICE-ROUTE-1")
    plan_id = ops.create_therapy_plan(
        child_id, "Route test programme", "Practise functional reach",
        "2026-12-01", "pytest-admin",
        activities=[{
            "activity": "Targeted reaching", "domain": "fine_motor",
            "success_criteria": "Reaches five targets",
        }],
    )
    activity_id = ops.get_therapy_plan(plan_id)["activities"][0]["id"]
    endpoint = (
        f"/live/{child_id}/clinical-plan/{plan_id}/activity/{activity_id}/practice"
    )

    response = client.post(endpoint, data={
        "performed_on": "2026-12-04",
        "status": "completed",
        "repetitions": "5",
        "duration_minutes": "12",
        "assistance_level": "verbal cue",
        "note": "Route-level test entry",
    }, follow_redirects=False)

    assert response.status_code in (302, 303)
    assert response.headers["location"] == f"/live/{child_id}"
    report = ops.activity_practice_report(child_id)
    assert report["entry_count"] == 1
    assert report["activities"][0]["completed"] == 1

    page = client.get(f"/live/{child_id}")
    assert page.status_code == 200
    assert "Targeted reaching" in page.text
    assert "Route test programme" in page.text
    assert "Route-level test entry" not in page.text


def test_practice_recording_route_rejects_cross_child_plan(client):
    from app import live

    child_id = live.register_child(display_ref="PRACTICE-ROUTE-2")
    other_child_id = live.register_child(display_ref="PRACTICE-ROUTE-3")
    plan_id = ops.create_therapy_plan(
        other_child_id, "Other child programme", "Goal",
        "2026-12-01", "pytest-admin",
        activities=[{
            "activity": "Other child activity", "domain": "play",
            "success_criteria": "Criterion",
        }],
    )
    activity_id = ops.get_therapy_plan(plan_id)["activities"][0]["id"]
    response = client.post(
        f"/live/{child_id}/clinical-plan/{plan_id}/activity/{activity_id}/practice",
        data={"performed_on": "2026-12-04", "status": "completed"},
        follow_redirects=False,
    )
    assert response.status_code in (302, 303)
    assert ops.activity_practice_report(other_child_id)["entry_count"] == 0
