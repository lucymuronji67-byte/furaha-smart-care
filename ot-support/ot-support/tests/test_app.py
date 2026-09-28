"""Application and monitoring-store tests."""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import db, live  # noqa: E402
from app import main  # noqa: E402


@pytest.fixture()
def store(tmp_path) -> Path:
    path = tmp_path / "monitoring.sqlite3"
    db.init_db(path)
    return path


# ---------------------------------------------------------------------------
# Monitoring store
# ---------------------------------------------------------------------------

def test_programme_roundtrip(store):
    programme_id = db.add_programme("C1", "Sitting practice", "gross_motor", 5,
                                    "Therapist", path=store)
    programmes = db.get_programmes("C1", path=store)
    assert len(programmes) == 1
    assert programmes[0]["id"] == programme_id
    assert programmes[0]["target_per_week"] == 5

    db.deactivate_programme(programme_id, path=store)
    assert db.get_programmes("C1", path=store) == []
    assert len(db.get_programmes("C1", active_only=False, path=store)) == 1


def test_engagement_no_programme(store):
    result = db.engagement("UNKNOWN", path=store)
    assert result["status"] == "no programme"
    assert result["adherence"] is None


def test_engagement_never_logged(store):
    db.add_programme("C2", "Activity", "adl", 5, path=store)
    result = db.engagement("C2", path=store)
    assert result["status"] == "never logged"
    assert result["days_since_log"] is None


def test_engagement_on_track(store):
    db.add_programme("C3", "Activity", "adl", 7, path=store)
    today = date.today()
    for offset in range(28):
        db.log_activity("C3", None, (today - timedelta(days=offset)).isoformat(),
                        completed=True, path=store)
    result = db.engagement("C3", path=store)
    assert result["status"] == "on track"
    assert result["adherence"] >= 0.8
    assert result["days_since_log"] == 0


def test_engagement_flags_silence(store):
    """The signal a baseline model cannot see: a family that has gone quiet."""
    db.add_programme("C4", "Activity", "adl", 5, path=store)
    old = (date.today() - timedelta(days=40)).isoformat()
    db.log_activity("C4", None, old, completed=True, path=store)
    result = db.engagement("C4", path=store)
    assert result["status"] == "silent"
    assert result["days_since_log"] >= 21


def test_adl_trend_orders_by_date(store):
    today = date.today()
    for offset, level in [(60, 2), (30, 2), (1, 1)]:
        db.log_adl_checkin("C5", (today - timedelta(days=offset)).isoformat(),
                           "feeding", level, path=store)
    trend = db.adl_trend("C5", path=store)
    assert [p["dependence"] for p in trend["feeding"]] == [2, 2, 1]


def test_stats_counts(store):
    db.add_programme("C6", "A", "adl", 3, path=store)
    db.log_activity("C6", None, date.today().isoformat(), path=store)
    db.log_adl_checkin("C6", date.today().isoformat(), "feeding", 1, path=store)
    db.save_draft("a chart", {"form": "bar", "x": "dx.adhd"}, path=store)
    stats = db.stats(path=store)
    assert stats == {"children_monitored": 1, "programmes": 1,
                     "activity_logs": 1, "adl_checkins": 1, "chart_drafts": 1}


# ---------------------------------------------------------------------------
# HTTP routes
# ---------------------------------------------------------------------------

# The signed-in `client` fixture lives in conftest.py - once an account
# exists every page requires a session.


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.parametrize("path", ["/", "/cohort", "/assess", "/models", "/quality"])
def test_pages_render(client, path):
    assert client.get(path).status_code == 200


def test_checkin_token_routes_work(client):
    child_id = main.live.register_child(
        display_ref="TEST-CHECKIN",
        child_name="Caregiver Test",
        date_of_birth="2021-01-01",
        actor="pytest",
    )
    main.db.add_programme(child_id, "Sitting practice", "gross_motor", 5, path=main.db.DB_PATH)
    token = main.live.create_checkin_token(child_id, "mother")

    response = client.get(f"/checkin/{token}")
    assert response.status_code == 200
    assert "Today" in response.text or "check-in" in response.text.lower()

    api_response = client.post(
        f"/api/checkin/{token}",
        json={"entries": [{
            "kind": "activity",
            "programme_id": 1,
            "completed": True,
            "logged_on": date.today().isoformat(),
            "client_id": "client-1",
        }]},
    )
    assert api_response.status_code == 200
    assert api_response.json()["ok"] is True


def test_dashboard_route_renders_with_monitoring_worklist(client, monkeypatch):
    monkeypatch.setattr(main.state, "ready", True)
    monkeypatch.setattr(main.state, "canonical", pd.DataFrame([]))
    monkeypatch.setattr(main.state, "analysis", pd.DataFrame([]))
    monkeypatch.setattr(main.state, "quality", {})
    monkeypatch.setattr(main, "_monitoring_worklist", lambda: [])

    response = client.get("/")
    assert response.status_code == 200


def test_cohort_excludes_children_without_names(client, monkeypatch):
    monkeypatch.setattr(main.state, "ready", True)
    monkeypatch.setattr(main.state, "canonical", pd.DataFrame([{
        "child.id": "C-1",
        "child.age_months": 24,
        "ChildsName_First": "",
        "ChildsName_Last": "",
        "qa.is_default_vector": False,
    }]))
    monkeypatch.setattr(main.state, "analysis", pd.DataFrame([{
        "child.id": "C-1",
        "child.age_months": 24,
        "qa.is_default_vector": False,
    }]))
    monkeypatch.setattr(main.live, "list_children", lambda: [{
        "child_id": "L-1",
        "child_name": "",
        "display_ref": "REF-1",
    }])

    response = client.get("/cohort")
    assert response.status_code == 200
    assert "Name not recorded" not in response.text


def test_call_needed_flag_remains_after_attendance(client):
    child_id = main.live.register_child(
        display_ref="TEST-CALL-STICKY",
        child_name="Sticky Call",
        date_of_birth="2021-01-01",
        actor="pytest",
    )
    main.live.record_visit(child_id, "2024-01-01", status="missed", actor="pytest")
    main.live.record_visit(child_id, "2024-01-02", status="attended", actor="pytest")
    main.live.set_call_needed_flag(child_id, True, actor="pytest")

    alert = main._monitoring_alert(child_id)
    assert alert["call_needed"] is True


def test_system_flags_calls_without_manual_tick(client):
    child_id = main.live.register_child(
        display_ref="TEST-CALL-AUTO",
        child_name="Auto Call",
        date_of_birth="2021-01-01",
        actor="pytest",
    )
    main.live.record_visit(child_id, "2024-01-01", status="missed", actor="pytest")
    main.live.record_visit(child_id, "2024-01-02", status="missed", actor="pytest")

    alert = main._monitoring_alert(child_id)
    assert alert["call_needed"] is True
    assert any("missed therapy sessions" in reason for reason in alert["call_reasons"])


def test_call_done_clears_flag(client):
    child_id = main.live.register_child(
        display_ref="TEST-CALL-DONE",
        child_name="Call Done",
        date_of_birth="2021-01-01",
        actor="pytest",
    )
    main.live.set_call_needed_flag(child_id, True, actor="pytest")

    response = client.post(
        f"/live/{child_id}/call-needed",
        data={"call_status": "done"},
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert main.live.get_child(child_id)["call_needed"] == 0


def test_child_programme_post_creates_home_programme(client):
    child_id = main.live.register_child(
        display_ref="TEST-PROGRAMME",
        child_name="Programme Test",
        date_of_birth="2021-01-01",
        actor="pytest",
    )

    response = client.post(
        f"/child/{child_id}/programme",
        data={
            "activity": "Standing balance practice",
            "domain": "gross_motor",
            "target_per_week": "5",
            "prescribed_by": "Therapist",
        },
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert db.get_programmes(child_id)[0]["activity"] == "Standing balance practice"


def test_unknown_child_returns_404(client):
    assert client.get("/child/NOT-A-REAL-ID").status_code == 404


def test_child_detail_renders_with_session_summary(client, monkeypatch):
    fake_row = pd.DataFrame([{
        "child.id": "TEST-DETAIL",
        "child.age_months": 36,
        "qa.is_default_vector": False,
    }])
    monkeypatch.setattr(main, "child_row", lambda child_id: fake_row if child_id == "TEST-DETAIL" else None)
    monkeypatch.setattr(main.state.scorer, "available", False)
    response = client.get("/child/TEST-DETAIL")
    assert response.status_code == 200
    assert "Therapy Sessions" in response.text


def test_assessment_detail_page_renders_reassessment_record(client):
    child_id = main.live.register_child(
        display_ref="TEST-REASSESS",
        child_name="Reassess Child",
        date_of_birth="2021-01-01",
        actor="pytest",
    )
    assessment_id = main.live.save_assessment(
        child_id,
        {
            "perf.gross_motor.sitting": 0.4,
            "perf.fine_motor.grasp": 0.9,
            "adl.feeding": 1.0,
        },
        assessed_on="2026-01-15",
        assessed_by="Therapist A",
        notes="Reassessment after review",
        path=main.live.LIVE_DB,
    )

    response = client.get(f"/live/{child_id}/assessment/{assessment_id}")
    assert response.status_code == 200
    assert "Reassessment record" in response.text
    assert "Therapist A" in response.text
    assert "Reassessment after review" in response.text


def test_assessment_scores_without_stored_data(client):
    response = client.post("/assess", data={
        "age_years": "3.0",
        "perf.gross_motor.sitting": "1.0",
        "perf.fine_motor.grasp": "1.0",
        "dx.cerebral_palsy": "on",
    })
    assert response.status_code == 200
    assert "Estimated support profile" in response.text


def test_cohort_filter_by_diagnosis(client):
    response = client.get("/cohort", params={"dx": "cerebral_palsy"})
    assert response.status_code == 200


def test_cohort_drops_rows_without_child_id_or_missing_required_values(client, monkeypatch):
    valid = pd.DataFrame([{
        "child.id": "C-VALID",
        "child.age_months": 24,
        "ChildsName_First": "Asha",
        "ChildsName_Last": "Khan",
        "qa.is_default_vector": False,
    }])
    invalid_missing_id = pd.DataFrame([{
        "child.id": None,
        "child.age_months": 20,
        "ChildsName_First": "No",
        "ChildsName_Last": "ID",
        "qa.is_default_vector": False,
    }])
    invalid_missing_age = pd.DataFrame([{
        "child.id": "C-MISSING-AGE",
        "child.age_months": None,
        "ChildsName_First": "Zed",
        "ChildsName_Last": "Lowe",
        "qa.is_default_vector": False,
    }])

    monkeypatch.setattr(main.state, "canonical", pd.concat([valid, invalid_missing_id, invalid_missing_age], ignore_index=True))
    monkeypatch.setattr(main.state, "analysis", pd.concat([valid, invalid_missing_id, invalid_missing_age], ignore_index=True))
    monkeypatch.setattr(main.state, "ready", True)

    response = client.get("/cohort")
    assert response.status_code == 200
    assert "C-VALID" in response.text
    assert "C-MISSING-AGE" not in response.text
    assert "C-VALID" in response.text
