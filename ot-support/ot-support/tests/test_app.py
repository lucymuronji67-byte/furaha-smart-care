"""Application and monitoring-store tests."""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import db  # noqa: E402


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


def test_unknown_child_returns_404(client):
    assert client.get("/child/NOT-A-REAL-ID").status_code == 404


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
