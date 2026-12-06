"""Tests for live clinical use: intake, triage, offline sync, and the API."""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pytest
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import db, live, triage  # noqa: E402


@pytest.fixture()
def store(tmp_path) -> Path:
    path = tmp_path / "live.sqlite3"
    live.init_db(path)
    return path


@pytest.fixture()
def monitoring(tmp_path) -> Path:
    path = tmp_path / "monitoring.sqlite3"
    db.init_db(path)
    return path


# ---------------------------------------------------------------------------
# Live records
# ---------------------------------------------------------------------------

def test_registered_child_gets_a_pseudonymous_id(store):
    child_id = live.register_child(display_ref="FUR-1", path=store)
    # The pseudonym uses an approved clinic prefix, never the caregiver reference.
    assert child_id.startswith(("FCLA-", "FCKOR-", "FCLO-", "FCLON-", "FCMK-", "FCME-", "GS-"))
    assert "FUR-1" not in child_id


def test_child_ids_are_unique(store):
    ids = {live.register_child(path=store) for _ in range(30)}
    assert len(ids) == 30


def test_assessment_roundtrip_keeps_payload_and_predictions(store):
    child_id = live.register_child(path=store)
    payload = {"perf.gross_motor.sitting": 0.5, "child.age_months": 30.0}
    predictions = [{"target": "referral", "headline": "62%", "score": 0.62}]
    live.save_assessment(child_id, payload, predictions, path=store)

    latest = live.latest_assessment(child_id, path=store)
    assert latest["payload"] == payload
    assert latest["predictions"][0]["target"] == "referral"


def test_export_all_children_excel_has_domain_columns_and_single_child_id(store, tmp_path):
    child_id = live.register_child(display_ref="FUR-ALL", path=store)
    live.save_assessment(
        child_id,
        {
            "perf.gross_motor.sitting": 0.5,
            "perf.fine_motor.grasp": 0.7,
            "perf.sensory.auditory": 0.8,
        },
        path=store,
    )

    output = tmp_path / "children.xlsx"
    live.export_all_children_excel(output, path=store)

    workbook = load_workbook(output)
    all_children = workbook["All Children"]
    assessments = workbook["Assessments"]

    child_headers = [cell.value for cell in all_children[1]]
    assessment_headers = [cell.value for cell in assessments[1]]

    assert "child_id" in child_headers
    assert "Child_ID" not in child_headers
    assert "gross_motor" in assessment_headers
    assert "fine_motor" in assessment_headers
    assert "sensory" in assessment_headers


def test_export_all_children_excel_includes_performance_and_adl_status_columns(store, tmp_path):
    child_id = live.register_child(display_ref="FUR-STATUS", path=store)
    live.save_assessment(
        child_id,
        {
            "perf.gross_motor.sitting": 0.8,
            "perf.fine_motor.grasp": 0.0,
            "adl.feeding": 1.0,
        },
        path=store,
    )

    output = tmp_path / "status_columns.xlsx"
    live.export_all_children_excel(output, path=store)

    assessment_headers = [cell.value for cell in load_workbook(output)["Assessments"][1]]

    assert "assessment_status.gross_motor.sitting" in assessment_headers
    assert "assessment_status.fine_motor.grasp" in assessment_headers
    assert "assessment_adl_status.feeding" in assessment_headers


def test_export_all_children_excel_includes_intake_and_reassessment_summary_columns(store, tmp_path):
    child_id = live.register_child(display_ref="FUR-INTAKE", path=store)
    live.save_assessment(
        child_id,
        {"perf.gross_motor.sitting": 0.4},
        assessed_on="2026-01-10",
        assessed_by="Nurse A",
        notes="Intake visit",
        path=store,
    )
    live.save_assessment(
        child_id,
        {"perf.gross_motor.sitting": 0.7},
        assessed_on="2026-02-10",
        assessed_by="Therapist B",
        notes="Reassessment after one month",
        path=store,
    )

    output = tmp_path / "intake_reassessment_columns.xlsx"
    live.export_all_children_excel(output, path=store)

    child_headers = [cell.value for cell in load_workbook(output)["All Children"][1]]

    assert "intake_assessed_on" in child_headers
    assert "intake_assessed_by" in child_headers
    assert "intake_notes" in child_headers
    assert "latest_reassessment_on" in child_headers
    assert "latest_reassessment_by" in child_headers
    assert "latest_reassessment_notes" in child_headers


def test_export_all_children_excel_includes_domain_item_status_columns(store, tmp_path):
    child_id = live.register_child(display_ref="FUR-DOMAIN", path=store)
    live.save_assessment(
        child_id,
        {
            "perf.gross_motor.head_control": 0.9,
            "perf.fine_motor.grasp": 0.0,
            "perf.sensory.auditory": 0.5,
        },
        assessed_on="2026-03-01",
        path=store,
    )

    output = tmp_path / "domain_item_status_columns.xlsx"
    live.export_all_children_excel(output, path=store)

    child_headers = [cell.value for cell in load_workbook(output)["All Children"][1]]

    assert "gross_motor_head_control" in child_headers
    assert "fine_motor_grasp" in child_headers
    assert "sensory_auditory" in child_headers


def test_latest_assessment_is_the_most_recent(store):
    child_id = live.register_child(path=store)
    live.save_assessment(child_id, {"v": 1}, assessed_on="2026-01-01", path=store)
    live.save_assessment(child_id, {"v": 2}, assessed_on="2026-06-01", path=store)
    assert live.latest_assessment(child_id, path=store)["payload"]["v"] == 2
    assert len(live.assessment_history(child_id, path=store)) == 2


def test_visit_summary_counts_days(store):
    child_id = live.register_child(path=store)
    recent = (date.today() - timedelta(days=10)).isoformat()
    live.record_visit(child_id, recent, path=store)
    summary = live.visit_summary(child_id, path=store)
    assert summary["visits"] == 1
    assert summary["days_since_visit"] == 10


# ---------------------------------------------------------------------------
# Tokens and API keys
# ---------------------------------------------------------------------------

def test_checkin_token_resolves_and_revokes(store):
    child_id = live.register_child(path=store)
    token = live.create_checkin_token(child_id, "mother", path=store)
    assert live.resolve_checkin_token(token, path=store) == child_id
    live.revoke_token(token, path=store)
    assert live.resolve_checkin_token(token, path=store) is None


def test_unknown_token_resolves_to_nothing(store):
    assert live.resolve_checkin_token("nope", path=store) is None


def test_api_key_is_stored_only_as_a_hash(store):
    raw = live.create_api_key("test", path=store)
    with live.connect(store) as conn:
        stored = conn.execute("SELECT key_hash FROM api_key").fetchone()["key_hash"]
    assert raw not in stored
    assert live.verify_api_key(raw, path=store) is not None
    assert live.verify_api_key("otk_wrong", path=store) is None


def test_revoked_api_key_stops_verifying(store):
    raw = live.create_api_key("test", path=store)
    key_id = live.list_api_keys(path=store)[0]["id"]
    live.revoke_api_key(key_id, path=store)
    assert live.verify_api_key(raw, path=store) is None


def test_api_keys_configured_flips_when_a_key_exists(store):
    assert live.api_keys_configured(path=store) is False
    live.create_api_key("k", path=store)
    assert live.api_keys_configured(path=store) is True


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def test_actions_are_audited(store):
    child_id = live.register_child(display_ref="A", actor="dr who", path=store)
    live.save_assessment(child_id, {}, assessed_by="dr who", path=store)
    actions = [a["action"] for a in live.recent_audit(path=store)]
    assert "child.register" in actions
    assert "assessment.save" in actions


def test_audit_records_the_actor(store):
    live.register_child(actor="therapist-7", path=store)
    entry = live.recent_audit(path=store)[0]
    assert entry["actor"] == "therapist-7"


# ---------------------------------------------------------------------------
# Triage
# ---------------------------------------------------------------------------

def test_silent_family_outranks_high_model_risk(monitoring, store):
    """The observed signal must dominate the predicted one."""
    silent = live.register_child(path=store)
    db.add_programme(silent, "activity", "adl", 5, path=monitoring)
    db.log_activity(silent, None, (date.today() - timedelta(days=40)).isoformat(),
                    path=monitoring)

    predicted = live.register_child(path=store)
    db.add_programme(predicted, "activity", "adl", 5, path=monitoring)
    for offset in range(0, 20, 2):
        db.log_activity(predicted, None,
                        (date.today() - timedelta(days=offset)).isoformat(),
                        path=monitoring)

    quiet = triage.assess_child(silent, risk=0.1, monitoring_path=monitoring,
                                live_path=store)
    busy = triage.assess_child(predicted, risk=0.95, monitoring_path=monitoring,
                               live_path=store)
    assert quiet.score > busy.score


def test_triage_always_explains_itself(monitoring, store):
    child_id = live.register_child(path=store)
    item = triage.assess_child(child_id, monitoring_path=monitoring, live_path=store)
    assert item.reasons, "a priority score with no stated reason is not actionable"


def test_never_logged_programme_is_flagged(monitoring, store):
    child_id = live.register_child(path=store)
    db.add_programme(child_id, "activity", "adl", 5, path=monitoring)
    item = triage.assess_child(child_id, monitoring_path=monitoring, live_path=store)
    assert item.band in {"moderate", "high"}
    assert any("never logged" in r.lower() for r in item.reasons)


def test_triage_score_is_bounded(monitoring, store):
    child_id = live.register_child(path=store)
    db.add_programme(child_id, "a", "adl", 5, path=monitoring)
    item = triage.assess_child(child_id, risk=0.99, monitoring_path=monitoring,
                               live_path=store)
    assert 0 <= item.score <= 100


def test_worklist_is_sorted_by_urgency(monitoring, store):
    for days in (2, 40, 60):
        child_id = live.register_child(path=store)
        db.add_programme(child_id, "a", "adl", 5, path=monitoring)
        db.log_activity(child_id, None,
                        (date.today() - timedelta(days=days)).isoformat(),
                        path=monitoring)
    items = triage.worklist(monitoring_path=monitoring, live_path=store)
    scores = [i.score for i in items]
    assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# Offline sync idempotency
# ---------------------------------------------------------------------------

def test_replayed_activity_log_does_not_duplicate(monitoring):
    logged_on = date.today().isoformat()
    first = db.log_activity("C1", None, logged_on, client_ref="phone-1",
                            path=monitoring)
    second = db.log_activity("C1", None, logged_on, client_ref="phone-1",
                             path=monitoring)
    assert first == second
    assert len(db.recent_logs("C1", path=monitoring)) == 1


def test_replayed_adl_checkin_does_not_duplicate(monitoring):
    first = db.log_adl_checkin("C2", "2026-09-01", "feeding", 1,
                               client_ref="phone-2", path=monitoring)
    second = db.log_adl_checkin("C2", "2026-09-01", "feeding", 1,
                                client_ref="phone-2", path=monitoring)
    assert first == second
    assert len(db.adl_history("C2", path=monitoring)) == 1


def test_entries_without_a_client_ref_still_append(monitoring):
    a = db.log_activity("C3", None, "2026-09-01", path=monitoring)
    b = db.log_activity("C3", None, "2026-09-01", path=monitoring)
    assert a != b


# ---------------------------------------------------------------------------
# HTTP surface
# ---------------------------------------------------------------------------

# The signed-in `client` fixture lives in conftest.py - once an account
# exists every page requires a session.


@pytest.mark.parametrize("path", ["/triage", "/intake", "/settings"])
def test_new_pages_render(client, path):
    assert client.get(path).status_code == 200


def test_intake_registers_scores_and_redirects(client):
    response = client.post("/intake", data={
        "display_ref": "TEST-INTAKE",
        "date_of_birth": "2022-01-01",
        "assessed_on": date.today().isoformat(),
        "child.guardian_relationship": "Mother",
        "perf.gross_motor.sitting": "1.0",
        "perf.fine_motor.grasp": "1.0",
        "dx.cerebral_palsy": "on",
    }, follow_redirects=False)
    assert response.status_code == 303
    child_id = response.headers["location"].rsplit("/", 1)[-1]

    stored = live.latest_assessment(child_id)
    assert stored is not None
    assert stored["payload"]["perf.gross_motor.sitting"] == 1.0
    # Scored at the moment of assessment, not later.
    assert stored["predictions"], "intake must store the scores the clinician saw"
    assert client.get(f"/live/{child_id}").status_code == 200


def test_live_page_for_unknown_child_is_404(client):
    assert client.get("/live/OT-LNOPE").status_code == 404


def test_checkin_rejects_an_invalid_token(client):
    assert client.get("/checkin/not-a-token").status_code == 404
    result = client.post("/api/checkin/not-a-token", json={"entries": []}).json()
    assert result["ok"] is False


def test_api_requires_a_key_once_one_exists(client):
    if not live.api_keys_configured():
        live.create_api_key("test-suite")
    assert client.post("/api/score", json={}).status_code == 401
    assert client.post("/api/score", json={},
                       headers={"X-API-Key": "wrong"}).status_code == 401


def test_api_score_returns_predictions_and_a_disclaimer(client):
    raw = live.create_api_key("test-suite-score")
    response = client.post(
        "/api/score",
        json={"child.age_months": 48, "perf.gross_motor.walking": 1.0},
        headers={"X-API-Key": raw})
    assert response.status_code == 200
    body = response.json()
    assert body["predictions"]
    assert "not a decision" in body["disclaimer"].lower()


def test_api_score_stores_nothing(client):
    raw = live.create_api_key("test-suite-nostore")
    before = live.stats()["live_assessments"]
    client.post("/api/score", json={"child.age_months": 20},
                headers={"X-API-Key": raw})
    assert live.stats()["live_assessments"] == before
