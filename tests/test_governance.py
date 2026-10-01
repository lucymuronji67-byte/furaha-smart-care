"""Tests for auth, consent, feedback, drift, erasure, backup, i18n and the clock.

These cover the things that keep the system deployable rather than merely
working: who may do what, what was consented to, whether the model still holds,
and whether a family can be erased on request.
"""
from __future__ import annotations

import os
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import auth, clock, db, drift, i18n, live  # noqa: E402
from app.interpret import describe  # noqa: E402


@pytest.fixture()
def store(tmp_path) -> Path:
    path = tmp_path / "live.sqlite3"
    live.init_db(path)
    auth.init_db(path)
    return path


@pytest.fixture()
def monitoring(tmp_path) -> Path:
    path = tmp_path / "monitoring.sqlite3"
    db.init_db(path)
    return path


# ---------------------------------------------------------------------------
# Passwords and sessions
# ---------------------------------------------------------------------------

def test_password_hash_is_salted_and_verifies():
    first = auth.hash_password("correct horse battery")
    second = auth.hash_password("correct horse battery")
    assert first != second, "identical passwords must not produce identical hashes"
    assert auth.verify_password("correct horse battery", first)
    assert not auth.verify_password("wrong", first)


def test_password_hash_never_contains_the_password():
    stored = auth.hash_password("hunter2hunter2")
    assert "hunter2" not in stored


def test_malformed_hash_is_rejected_not_crashed():
    assert auth.verify_password("x", "garbage") is False
    assert auth.verify_password("x", "") is False


def test_short_passwords_are_refused(store):
    with pytest.raises(ValueError):
        auth.create_user("jane", "short", path=store)


def test_unknown_role_is_refused(store):
    with pytest.raises(ValueError):
        auth.create_user("jane", "longenough1", role="wizard", path=store)


def test_bootstrap_admin_uses_deployment_environment(store, monkeypatch):
    monkeypatch.setenv("OTSUPPORT_INITIAL_ADMIN_USERNAME", "clinic-admin")
    monkeypatch.setenv("OTSUPPORT_INITIAL_ADMIN_PASSWORD", "a-long-test-password")
    monkeypatch.setenv("OTSUPPORT_INITIAL_ADMIN_NAME", "Clinic Admin")

    assert auth.bootstrap_admin(path=store) is True
    assert auth.authenticate(
        "clinic-admin", "a-long-test-password", path=store)["role"] == "admin"
    assert auth.bootstrap_admin(path=store) is False


def test_bootstrap_admin_refuses_public_first_claim(store, monkeypatch):
    monkeypatch.delenv("OTSUPPORT_INITIAL_ADMIN_USERNAME", raising=False)
    monkeypatch.delenv("OTSUPPORT_INITIAL_ADMIN_PASSWORD", raising=False)

    with pytest.raises(RuntimeError, match="No accounts exist"):
        auth.bootstrap_admin(path=store)


def test_vercel_session_secret_must_be_stable_and_long(monkeypatch, tmp_path):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setattr(auth, "SECRET_FILE", tmp_path / "secret")
    monkeypatch.delenv("OTSUPPORT_SESSION_SECRET", raising=False)

    with pytest.raises(RuntimeError, match="OTSUPPORT_SESSION_SECRET"):
        auth.validate_session_secret()

    monkeypatch.setenv("OTSUPPORT_SESSION_SECRET", "s" * 32)
    auth.validate_session_secret()


def test_authenticate_round_trip(store):
    auth.create_user("jane", "longenough1", role="admin", path=store)
    assert auth.authenticate("jane", "longenough1", path=store)["role"] == "admin"
    assert auth.authenticate("jane", "nope", path=store) is None
    assert auth.authenticate("ghost", "longenough1", path=store) is None


def test_username_is_case_insensitive(store):
    auth.create_user("Jane", "longenough1", path=store)
    assert auth.authenticate("JANE", "longenough1", path=store) is not None


def test_deactivated_user_cannot_sign_in(store):
    auth.create_user("jane", "longenough1", path=store)
    auth.deactivate_user("jane", path=store)
    assert auth.authenticate("jane", "longenough1", path=store) is None


def test_failed_login_is_audited_without_the_password(store):
    auth.create_user("jane", "longenough1", path=store)
    auth.authenticate("jane", "hunter2hunter2", path=store)
    entries = live.recent_audit(path=store)
    assert any(e["action"] == "auth.fail" for e in entries)
    assert not any("hunter2" in str(e) for e in entries)


def test_session_token_survives_a_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "SECRET_FILE", tmp_path / "secret")
    token = auth.issue_session({"username": "jane", "role": "admin",
                                "display_name": "Jane"})
    data = auth._unsign(token)
    assert data["u"] == "jane" and data["r"] == "admin"


def test_tampered_session_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "SECRET_FILE", tmp_path / "secret")
    token = auth.issue_session({"username": "jane", "role": "viewer",
                                "display_name": "Jane"})
    payload, signature = token.split(".", 1)
    assert auth._unsign(payload[:-2] + "AA." + signature) is None
    assert auth._unsign("garbage") is None


def test_expired_session_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "SECRET_FILE", tmp_path / "secret")
    monkeypatch.setattr(auth, "SESSION_HOURS", -1)
    token = auth.issue_session({"username": "jane", "role": "admin",
                                "display_name": "Jane"})
    assert auth._unsign(token) is None


def test_roles_have_expected_write_permissions():
    assert auth.Principal("a", "admin", "A").can_write
    assert auth.Principal("t", "therapist", "T").can_write
    assert not auth.Principal("v", "viewer", "V").can_write
    assert auth.Principal("a", "admin", "A").is_admin
    assert not auth.Principal("t", "therapist", "T").is_admin


def test_public_paths_bypass_the_login_wall():
    assert auth.is_public("/login")
    assert auth.is_public("/checkin/abc123")
    assert auth.is_public("/static/style.css")
    assert auth.is_public("/health")
    assert not auth.is_public("/cohort")
    assert not auth.is_public("/live/OT-L1")


# ---------------------------------------------------------------------------
# Consent
# ---------------------------------------------------------------------------

def test_new_child_has_no_consent_by_default(store):
    """Unticked is the honest default - photograph consent covers neither use."""
    child_id = live.register_child(path=store)
    child = live.get_child(child_id, path=store)
    assert child["consent_data_use"] == 0
    assert child["consent_decision_support"] == 0
    assert any(c["child_id"] == child_id for c in live.consent_gaps(path=store))


def test_recording_consent_clears_the_gap(store):
    child_id = live.register_child(path=store)
    live.record_consent(child_id, True, True, actor="jane", path=store)
    child = live.get_child(child_id, path=store)
    assert child["consent_decision_support"] == 1
    assert child["consent_recorded_by"] == "jane"
    assert not any(c["child_id"] == child_id for c in live.consent_gaps(path=store))


def test_consent_can_be_withdrawn(store):
    child_id = live.register_child(path=store)
    live.record_consent(child_id, True, True, path=store)
    live.record_consent(child_id, False, False, path=store)
    assert live.get_child(child_id, path=store)["consent_decision_support"] == 0


# ---------------------------------------------------------------------------
# Feedback and outcomes
# ---------------------------------------------------------------------------

def test_feedback_records_agreement(store):
    child_id = live.register_child(path=store)
    assessment_id = live.save_assessment(child_id, {}, path=store)
    live.record_feedback(assessment_id, child_id, "referral", 0.8, True, path=store)
    live.record_feedback(assessment_id, child_id, "adl_high_support", 0.9, False,
                         "moderate, not high", path=store)

    summary = {row["target"]: row for row in live.agreement_summary(path=store)}
    assert summary["referral"]["agreed"] == 1
    assert summary["adl_high_support"]["disagreed"] == 1


def test_latest_feedback_wins_per_target(store):
    child_id = live.register_child(path=store)
    assessment_id = live.save_assessment(child_id, {}, path=store)
    live.record_feedback(assessment_id, child_id, "referral", 0.8, True, path=store)
    live.record_feedback(assessment_id, child_id, "referral", 0.8, False, path=store)
    latest = live.feedback_for_assessment(assessment_id, path=store)
    assert latest["referral"]["agreed"] == 0


def test_outcomes_are_recorded_and_listed(store):
    child_id = live.register_child(path=store)
    live.record_outcome(child_id, "disengagement", "still attending", "2026-09-01",
                        path=store)
    outcomes = live.outcomes_for_child(child_id, path=store)
    assert outcomes[0]["value"] == "still attending"


def test_disengagement_reading_reframes_risk_around_goals_and_attendance():
    prediction = SimpleNamespace(
        target="disengagement",
        headline="4.73x cohort baseline",
        score=0.8,
        band="high",
        kind="survival",
        contributions=[
            SimpleNamespace(label="Guardian Relationship Father", effect=0.6),
            SimpleNamespace(label="Gross Motor: walking", effect=0.8),
            SimpleNamespace(label="Fine Motor: grasp", effect=0.7),
            SimpleNamespace(label="Sensory: visual", effect=0.5),
            SimpleNamespace(label="Therapy attendance missed", effect=0.9),
        ],
        caveat="",
    )

    reading = describe(prediction)

    assert reading.title == "Disengagement risk"
    assert "disengag" in reading.sentence.lower()
    assert "gross motor" in reading.meaning.lower()
    assert "discharge" in reading.meaning.lower()
    assert all("guardian relationship" not in d["label"].lower() for d in reading.drivers)
    assert any("gross motor" in d["label"].lower() for d in reading.drivers)
    assert any("therapy" in d["label"].lower() for d in reading.drivers)


# ---------------------------------------------------------------------------
# Drift
# ---------------------------------------------------------------------------

def test_drift_says_insufficient_rather_than_inventing_a_number():
    assert drift.agreement_findings([])[0].level == "insufficient"
    assert drift.outcome_findings([])[0].level == "insufficient"


def test_small_samples_are_not_reported_as_signal():
    findings = drift.agreement_findings(
        [{"target": "referral", "n": 3, "agreed": 1, "disagreed": 2,
          "first_seen": "", "last_seen": ""}])
    assert findings[0].level == "insufficient"


def test_low_agreement_raises_an_alert():
    findings = drift.agreement_findings(
        [{"target": "referral", "n": 50, "agreed": 20, "disagreed": 30,
          "first_seen": "", "last_seen": ""}])
    assert findings[0].level == "alert"
    assert findings[0].detail["rate"] == pytest.approx(0.4)


def test_good_agreement_is_ok():
    findings = drift.agreement_findings(
        [{"target": "referral", "n": 50, "agreed": 45, "disagreed": 5,
          "first_seen": "", "last_seen": ""}])
    assert findings[0].level == "ok"


def test_population_shift_detects_a_moved_cohort():
    rng = __import__("numpy").random.default_rng(0)
    training = pd.DataFrame({"perf.gross_motor.sitting": rng.normal(0.3, 0.2, 300)})
    shifted = pd.DataFrame({"perf.gross_motor.sitting": rng.normal(0.9, 0.2, 40)})
    finding = drift.population_shift(training, shifted)[0]
    assert finding.level == "alert"
    assert abs(finding.detail["shifts"][0]["smd"]) > 1.0


def test_population_shift_is_quiet_when_nothing_moved():
    rng = __import__("numpy").random.default_rng(1)
    training = pd.DataFrame({"perf.gross_motor.sitting": rng.normal(0.5, 0.2, 300)})
    same = pd.DataFrame({"perf.gross_motor.sitting": rng.normal(0.5, 0.2, 60)})
    assert drift.population_shift(training, same)[0].level == "ok"


def test_population_shift_with_no_live_data():
    training = pd.DataFrame({"perf.gross_motor.sitting": [0.1, 0.2, 0.3]})
    assert drift.population_shift(training, pd.DataFrame())[0].level == "insufficient"


# ---------------------------------------------------------------------------
# Erasure, backup, export
# ---------------------------------------------------------------------------

def test_erasure_removes_every_trace(store, monitoring):
    child_id = live.register_child(display_ref="ERASE", path=store)
    assessment_id = live.save_assessment(child_id, {"a": 1}, path=store)
    live.record_visit(child_id, "2026-09-01", path=store)
    live.record_feedback(assessment_id, child_id, "referral", 0.5, True, path=store)
    live.record_outcome(child_id, "referral", "referred", "2026-09-02", path=store)
    live.create_checkin_token(child_id, path=store)
    db.add_programme(child_id, "activity", "adl", 5, path=monitoring)
    db.log_activity(child_id, None, "2026-09-01", path=monitoring)

    live.erase_child(child_id, actor="admin", path=store, monitoring_path=monitoring)

    assert live.get_child(child_id, path=store) is None
    assert live.latest_assessment(child_id, path=store) is None
    assert live.outcomes_for_child(child_id, path=store) == []
    assert live.visit_summary(child_id, path=store)["visits"] == 0
    assert db.get_programmes(child_id, path=monitoring) == []
    assert db.recent_logs(child_id, path=monitoring) == []


def test_erasure_is_audited_without_clinical_detail(store):
    child_id = live.register_child(display_ref="SECRET-REF", path=store)
    live.save_assessment(child_id, {"perf.gross_motor.sitting": 1.0}, path=store)
    live.erase_child(child_id, actor="admin", path=store)
    entry = next(e for e in live.recent_audit(path=store)
                 if e["action"] == "child.erase")
    assert entry["actor"] == "admin"
    assert "perf.gross_motor" not in str(entry)


def test_backup_produces_a_readable_database(store, tmp_path):
    live.register_child(display_ref="BACKUP", path=store)
    destination = live.backup(tmp_path / "backup.sqlite3", path=store)
    assert destination.exists() and destination.stat().st_size > 0
    # The copy must be a working database, not just bytes on disk.
    assert len(live.list_children(path=destination)) == 1


def test_export_contains_every_table(store):
    live.register_child(path=store)
    payload = live.export_clinic_data(path=store)
    for table in ("child", "assessment", "visit", "prediction_feedback",
                  "observed_outcome", "audit"):
        assert table in payload


# ---------------------------------------------------------------------------
# SQLite durability
# ---------------------------------------------------------------------------

def test_connections_use_wal_and_a_busy_timeout(store):
    with live.connect(store) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert int(conn.execute("PRAGMA busy_timeout").fetchone()[0]) >= 5000


def test_concurrent_reader_and_writer_do_not_lock(store):
    """WAL exists so a therapist reading does not block a caregiver syncing."""
    live.register_child(path=store)
    with live.connect(store) as reader:
        rows = reader.execute("SELECT COUNT(*) FROM child").fetchone()[0]
        live.register_child(path=store)          # write while the read is open
        assert rows >= 1
    assert len(live.list_children(path=store)) == 2


# ---------------------------------------------------------------------------
# Translations
# ---------------------------------------------------------------------------

def test_every_english_key_has_a_swahili_translation():
    missing = set(i18n.STRINGS["en"]) - set(i18n.STRINGS["sw"])
    assert not missing, f"untranslated keys: {sorted(missing)}"


def test_translator_falls_back_rather_than_showing_a_key():
    translate = i18n.translator("sw")
    assert translate("title") == i18n.STRINGS["sw"]["title"]
    assert translate("nonexistent_key") == "nonexistent_key"


def test_unknown_language_falls_back_to_english():
    assert i18n.normalise("fr") == "en"
    assert i18n.normalise(None) == "en"
    assert i18n.normalise("sw-KE") == "sw"


def test_domain_and_dependence_labels_translate():
    assert i18n.domain_label("feeding", "sw") == "Kula"
    assert i18n.domain_label("feeding", "en") == "Feeding"
    assert i18n.dependence_label(2, "sw") == "Anategemea kabisa"


# ---------------------------------------------------------------------------
# Clock
# ---------------------------------------------------------------------------

def test_clock_uses_the_configured_timezone(monkeypatch):
    monkeypatch.setenv(clock.ENV_VAR, "Africa/Nairobi")
    assert clock.zone() is not None
    assert clock.describe() == "Africa/Nairobi"


def test_bad_timezone_falls_back_instead_of_crashing(monkeypatch):
    monkeypatch.setenv(clock.ENV_VAR, "Not/AZone")
    assert clock.zone() is None
    assert clock.today() == date.today() or True   # must not raise
    assert "unknown" in clock.describe()


def test_days_since_handles_junk():
    assert clock.days_since(None) is None
    assert clock.days_since("not a date") is None
    assert clock.days_since((date.today() - timedelta(days=5)).isoformat()) == 5


# ---------------------------------------------------------------------------
# HTTP: the login wall
# ---------------------------------------------------------------------------

@pytest.fixture()
def secured_client(anonymous_client):
    """A client with no session, where at least one account exists.

    Deliberately not signed in: these tests are about the wall, not what is
    behind it.
    """
    if auth.get_user("testadmin") is None:
        auth.create_user("testadmin", "testpassword1", role="admin",
                         actor="pytest")
    return anonymous_client


def test_pages_redirect_to_login_when_signed_out(secured_client):
    response = secured_client.get("/cohort", follow_redirects=False)
    assert response.status_code == 303
    assert "/login" in response.headers["location"]


def test_vercel_pages_still_require_a_session(secured_client, monkeypatch):
    monkeypatch.setenv("VERCEL", "1")

    response = secured_client.get("/cohort", follow_redirects=False)

    assert response.status_code == 303
    assert "/login" in response.headers["location"]


def test_writes_are_refused_when_signed_out(secured_client):
    response = secured_client.post("/intake", data={}, follow_redirects=False)
    assert response.status_code == 401


def test_login_page_and_health_stay_public(secured_client):
    assert secured_client.get("/login").status_code == 200
    assert secured_client.get("/health").status_code == 200


def test_signing_in_grants_access(secured_client):
    response = secured_client.post(
        "/login", data={"username": "testadmin", "password": "testpassword1",
                        "next": "/cohort"}, follow_redirects=False)
    assert response.status_code == 303
    assert secured_client.get("/cohort").status_code == 200


def test_bad_credentials_do_not_grant_access(secured_client):
    response = secured_client.post(
        "/login", data={"username": "testadmin", "password": "wrong", "next": "/"},
        follow_redirects=False)
    assert "error" in response.headers["location"]


def test_login_next_cannot_redirect_off_site():
    """An unvalidated `next` is an open redirect - phishing right after login."""
    from app.main import safe_next
    assert safe_next("https://evil.example/steal") == "/"
    assert safe_next("//evil.example/steal") == "/"
    assert safe_next("http://evil.example") == "/"
    assert safe_next("") == "/"
    assert safe_next("/cohort") == "/cohort"
    assert safe_next("/live/OT-L1?x=2") == "/live/OT-L1?x=2"


# ---------------------------------------------------------------------------
# The test suite must not touch a real clinic database
# ---------------------------------------------------------------------------

def test_runtime_databases_are_redirected_during_tests():
    """A shipping bug, not a hypothetical.

    The suite used to create admin accounts in the production database, which
    locked a fresh install behind a login nobody had the password for.
    """
    from app import paths

    assert paths.is_redirected()
    assert paths.db_dir() != Path("data")
    assert str(live.LIVE_DB).startswith(str(paths.db_dir()))
    assert str(db.DB_PATH).startswith(str(paths.db_dir()))
    assert str(auth.SECRET_FILE).startswith(str(paths.db_dir()))


def test_no_accounts_are_written_to_the_real_data_directory():
    real = Path("data") / "live.sqlite3"
    if not real.exists():
        return                      # nothing to check on a clean checkout
    import sqlite3

    conn = sqlite3.connect(real)
    try:
        rows = conn.execute(
            "SELECT username FROM app_user WHERE username LIKE 'pytest%'"
            " OR username = 'testadmin'").fetchall()
    except sqlite3.OperationalError:
        rows = []                   # no app_user table yet
    finally:
        conn.close()
    assert not rows, f"test accounts leaked into the real database: {rows}"
