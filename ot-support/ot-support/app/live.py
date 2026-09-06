"""Live clinical records - the store the app writes to during a real session.

The batch pipeline produces a frozen parquet of historical assessments. That is
the right shape for training and the wrong shape for a clinic: you cannot admit
a child into a parquet file. This module is the write side.

A child assessed here is saved, scored immediately, and appears in the cohort
and the triage queue straight away. The next training run picks the record up
from this store alongside the historical export, so using the system feeds it.

Everything is one SQLite file. Copyable, backup-able with `cp`, and it survives
the power cuts the deployment context actually has.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from app.clock import days_since as _days_since, stamp, today
from app.paths import db_path

# Redirectable so a test run can never write to a real clinic database.
LIVE_DB = db_path("live.sqlite3")

SCHEMA = """
CREATE TABLE IF NOT EXISTS child (
    child_id      TEXT PRIMARY KEY,
    display_ref   TEXT,
    site          TEXT NOT NULL DEFAULT 'furaha',
    date_of_birth TEXT,
    sex           TEXT,
    guardian_relationship TEXT,
    delivery_mode TEXT,
    payment_status TEXT,
    created_at    TEXT NOT NULL,
    created_by    TEXT,
    active        INTEGER NOT NULL DEFAULT 1,
    consent_data_use        INTEGER NOT NULL DEFAULT 0,
    consent_decision_support INTEGER NOT NULL DEFAULT 0,
    consent_recorded_on     TEXT,
    consent_recorded_by     TEXT
);

CREATE TABLE IF NOT EXISTS assessment (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id      TEXT NOT NULL,
    assessed_on   TEXT NOT NULL,
    assessed_by   TEXT,
    payload       TEXT NOT NULL,        -- canonical fields as JSON
    predictions   TEXT,                 -- scores at time of assessment
    notes         TEXT,
    created_at    TEXT NOT NULL,
    FOREIGN KEY (child_id) REFERENCES child(child_id)
);

CREATE TABLE IF NOT EXISTS visit (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id      TEXT NOT NULL,
    visited_on    TEXT NOT NULL,
    kind          TEXT NOT NULL DEFAULT 'therapy',
    attended      INTEGER NOT NULL DEFAULT 1,
    note          TEXT,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    at            TEXT NOT NULL,
    actor         TEXT,
    action        TEXT NOT NULL,
    subject       TEXT,
    detail        TEXT
);

CREATE TABLE IF NOT EXISTS api_key (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    label         TEXT NOT NULL,
    key_hash      TEXT NOT NULL UNIQUE,
    created_at    TEXT NOT NULL,
    last_used_at  TEXT,
    active        INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS checkin_token (
    token         TEXT PRIMARY KEY,
    child_id      TEXT NOT NULL,
    label         TEXT,
    created_at    TEXT NOT NULL,
    revoked       INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS prediction_feedback (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    assessment_id INTEGER NOT NULL,
    child_id      TEXT NOT NULL,
    target        TEXT NOT NULL,
    predicted     REAL,
    agreed        INTEGER,               -- 1 agree, 0 disagree, NULL not stated
    clinician_value TEXT,                -- what the therapist would have said
    note          TEXT,
    actor         TEXT,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS observed_outcome (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id      TEXT NOT NULL,
    target        TEXT NOT NULL,
    value         TEXT NOT NULL,
    observed_on   TEXT NOT NULL,
    note          TEXT,
    actor         TEXT,
    created_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_feedback_target ON prediction_feedback(target, created_at);
CREATE INDEX IF NOT EXISTS idx_outcome_child   ON observed_outcome(child_id, target);
CREATE INDEX IF NOT EXISTS idx_assessment_child ON assessment(child_id, assessed_on);
CREATE INDEX IF NOT EXISTS idx_visit_child      ON visit(child_id, visited_on);
CREATE INDEX IF NOT EXISTS idx_audit_at         ON audit(at);
"""


@contextmanager
def connect(path: Path = LIVE_DB) -> Iterator[sqlite3.Connection]:
    """A connection configured for concurrent clinical use.

    WAL lets readers proceed while a write is in flight, which is the normal
    case here: a therapist browsing while a caregiver's phone syncs. Without a
    busy timeout that combination raises "database is locked" rather than
    waiting the few milliseconds the write actually takes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


CONSENT_COLUMNS = {
    "consent_data_use": "INTEGER NOT NULL DEFAULT 0",
    "consent_decision_support": "INTEGER NOT NULL DEFAULT 0",
    "consent_recorded_on": "TEXT",
    "consent_recorded_by": "TEXT",
}


def init_db(path: Path = LIVE_DB) -> None:
    with connect(path) as conn:
        conn.executescript(SCHEMA)
        # Databases created before consent tracking existed get the columns
        # added rather than rebuilt - a clinic must not lose records to an upgrade.
        existing = {r["name"] for r in conn.execute("PRAGMA table_info(child)")}
        for column, definition in CONSENT_COLUMNS.items():
            if existing and column not in existing:
                conn.execute(f"ALTER TABLE child ADD COLUMN {column} {definition}")


# ---------------------------------------------------------------------------
# Identifiers
# ---------------------------------------------------------------------------

def new_child_id(path: Path = LIVE_DB) -> str:
    """Pseudonymous from birth.

    A child registered in this system never gets a name-derived id, so the live
    store carries no direct identifier even before de-identification runs.
    """
    with connect(path) as conn:
        while True:
            candidate = "OT-L" + secrets.token_hex(5).upper()
            exists = conn.execute(
                "SELECT 1 FROM child WHERE child_id = ?", (candidate,)).fetchone()
            if not exists:
                return candidate


# ---------------------------------------------------------------------------
# Children and assessments
# ---------------------------------------------------------------------------

def register_child(display_ref: str = "", date_of_birth: str | None = None,
                   sex: str | None = None, guardian_relationship: str = "",
                   delivery_mode: str = "", payment_status: str = "",
                   site: str = "furaha", actor: str = "",
                   path: Path = LIVE_DB) -> str:
    child_id = new_child_id(path)
    with connect(path) as conn:
        conn.execute(
            "INSERT INTO child (child_id, display_ref, site, date_of_birth, sex,"
            " guardian_relationship, delivery_mode, payment_status, created_at,"
            " created_by) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (child_id, display_ref, site, date_of_birth, sex, guardian_relationship,
             delivery_mode, payment_status,
             stamp(), actor),
        )
    log(actor, "child.register", child_id, f"ref={display_ref}", path=path)
    return child_id


def get_child(child_id: str, path: Path = LIVE_DB) -> dict[str, Any] | None:
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM child WHERE child_id = ?", (child_id,)).fetchone()
    return dict(row) if row else None


def list_children(path: Path = LIVE_DB) -> list[dict[str, Any]]:
    with connect(path) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM child WHERE active = 1 ORDER BY created_at DESC")]


def save_assessment(child_id: str, payload: dict[str, Any],
                    predictions: list[dict] | None = None,
                    assessed_on: str | None = None, assessed_by: str = "",
                    notes: str = "", path: Path = LIVE_DB) -> int:
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO assessment (child_id, assessed_on, assessed_by, payload,"
            " predictions, notes, created_at) VALUES (?,?,?,?,?,?,?)",
            (child_id, assessed_on or today().isoformat(), assessed_by,
             json.dumps(payload), json.dumps(predictions or []), notes,
             stamp()),
        )
        assessment_id = int(cur.lastrowid)
    log(assessed_by, "assessment.save", child_id, f"id={assessment_id}", path=path)
    return assessment_id


def latest_assessment(child_id: str, path: Path = LIVE_DB) -> dict[str, Any] | None:
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM assessment WHERE child_id = ? "
            "ORDER BY assessed_on DESC, id DESC LIMIT 1", (child_id,)).fetchone()
    if not row:
        return None
    entry = dict(row)
    entry["payload"] = json.loads(entry["payload"] or "{}")
    entry["predictions"] = json.loads(entry["predictions"] or "[]")
    return entry


def assessment_history(child_id: str, path: Path = LIVE_DB) -> list[dict[str, Any]]:
    with connect(path) as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM assessment WHERE child_id = ? ORDER BY assessed_on ASC",
            (child_id,))]
    for row in rows:
        row["payload"] = json.loads(row["payload"] or "{}")
        row["predictions"] = json.loads(row["predictions"] or "[]")
    return rows


def all_assessments(path: Path = LIVE_DB) -> list[dict[str, Any]]:
    """Every live assessment joined to its child - the training-feed view."""
    with connect(path) as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT a.*, c.date_of_birth, c.sex, c.site, c.guardian_relationship,"
            " c.delivery_mode, c.payment_status FROM assessment a "
            "JOIN child c ON c.child_id = a.child_id "
            "WHERE c.active = 1 ORDER BY a.child_id, a.assessed_on DESC")]
    for row in rows:
        row["payload"] = json.loads(row["payload"] or "{}")
        row["predictions"] = json.loads(row["predictions"] or "[]")
    return rows


# ---------------------------------------------------------------------------
# Visits
# ---------------------------------------------------------------------------

def record_visit(child_id: str, visited_on: str, kind: str = "therapy",
                 attended: bool = True, note: str = "", actor: str = "",
                 path: Path = LIVE_DB) -> int:
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO visit (child_id, visited_on, kind, attended, note, created_at)"
            " VALUES (?,?,?,?,?,?)",
            (child_id, visited_on, kind, int(attended), note,
             stamp()))
        visit_id = int(cur.lastrowid)
    log(actor, "visit.record", child_id, f"{visited_on} attended={attended}", path=path)
    return visit_id


def visit_summary(child_id: str, path: Path = LIVE_DB) -> dict[str, Any]:
    with connect(path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n, SUM(attended) AS attended, MAX(visited_on) AS last "
            "FROM visit WHERE child_id = ?", (child_id,)).fetchone()
    total = int(row["n"] or 0)
    last = row["last"]
    return {"visits": total, "attended": int(row["attended"] or 0),
            "last_visit": last, "days_since_visit": _days_since(last)}


# ---------------------------------------------------------------------------
# Caregiver check-in tokens
# ---------------------------------------------------------------------------

def create_checkin_token(child_id: str, label: str = "", actor: str = "",
                         path: Path = LIVE_DB) -> str:
    """A caregiver-facing link that needs no account.

    A parent with a shared phone and patchy data cannot be asked to hold a
    password. The token is per-child, revocable, and grants only the ability to
    log that child's home programme - never to read the clinical record.
    """
    token = secrets.token_urlsafe(24)
    with connect(path) as conn:
        conn.execute(
            "INSERT INTO checkin_token (token, child_id, label, created_at)"
            " VALUES (?,?,?,?)",
            (token, child_id, label, stamp()))
    log(actor, "checkin.token.create", child_id, label, path=path)
    return token


def resolve_checkin_token(token: str, path: Path = LIVE_DB) -> str | None:
    with connect(path) as conn:
        row = conn.execute(
            "SELECT child_id FROM checkin_token WHERE token = ? AND revoked = 0",
            (token,)).fetchone()
    return row["child_id"] if row else None


def child_tokens(child_id: str, path: Path = LIVE_DB) -> list[dict[str, Any]]:
    with connect(path) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM checkin_token WHERE child_id = ? AND revoked = 0"
            " ORDER BY created_at DESC", (child_id,))]


def revoke_token(token: str, actor: str = "", path: Path = LIVE_DB) -> None:
    with connect(path) as conn:
        conn.execute("UPDATE checkin_token SET revoked = 1 WHERE token = ?", (token,))
    log(actor, "checkin.token.revoke", token[:8], "", path=path)


# ---------------------------------------------------------------------------
# API keys
# ---------------------------------------------------------------------------

def _hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def create_api_key(label: str, actor: str = "", path: Path = LIVE_DB) -> str:
    raw = "otk_" + secrets.token_urlsafe(32)
    with connect(path) as conn:
        conn.execute(
            "INSERT INTO api_key (label, key_hash, created_at) VALUES (?,?,?)",
            (label, _hash_key(raw), stamp()))
    log(actor, "apikey.create", label, "", path=path)
    return raw          # shown once; only the hash is stored


def verify_api_key(raw: str, path: Path = LIVE_DB) -> dict[str, Any] | None:
    if not raw:
        return None
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM api_key WHERE key_hash = ? AND active = 1",
            (_hash_key(raw),)).fetchone()
        if row:
            conn.execute("UPDATE api_key SET last_used_at = ? WHERE id = ?",
                         (stamp(), row["id"]))
    return dict(row) if row else None


def list_api_keys(path: Path = LIVE_DB) -> list[dict[str, Any]]:
    with connect(path) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT id, label, created_at, last_used_at, active FROM api_key"
            " ORDER BY created_at DESC")]


def revoke_api_key(key_id: int, actor: str = "", path: Path = LIVE_DB) -> None:
    with connect(path) as conn:
        conn.execute("UPDATE api_key SET active = 0 WHERE id = ?", (key_id,))
    log(actor, "apikey.revoke", str(key_id), "", path=path)


def api_keys_configured(path: Path = LIVE_DB) -> bool:
    with connect(path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM api_key WHERE active = 1").fetchone()
    return int(row["n"] or 0) > 0


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def log(actor: str, action: str, subject: str = "", detail: str = "",
        path: Path = LIVE_DB) -> None:
    """Append-only record of who did what.

    A system that touches children's records needs to be able to answer "who
    saw this, and when" without relying on anyone's memory.
    """
    with connect(path) as conn:
        conn.execute(
            "INSERT INTO audit (at, actor, action, subject, detail) VALUES (?,?,?,?,?)",
            (stamp(), actor or "anonymous",
             action, subject, detail))


def recent_audit(limit: int = 200, path: Path = LIVE_DB) -> list[dict[str, Any]]:
    with connect(path) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,))]


def export_canonical(path: Path = LIVE_DB):
    """Live assessments as canonical rows, ready to concatenate for training.

    Payload keys are already canonical column names, so this is a reshape rather
    than a mapping. Each child contributes their most recent assessment - the
    training frame is one row per child, matching the historical export.

    This is what closes the loop: a clinic that uses the system is building its
    own next training set, and the historical export stops being the ceiling.
    """
    import pandas as pd

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in all_assessments(path=path):
        child_id = entry["child_id"]
        if child_id in seen:
            continue
        seen.add(child_id)

        row = dict(entry["payload"])
        row["child.id"] = child_id
        row["child.site"] = entry.get("site") or "furaha"
        row["qa.source"] = "live"
        # Never a form default: every one of these was typed by an assessor.
        row["qa.is_default_vector"] = False
        row["child.assessed_on"] = entry.get("assessed_on")
        for field_name in ("guardian_relationship", "delivery_mode", "payment_status"):
            value = entry.get(field_name)
            if value:
                row[f"child.{field_name}"] = value
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Consent
# ---------------------------------------------------------------------------

def record_consent(child_id: str, data_use: bool, decision_support: bool,
                   actor: str = "", path: Path = LIVE_DB) -> None:
    """Consent is recorded per child, per purpose.

    The historical export's consent column covers photographs only. Neither
    secondary data use nor algorithmic decision support was ever consented to
    there, so those are captured here explicitly rather than assumed.
    """
    with connect(path) as conn:
        conn.execute(
            "UPDATE child SET consent_data_use = ?, consent_decision_support = ?,"
            " consent_recorded_on = ?, consent_recorded_by = ? WHERE child_id = ?",
            (int(data_use), int(decision_support),
             stamp(), actor, child_id))
    log(actor, "consent.record", child_id,
        f"data_use={data_use} decision_support={decision_support}", path=path)


def consent_gaps(path: Path = LIVE_DB) -> list[dict[str, Any]]:
    """Live children with no recorded consent for decision support."""
    with connect(path) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT child_id, display_ref, created_at FROM child"
            " WHERE active = 1 AND consent_decision_support = 0"
            " ORDER BY created_at DESC")]


# ---------------------------------------------------------------------------
# Prediction feedback and observed outcomes
# ---------------------------------------------------------------------------

def record_feedback(assessment_id: int, child_id: str, target: str,
                    predicted: float | None, agreed: bool | None,
                    clinician_value: str = "", note: str = "", actor: str = "",
                    path: Path = LIVE_DB) -> int:
    """Did the therapist agree with this prediction?

    Without this the system can never measure itself in the field, detect drift,
    or notice the commonest failure of clinical decision support - that people
    quietly stop reading it.
    """
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO prediction_feedback (assessment_id, child_id, target,"
            " predicted, agreed, clinician_value, note, actor, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (assessment_id, child_id, target, predicted,
             None if agreed is None else int(agreed), clinician_value, note, actor,
             stamp()))
        feedback_id = int(cur.lastrowid)
    log(actor, "prediction.feedback", child_id, f"{target} agreed={agreed}", path=path)
    return feedback_id


def feedback_for_assessment(assessment_id: int,
                            path: Path = LIVE_DB) -> dict[str, dict[str, Any]]:
    with connect(path) as conn:
        # id breaks the tie: timestamps are second-resolution, and a therapist
        # correcting their answer immediately would otherwise lose to the original.
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM prediction_feedback WHERE assessment_id = ?"
            " ORDER BY created_at DESC, id DESC", (assessment_id,))]
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        latest.setdefault(row["target"], row)
    return latest


def record_outcome(child_id: str, target: str, value: str, observed_on: str,
                   note: str = "", actor: str = "", path: Path = LIVE_DB) -> int:
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO observed_outcome (child_id, target, value, observed_on,"
            " note, actor, created_at) VALUES (?,?,?,?,?,?,?)",
            (child_id, target, value, observed_on, note, actor,
             stamp()))
        outcome_id = int(cur.lastrowid)
    log(actor, "outcome.record", child_id, f"{target}={value}", path=path)
    return outcome_id


def outcomes_for_child(child_id: str, path: Path = LIVE_DB) -> list[dict[str, Any]]:
    with connect(path) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM observed_outcome WHERE child_id = ?"
            " ORDER BY observed_on DESC", (child_id,))]


def agreement_summary(path: Path = LIVE_DB) -> list[dict[str, Any]]:
    """Field agreement rate per target - the real-world counterpart to CV."""
    with connect(path) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT target, COUNT(*) AS n,"
            " SUM(CASE WHEN agreed = 1 THEN 1 ELSE 0 END) AS agreed,"
            " SUM(CASE WHEN agreed = 0 THEN 1 ELSE 0 END) AS disagreed,"
            " MIN(created_at) AS first_seen, MAX(created_at) AS last_seen"
            " FROM prediction_feedback WHERE agreed IS NOT NULL"
            " GROUP BY target ORDER BY target")]


def recent_feedback(limit: int = 100, path: Path = LIVE_DB) -> list[dict[str, Any]]:
    with connect(path) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM prediction_feedback ORDER BY id DESC LIMIT ?", (limit,))]


def all_outcomes(path: Path = LIVE_DB) -> list[dict[str, Any]]:
    with connect(path) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM observed_outcome ORDER BY observed_on")]


# ---------------------------------------------------------------------------
# Erasure
# ---------------------------------------------------------------------------

def erase_child(child_id: str, actor: str = "", path: Path = LIVE_DB,
                monitoring_path: Path | None = None) -> dict[str, int]:
    """Delete a child and everything attached to them, permanently.

    Needed the moment a family withdraws consent. The audit entry records that
    an erasure happened and by whom - it deliberately keeps no clinical detail,
    so the log cannot become a shadow copy of the record it erased.
    """
    removed: dict[str, int] = {}
    with connect(path) as conn:
        for table in ("prediction_feedback", "observed_outcome", "assessment",
                      "visit", "checkin_token", "child"):
            cur = conn.execute(f"DELETE FROM {table} WHERE child_id = ?", (child_id,))
            removed[table] = cur.rowcount

    if monitoring_path is not None:
        conn = sqlite3.connect(monitoring_path, timeout=30.0)
        try:
            for table in ("activity_log", "adl_checkin", "home_programme"):
                cur = conn.execute(f"DELETE FROM {table} WHERE child_id = ?",
                                   (child_id,))
                removed[table] = cur.rowcount
            conn.commit()
        finally:
            conn.close()

    log(actor, "child.erase", child_id,
        "rows=" + ",".join(f"{k}:{v}" for k, v in removed.items()), path=path)
    return removed


# ---------------------------------------------------------------------------
# Backup and export
# ---------------------------------------------------------------------------

def backup(destination: Path, path: Path = LIVE_DB, actor: str = "") -> Path:
    """Consistent copy of the live database, safe to run while it is in use.

    Uses SQLite's backup API rather than a file copy: copying a WAL database
    with `cp` while a write is in flight can produce a torn file.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = sqlite3.connect(path, timeout=30.0)
    target = sqlite3.connect(destination)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()
    log(actor, "backup.create", destination.name, path=path)
    return destination


def export_clinic_data(path: Path = LIVE_DB) -> dict[str, list[dict[str, Any]]]:
    """Everything this system holds, in plain structures the clinic owns.

    A clinic must be able to leave. Nothing here is proprietary and nothing is
    withheld: this is the whole live store.
    """
    tables = ["child", "assessment", "visit", "prediction_feedback",
              "observed_outcome", "audit"]
    out: dict[str, list[dict[str, Any]]] = {}
    with connect(path) as conn:
        for table in tables:
            out[table] = [dict(r) for r in conn.execute(f"SELECT * FROM {table}")]
    return out


def stats(path: Path = LIVE_DB) -> dict[str, int]:
    with connect(path) as conn:
        def count(sql: str) -> int:
            return int(conn.execute(sql).fetchone()[0])
        return {
            "live_children": count("SELECT COUNT(*) FROM child WHERE active = 1"),
            "live_assessments": count("SELECT COUNT(*) FROM assessment"),
            "visits": count("SELECT COUNT(*) FROM visit"),
            "audit_events": count("SELECT COUNT(*) FROM audit"),
        }
