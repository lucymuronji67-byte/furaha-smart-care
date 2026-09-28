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

from asyncio import log
import hashlib
import json
import secrets
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from app.clock import days_since as _days_since, stamp, today
from app.paths import db_path
from otsupport import schema

# Redirectable so a test run can never write to a real clinic database.
LIVE_DB = db_path("live.sqlite3")

SCHEMA = """
CREATE TABLE IF NOT EXISTS child (
    child_id                 TEXT PRIMARY KEY,
    child_name               TEXT,
    display_ref              TEXT,
    site                     TEXT NOT NULL DEFAULT 'furaha',
    date_of_birth            TEXT,
    sex                      TEXT,
    guardian_relationship    TEXT,
    guardian_phone           TEXT,
    delivery_mode            TEXT,
    payment_status           TEXT,
    created_at               TEXT NOT NULL,
    created_by               TEXT,
    active                   INTEGER NOT NULL DEFAULT 1,
    consent_data_use         INTEGER NOT NULL DEFAULT 0,
    consent_decision_support INTEGER NOT NULL DEFAULT 0,
    consent_recorded_on      TEXT,
    consent_recorded_by      TEXT,
    call_status              TEXT NOT NULL DEFAULT 'needs_call',
    call_needed              INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS visit (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id      TEXT NOT NULL,
    visited_on    TEXT NOT NULL,
    kind          TEXT NOT NULL DEFAULT 'therapy',
    attended      INTEGER NOT NULL DEFAULT 1,
    status        TEXT NOT NULL DEFAULT 'attended',
    note          TEXT,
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
CHILD_EXTRA_COLUMNS = {
    "child_name": "TEXT",
    "guardian_phone": "TEXT",
    "age": "TEXT",
    "severity": "TEXT",
    "diagnosis": "TEXT",
}
VISIT_COLUMNS = {
    "status": "TEXT NOT NULL DEFAULT 'attended'",
}
def init_db(path: Path = LIVE_DB) -> None:
    with connect(path) as conn:
        conn.executescript(SCHEMA)

        # Add columns needed by newer versions without rebuilding
        # the database or deleting existing clinic records.

        # Child table migrations
        existing_child = {
            r["name"]
            for r in conn.execute("PRAGMA table_info(child)")
        }

        for column, definition in {
            **CONSENT_COLUMNS,
            **CHILD_EXTRA_COLUMNS,
            "call_status": "TEXT NOT NULL DEFAULT 'needs_call'",
            "call_needed": "INTEGER NOT NULL DEFAULT 0",
        }.items():
            if column not in existing_child:
                conn.execute(
                    f"ALTER TABLE child ADD COLUMN {column} {definition}"
                )

        # Visit table migrations
        existing_visit = {
            r["name"]
            for r in conn.execute("PRAGMA table_info(visit)")
        }

        for column, definition in VISIT_COLUMNS.items():
            if column not in existing_visit:
                conn.execute(
                    f"ALTER TABLE visit ADD COLUMN {column} {definition}"
                )
# ---------------------------------------------------------------------------
# Identifiers
# ---------------------------------------------------------------------------
def new_child_id(display_ref: str = "", path: Path = LIVE_DB) -> str:
    """Create a pseudonymous child ID using the clinic reference prefix."""

    allowed_prefixes = (
        "FCLA",
        "FCKOR",
        "FCLO",
        "FCLON",
        "FCMK",
        "FCME",
        "GS",
    )

    prefix = "FCME"

    for allowed in allowed_prefixes:
        if display_ref.upper().startswith(allowed + "/"):
            prefix = allowed
            break

    with connect(path) as conn:
        while True:
            candidate = prefix + "-" + secrets.token_hex(5).upper()

            exists = conn.execute(
                "SELECT 1 FROM child WHERE child_id = ?",
                (candidate,),
            ).fetchone()

            if not exists:
                return candidate

# ---------------------------------------------------------------------------
# Children and assessments
def register_child(
    display_ref: str = "",
    child_name: str = "",
    age: str = "",
    severity: str = "",
    diagnosis: str = "",
    date_of_birth: str | None = None,
    sex: str | None = None,
    guardian_relationship: str = "",
    guardian_phone: str = "",
    delivery_mode: str = "",
    payment_status: str = "",
    site: str = "furaha",
    actor: str = "",
    path: Path = LIVE_DB,
) -> str:
    child_id = new_child_id(display_ref, path)

    with connect(path) as conn:
        conn.execute(
            """
            INSERT INTO child (
                child_id,
                child_name,
                display_ref,
                site,
                age,
                severity,
                diagnosis,
                date_of_birth,
                sex,
                guardian_relationship,
                guardian_phone,
                delivery_mode,
                payment_status,
                created_at,
                created_by
            )
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                child_id,
                child_name,
                display_ref,
                site,
                age,
                severity,
                diagnosis,
                date_of_birth,
                sex,
                guardian_relationship,
                guardian_phone,
                delivery_mode,
                payment_status,
                stamp(),
                actor,
            ),
        )

    log(
        actor,
        "child.register",
        child_id,
        f"ref={display_ref}",
        path=path,
    )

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


def monitoring_snapshot(path: Path = LIVE_DB) -> dict[str, dict[str, Any]]:
    """Fetch the monitoring inputs for every active child in three queries.

    Dashboard and triage must not open a new SQLite connection for every
    child.  Keeping this aggregation here makes those pages scale with the
    database, rather than with the number of children on the caseload.
    """
    with connect(path) as conn:
        children = [dict(row) for row in conn.execute(
            "SELECT * FROM child WHERE active = 1 ORDER BY created_at DESC"
        )]
        visits = {
            row["child_id"]: dict(row)
            for row in conn.execute("""
                SELECT child_id,
                    SUM(status = 'attended') AS attended,
                    SUM(status = 'missed') AS missed,
                    SUM(status = 'planned') AS planned,
                    SUM(status = 'cancelled') AS cancelled,
                    MAX(CASE WHEN status = 'attended' THEN visited_on END) AS last_attended
                FROM visit GROUP BY child_id
            """)
        }
        assessments = [dict(row) for row in conn.execute("""
            SELECT child_id, payload, predictions
            FROM assessment
            ORDER BY child_id, assessed_on ASC, id ASC
        """)]

    histories: dict[str, list[dict[str, Any]]] = {}
    for assessment in assessments:
        assessment["payload"] = json.loads(assessment["payload"] or "{}")
        assessment["predictions"] = json.loads(assessment["predictions"] or "[]")
        history = histories.setdefault(assessment["child_id"], [])
        history.append(assessment)
        if len(history) > 2:
            del history[0]

    return {
        child["child_id"]: {
            "child": child,
            "history": histories.get(child["child_id"], []),
            "summary": visits.get(child["child_id"], {}),
            "last_attended": visits.get(child["child_id"], {}).get("last_attended"),
        }
        for child in children
    }


def set_call_status(child_id: str, status: str, actor: str = "", path: Path = LIVE_DB) -> None:
    normalized = str(status or "needs_call").strip().lower()
    if normalized not in {"needs_call", "done"}:
        normalized = "needs_call"

    with connect(path) as conn:
        conn.execute(
            "UPDATE child SET call_status = ?, call_needed = ? WHERE child_id = ?",
            (normalized, 1 if normalized == "needs_call" else 0, child_id),
        )
    log(actor, "child.call_flag", child_id, f"call_status={normalized}", path=path)


def update_child_date_of_birth(
    child_id: str,
    date_of_birth: str | None,
    actor: str = "",
    path: Path = LIVE_DB,
) -> bool:
    """Update the date of birth for an existing child."""

    with connect(path) as conn:
        cur = conn.execute(
            "UPDATE child SET date_of_birth = ? WHERE child_id = ?",
            (date_of_birth or None, child_id),
        )
        updated = cur.rowcount > 0

    if updated:
        log(
            actor,
            "child.date_of_birth.update",
            child_id,
            f"date_of_birth={date_of_birth or ''}",
            path=path,
        )

    return updated


def set_call_needed_flag(child_id: str, value: bool, actor: str = "", path: Path = LIVE_DB) -> None:
    set_call_status(child_id, "needs_call" if value else "done", actor=actor, path=path)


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


def update_assessment(
    assessment_id: int,
    child_id: str,
    payload: dict[str, Any],
    predictions: list[dict] | None = None,
    assessed_on: str | None = None,
    assessed_by: str = "",
    notes: str = "",
    path: Path = LIVE_DB,
) -> bool:
    """Update an existing assessment without creating a new record."""

    with connect(path) as conn:
        cur = conn.execute(
            "UPDATE assessment SET "
            "assessed_on = ?, assessed_by = ?, payload = ?, "
            "predictions = ?, notes = ? "
            "WHERE id = ? AND child_id = ?",
            (
                assessed_on or today().isoformat(),
                assessed_by,
                json.dumps(payload),
                json.dumps(predictions or []),
                notes,
                assessment_id,
                child_id,
            ),
        )
        updated = cur.rowcount > 0

    if updated:
        log(
            assessed_by,
            "assessment.update",
            child_id,
            f"id={assessment_id}",
            path=path,
        )

    return updated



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
def record_visit(
    child_id: str,
    visited_on: str,
    kind: str = "therapy",
    attended: bool = True,
    note: str = "",
    actor: str = "",
    status: str | None = None,
    path: Path = LIVE_DB,
) -> int:
    if status is None:
        status = "attended" if attended else "missed"

    if status not in {"planned", "attended", "missed", "cancelled"}:
        raise ValueError(f"Invalid visit status: {status}")

    attended_value = 1 if status == "attended" else 0

    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO visit "
            "(child_id, visited_on, kind, attended, status, note, created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                child_id,
                visited_on,
                kind,
                attended_value,
                status,
                note,
                stamp(),
            ),
        )
        visit_id = int(cur.lastrowid)

    log(
        actor,
        "visit.record",
        child_id,
        f"{visited_on} status={status}",
        path=path,
    )

    return visit_id
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO visit (child_id, visited_on, kind, attended, note, created_at)"
            " VALUES (?,?,?,?,?,?)",
            (child_id, visited_on, kind, int(attended), note,
             stamp()))
        visit_id = int(cur.lastrowid)
    log(actor, "visit.record", child_id, f"{visited_on} attended={attended}", path=path)
    return visit_id
def upcoming_sessions(
    child_id: str,
    limit: int = 10,
    path: Path = LIVE_DB,
) -> list[dict[str, Any]]:
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT * FROM visit "
            "WHERE child_id = ? "
            "AND status = 'planned' "
            "AND visited_on >= ? "
            "ORDER BY visited_on ASC "
            "LIMIT ?",
            (child_id, today().isoformat(), limit),
        ).fetchall()

    return [dict(r) for r in rows]


def recent_sessions(
    child_id: str,
    limit: int = 20,
    path: Path = LIVE_DB,
) -> list[dict[str, Any]]:
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT * FROM visit "
            "WHERE child_id = ? "
            "AND status IN ('attended', 'missed', 'cancelled') "
            "ORDER BY visited_on DESC, id DESC "
            "LIMIT ?",
            (child_id, limit),
        ).fetchall()

    return [dict(r) for r in rows]


def session_summary(
    child_id: str,
    path: Path = LIVE_DB,
) -> dict[str, Any]:
    with connect(path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN status = 'attended' THEN 1 ELSE 0 END) AS attended,
                SUM(CASE WHEN status = 'missed' THEN 1 ELSE 0 END) AS missed,
                SUM(CASE WHEN status = 'planned' THEN 1 ELSE 0 END) AS planned,
                SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled
            FROM visit
            WHERE child_id = ?
            """,
            (child_id,),
        ).fetchone()

    return {
        "total": int(row["total"] or 0),
        "attended": int(row["attended"] or 0),
        "missed": int(row["missed"] or 0),
        "planned": int(row["planned"] or 0),
        "cancelled": int(row["cancelled"] or 0),
    }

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

# Caregiver check-in tokens
# ---------------------------------------------------------------------------

def create_checkin_token(
    child_id: str,
    label: str = "",
    actor: str = "",
    path: Path = LIVE_DB,
) -> str:
    """A caregiver-facing link that needs no account.

    A parent with a shared phone and patchy data cannot be asked to hold a
    password. The token is per-child, revocable, and grants only the ability to
    log that child's home programme - never to read the clinical record."""
    token = secrets.token_urlsafe(24)

    with connect(path) as conn:
        conn.execute(
            "INSERT INTO checkin_token (token, child_id, label, created_at) "
            "VALUES (?,?,?,?)",
            (token, child_id, label, stamp()),
        )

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
def export_all_children_excel(destination, path: Path = LIVE_DB) -> Path:
    """Export all live children and their related records to one Excel workbook."""

    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment
    from openpyxl.utils import get_column_letter

    destination = Path(destination) if isinstance(destination, (str, Path)) else destination

    if isinstance(destination, Path):
        destination.parent.mkdir(parents=True, exist_ok=True)

    with connect(path) as conn:
        children = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM child "
                "WHERE active = 1 "
                "ORDER BY created_at ASC"
            )
        ]

        assessments = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM assessment "
                "ORDER BY child_id, assessed_on ASC, id ASC"
            )
        ]

        assessed_child_ids = {
            row.get("child_id")
            for row in assessments
            if row.get("child_id")
        }

        children = [
            child for child in children
            if child.get("child_id") in assessed_child_ids
        ]

        visits = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM visit "
                "ORDER BY child_id, visited_on ASC, id ASC"
            )
            if row["child_id"] in assessed_child_ids
        ]

        feedback = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM prediction_feedback "
                "ORDER BY child_id, created_at ASC, id ASC"
            )
            if row["child_id"] in assessed_child_ids
        ]

        outcomes = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM observed_outcome "
                "ORDER BY child_id, observed_on ASC"
            )
            if row["child_id"] in assessed_child_ids
        ]

    def domain_mean(payload: dict[str, Any], domain: str) -> float | None:
        values: list[float] = []
        for item in schema.PERFORMANCE_DOMAINS.get(domain, []):
            column = schema.perf_col(domain, item)
            value = payload.get(column)
            if value is None:
                continue
            try:
                values.append(float(value))
            except (TypeError, ValueError):
                continue
        if not values:
            return None
        return sum(values) / len(values)

    def achievement_status(value: Any) -> str:
        if value is None:
            return "Not Assessed"
        if isinstance(value, bool):
            return "Achieved" if value else "Not Achieved"
        if isinstance(value, (int, float)):
            if float(value) > 0:
                return "Achieved"
            if float(value) == 0:
                return "Not Achieved"
            return "Not Assessed"
        text = str(value).strip().lower()
        if not text:
            return "Not Assessed"
        if text in {"na", "n/a", "not assessed", "not_assessed", "unknown", "unassessed"}:
            return "Not Assessed"
        if text in {"achieved", "independent", "yes", "true", "full", "good", "normal", "past midline", "completed"}:
            return "Achieved"
        if any(token in text for token in ["not achieved", "not achieved ", "not walking", "not sitting", "not standing", "not rolling", "partial", "with support", "half way", "average", "moderate", "poor", "needs prompting", "with assistance", "still on diapers", "dependent", "depedent", "unable", "over responsive", "under responsive", "hypoactive", "hyperactive", "over stimulated", "under stimulated", "hypo sensitive", "hyper sensitive"]):
            return "Not Achieved"
        if text in {"no", "0", "false", "not"}:
            return "Not Achieved"
        return "Achieved" if text in {"yes", "y", "1", "true", "full", "good"} else "Not Assessed"

    def flatten_records(records):
        flattened = []

        for record in records:
            row = {}

            for key, value in record.items():
                if key in {"payload", "predictions"}:
                    continue

                row[key] = value

            payload = record.get("payload")
            predictions = record.get("predictions")

            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except Exception:
                    payload = {}

            if isinstance(predictions, str):
                try:
                    predictions = json.loads(predictions)
                except Exception:
                    predictions = []

            if isinstance(payload, dict):
                for key, value in payload.items():
                    row[f"assessment_{key}"] = value
                    if key.startswith("perf."):
                        row[f"assessment_status.{key.split('perf.', 1)[1]}"] = achievement_status(value)
                    if key.startswith("adl."):
                        row[f"assessment_adl_status.{key.split('adl.', 1)[1]}"] = achievement_status(value)
                for domain in ("gross_motor", "fine_motor", "sensory"):
                    row[domain] = domain_mean(payload, domain)

            if isinstance(predictions, list):
                for index, prediction in enumerate(predictions, start=1):
                    if isinstance(prediction, dict):
                        for key, value in prediction.items():
                            if key == "contributions":
                                continue
                            row[f"prediction_{index}_{key}"] = value
                    else:
                        row[f"prediction_{index}"] = prediction

            flattened.append(row)

        return flattened

    wb = Workbook()

    child_columns = [
        "child_id",
        "display_ref",
        "date_of_birth",
        "sex",
        "guardian_relationship",
        "guardian_phone",
        "delivery_mode",
        "payment_status",
        "age",
        "gross_motor_head_control",
        "gross_motor_trunk_stability",
        "gross_motor_rolling_over",
        "gross_motor_sitting",
        "gross_motor_crawling",
        "gross_motor_standing",
        "gross_motor_walking",
        "fine_motor_eye_tracking",
        "fine_motor_eye_hand_coordination",
        "fine_motor_bilateral_hand_use",
        "fine_motor_grasp",
        "fine_motor_manipulation",
        "fine_motor_release",
        "fine_motor_muscle_tone",
        "sensory_auditory",
        "sensory_vestibular",
        "sensory_visual",
        "sensory_tactile",
        "intake_assessed_on",
        "intake_assessed_by",
        "intake_notes",
        "latest_reassessment_on",
        "latest_reassessment_by",
        "latest_reassessment_notes",
        "created_by",
    ]

    performance_columns = [
        "gross_motor",
        "fine_motor",
        "sensory",
    ]
    explicit_performance_items = [
        "head_control",
        "trunk_stability",
        "rolling_over",
        "sitting",
        "crawling",
        "standing",
        "walking",
        "eye_tracking",
        "eye_hand_coordination",
        "bilateral_hand_use",
        "grasp",
        "manipulation",
        "release",
        "muscle_tone",
        "auditory",
        "vestibular",
        "visual",
        "tactile",
    ]
    adl_columns = [
        "feeding",
        "dressing",
        "toileting",
        "hygiene",
        "communication",
        "play_leisure",
        "school",
    ]
    preferred_order = [
        "id",
        "child_id",
        "assessed_on",
        "assessed_by",
        "notes",
        "created_at",
    ]

    # ---------------------------------------------------------
    # All Children
    # ---------------------------------------------------------
    child_ws = wb.active
    child_ws.title = "All Children"

    child_rows = []

    for child in children:
        row = dict(child)

        # Keep a single child identifier; the export was previously duplicating
        # the same ID under both child_id and Child_ID in the workbook.
        row["child_id"] = child.get("child_id")

        # Add the intake/reassessment summary columns that clinicians expect in the
        # child-level export sheet.
        assessment_rows_for_child = [
            assessment for assessment in assessments
            if assessment.get("child_id") == child.get("child_id")
        ]
        assessment_rows_for_child.sort(
            key=lambda item: (str(item.get("assessed_on") or ""), int(item.get("id") or 0))
        )

        intake = assessment_rows_for_child[0] if assessment_rows_for_child else {}
        latest = assessment_rows_for_child[-1] if assessment_rows_for_child else {}

        form_group = {
            "gross_motor": [
                "head_control",
                "trunk_stability",
                "rolling_over",
                "sitting",
                "crawling",
                "standing",
                "walking",
            ],
            "fine_motor": [
                "eye_tracking",
                "eye_hand_coordination",
                "bilateral_hand_use",
                "grasp",
                "manipulation",
                "release",
                "muscle_tone",
            ],
            "sensory": [
                "auditory",
                "vestibular",
                "visual",
                "tactile",
            ],
        }

        if intake:
            intake_payload = intake.get("payload") or {}
            if isinstance(intake_payload, str):
                try:
                    intake_payload = json.loads(intake_payload)
                except Exception:
                    intake_payload = {}
            row["gross_motor"] = domain_mean(intake_payload, "gross_motor")
            row["fine_motor"] = domain_mean(intake_payload, "fine_motor")
            row["sensory"] = domain_mean(intake_payload, "sensory")
            for domain, items in form_group.items():
                for item in items:
                    key = f"perf.{domain}.{item}"
                    row[f"{domain}_{item}"] = achievement_status(intake_payload.get(key))
        else:
            row["gross_motor"] = ""
            row["fine_motor"] = ""
            row["sensory"] = ""
            for domain, items in form_group.items():
                for item in items:
                    row[f"{domain}_{item}"] = "Not Assessed"

        row["intake_assessed_on"] = intake.get("assessed_on", "")
        row["intake_assessed_by"] = intake.get("assessed_by", "")
        row["intake_notes"] = intake.get("notes", "")
        row["latest_reassessment_on"] = latest.get("assessed_on", "")
        row["latest_reassessment_by"] = latest.get("assessed_by", "")
        row["latest_reassessment_notes"] = latest.get("notes", "")

        # Explicitly remove possible identifying name fields.
        for key in list(row.keys()):
            if key.lower() in {
                "name",
                "first_name",
                "last_name",
                "child_name",
                "childsname_first",
                "childsname_last",
                "child_id_alias",
                "child_id_legacy",
                "child_id_display",
            }:
                row.pop(key, None)


        ordered = {}

        for key in child_columns:
            ordered[key] = row.get(key, "")

        child_rows.append(ordered)

    if child_rows:
        columns = []
        for key in child_columns:
            if any(key in row for row in child_rows):
                columns.append(key)
        for row in child_rows:
            for key in row:
                if key not in columns:
                    columns.append(key)

        child_ws.append(columns)

        for row in child_rows:
            child_ws.append(
                [row.get(column, "") for column in columns]
            )
    else:
        child_ws.append(["No children recorded"])

    # ---------------------------------------------------------
    # Assessments
    # ---------------------------------------------------------
    assessment_ws = wb.create_sheet("Assessments")

    assessment_rows = flatten_records(assessments)

    if assessment_rows:
        columns = []
        for key in preferred_order:
            if any(key in row for row in assessment_rows):
                columns.append(key)
        for key in performance_columns:
            if any(key in row for row in assessment_rows):
                columns.append(key)
        for item in explicit_performance_items:
            key = f"assessment_perf.{item}"
            if any(key in row for row in assessment_rows):
                columns.append(key)
            status_key = f"assessment_status.{item}"
            if any(status_key in row for row in assessment_rows):
                columns.append(status_key)
        for item in adl_columns:
            key = f"assessment_adl.{item}"
            if any(key in row for row in assessment_rows):
                columns.append(key)
            status_key = f"assessment_adl_status.{item}"
            if any(status_key in row for row in assessment_rows):
                columns.append(status_key)
        for row in assessment_rows:
            for key in row:
                if key not in columns and key.startswith("assessment_"):
                    columns.append(key)
        for row in assessment_rows:
            for key in row:
                if key not in columns and key in {"gross_motor", "fine_motor", "sensory"}:
                    columns.append(key)
        for row in assessment_rows:
            for key in row:
                if key not in columns:
                    columns.append(key)

        assessment_ws.append(columns)

        for row in assessment_rows:
            assessment_ws.append(
                [row.get(column, "") for column in columns]
            )
    else:
        assessment_ws.append(["No assessments recorded"])

    # ---------------------------------------------------------
    # Therapy Visits
    # ---------------------------------------------------------
    visit_ws = wb.create_sheet("Therapy Visits")

    if visits:
        columns = []

        for row in visits:
            for key in row:
                if key not in columns:
                    columns.append(key)

        visit_ws.append(columns)

        for row in visits:
            visit_ws.append(
                [row.get(column, "") for column in columns]
            )
    else:
        visit_ws.append(["No therapy visits recorded"])

    # ---------------------------------------------------------
    # Prediction Feedback
    # ---------------------------------------------------------
    feedback_ws = wb.create_sheet("Prediction Feedback")

    if feedback:
        columns = []

        for row in feedback:
            for key in row:
                if key not in columns:
                    columns.append(key)

        feedback_ws.append(columns)

        for row in feedback:
            feedback_ws.append(
                [row.get(column, "") for column in columns]
            )
    else:
        feedback_ws.append(["No prediction feedback recorded"])

    # ---------------------------------------------------------
    # Observed Outcomes
    # ---------------------------------------------------------
    outcome_ws = wb.create_sheet("Observed Outcomes")

    if outcomes:
        columns = []

        for row in outcomes:
            for key in row:
                if key not in columns:
                    columns.append(key)

        outcome_ws.append(columns)

        for row in outcomes:
            outcome_ws.append(
                [row.get(column, "") for column in columns]
            )
    else:
        outcome_ws.append(["No observed outcomes recorded"])

    # ---------------------------------------------------------
    # Formatting
    # ---------------------------------------------------------
    for sheet in wb.worksheets:
        sheet.freeze_panes = "A2"

        for cell in sheet[1]:
            cell.font = Font(bold=True)
            cell.alignment = Alignment(
                horizontal="center",
                vertical="center",
                wrap_text=True,
            )

        for column_cells in sheet.columns:
            max_length = 0

            for cell in column_cells:
                try:
                    max_length = max(
                        max_length,
                        len(str(cell.value or ""))
                    )
                except Exception:
                    pass

            width = min(max(max_length + 2, 12), 45)

            sheet.column_dimensions[
                get_column_letter(column_cells[0].column)
            ].width = width

    wb.save(destination)

    return destination
