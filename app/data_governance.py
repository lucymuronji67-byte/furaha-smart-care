"""Data governance registers for retention, access reviews and data requests.

This module records governance decisions; it never silently deletes clinical data,
changes permissions, or treats a request as automatically legally valid.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from app import live

SCHEMA = """
CREATE TABLE IF NOT EXISTS retention_policy (
 id INTEGER PRIMARY KEY AUTOINCREMENT, record_category TEXT NOT NULL UNIQUE,
 retention_days INTEGER NOT NULL, basis TEXT NOT NULL, owner TEXT NOT NULL,
 active INTEGER NOT NULL DEFAULT 1, created_by TEXT NOT NULL, created_at TEXT NOT NULL,
 updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS governance_access_review (
 id INTEGER PRIMARY KEY AUTOINCREMENT, reviewer TEXT NOT NULL, scope TEXT NOT NULL,
 reviewed_on TEXT NOT NULL, findings TEXT NOT NULL DEFAULT '',
 action_required INTEGER NOT NULL DEFAULT 0, completed INTEGER NOT NULL DEFAULT 0,
 created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS governance_data_request (
 id INTEGER PRIMARY KEY AUTOINCREMENT, reference TEXT NOT NULL UNIQUE,
 request_type TEXT NOT NULL, subject_ref TEXT NOT NULL, received_on TEXT NOT NULL,
 due_on TEXT, status TEXT NOT NULL DEFAULT 'received', assigned_to TEXT NOT NULL,
 outcome_note TEXT NOT NULL DEFAULT '', created_by TEXT NOT NULL,
 created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS governance_disposition (
 id INTEGER PRIMARY KEY AUTOINCREMENT, record_category TEXT NOT NULL,
 record_ref TEXT NOT NULL, proposed_action TEXT NOT NULL,
 reason TEXT NOT NULL, approved_by TEXT, approved_at TEXT,
 status TEXT NOT NULL DEFAULT 'proposed', created_by TEXT NOT NULL,
 created_at TEXT NOT NULL, UNIQUE(record_category,record_ref)
);
CREATE INDEX IF NOT EXISTS idx_gov_request_status_due ON governance_data_request(status,due_on);
CREATE INDEX IF NOT EXISTS idx_gov_disposition_status ON governance_disposition(status,created_at);
"""

REQUEST_TYPES = {"access", "correction", "export", "restriction", "deletion", "other"}
REQUEST_STATUSES = {"received", "identity_check", "in_review", "fulfilled", "declined", "withdrawn"}
DISPOSITION_ACTIONS = {"retain", "archive", "review_for_deletion"}
DISPOSITION_STATUSES = {"proposed", "approved", "rejected", "completed"}


def init_db(path=None):
    with live.connect(path or live.LIVE_DB) as conn:
        conn.executescript(SCHEMA)


def _required(value: Any, field: str, limit: int = 300) -> str:
    result = str(value or "").strip()
    if not result or len(result) > limit:
        raise ValueError(f"{field} is required and must be at most {limit} characters")
    return result


def _date(value: str, field: str) -> str:
    try:
        return date.fromisoformat(str(value)).isoformat()
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD)") from None


def _now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def upsert_retention_policy(record_category: str, retention_days: int, basis: str,
                            owner: str, actor: str, path=None) -> int:
    category = _required(record_category, "record_category", 100).lower()
    days = int(retention_days)
    if not 1 <= days <= 36500:
        raise ValueError("retention_days must be between 1 and 36500")
    basis, owner, actor = (_required(basis, "basis", 1000),
                           _required(owner, "owner", 120),
                           _required(actor, "actor", 120))
    now, db = _now(), path or live.LIVE_DB
    with live.connect(db) as conn:
        conn.execute("""INSERT INTO retention_policy
            (record_category,retention_days,basis,owner,created_by,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?) ON CONFLICT(record_category) DO UPDATE SET
            retention_days=excluded.retention_days,basis=excluded.basis,
            owner=excluded.owner,active=1,updated_at=excluded.updated_at""",
            (category, days, basis, owner, actor, now, now))
        row = conn.execute("SELECT id FROM retention_policy WHERE record_category=?",
                           (category,)).fetchone()
    live.log(actor, "governance.retention_policy.upsert", category,
             f"retention_days={days}", path=db)
    return int(row["id"])


def list_retention_policies(active_only: bool = True, path=None) -> list[dict]:
    query = "SELECT * FROM retention_policy"
    if active_only:
        query += " WHERE active=1"
    query += " ORDER BY record_category"
    with live.connect(path or live.LIVE_DB) as conn:
        return [dict(row) for row in conn.execute(query)]


def record_access_review(reviewer: str, scope: str, reviewed_on: str,
                         findings: str = "", action_required: bool = False,
                         path=None) -> int:
    reviewer = _required(reviewer, "reviewer", 120)
    scope = _required(scope, "scope", 300)
    findings = str(findings or "").strip()
    if len(findings) > 3000:
        raise ValueError("findings must be at most 3000 characters")
    day, db = _date(reviewed_on, "reviewed_on"), path or live.LIVE_DB
    with live.connect(db) as conn:
        cur = conn.execute("""INSERT INTO governance_access_review
            (reviewer,scope,reviewed_on,findings,action_required,created_at)
            VALUES(?,?,?,?,?,?)""",
            (reviewer, scope, day, findings, int(bool(action_required)), _now()))
        review_id = int(cur.lastrowid)
    live.log(reviewer, "governance.access_review.record", f"review:{review_id}",
             f"action_required={bool(action_required)}", path=db)
    return review_id


def create_data_request(request_type: str, subject_ref: str, received_on: str,
                        assigned_to: str, created_by: str, due_on: str | None = None,
                        path=None) -> int:
    kind = _required(request_type, "request_type", 30).lower()
    if kind not in REQUEST_TYPES:
        raise ValueError("unsupported request_type")
    subject = _required(subject_ref, "subject_ref", 160)
    assignee, actor = _required(assigned_to, "assigned_to", 120), _required(created_by, "created_by", 120)
    received = _date(received_on, "received_on")
    due = _date(due_on, "due_on") if due_on else None
    if due and due < received:
        raise ValueError("due_on cannot be earlier than received_on")
    now, db = _now(), path or live.LIVE_DB
    with live.connect(db) as conn:
        cur = conn.execute("""INSERT INTO governance_data_request
            (reference,request_type,subject_ref,received_on,due_on,assigned_to,
             created_by,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?,?,?)""",
            (f"DR-{datetime.now():%Y%m%d}-{__import__('secrets').token_hex(3).upper()}",
             kind, subject, received, due, assignee, actor, now, now))
        request_id = int(cur.lastrowid)
        reference = conn.execute("SELECT reference FROM governance_data_request WHERE id=?",
                                 (request_id,)).fetchone()["reference"]
    live.log(actor, "governance.data_request.create", reference, kind, path=db)
    return request_id


def update_data_request(request_id: int, status: str, actor: str,
                        outcome_note: str = "", path=None) -> bool:
    status = _required(status, "status", 30).lower()
    if status not in REQUEST_STATUSES:
        raise ValueError("unsupported request status")
    actor = _required(actor, "actor", 120)
    note = str(outcome_note or "").strip()
    if len(note) > 3000:
        raise ValueError("outcome_note must be at most 3000 characters")
    db, now = path or live.LIVE_DB, _now()
    with live.connect(db) as conn:
        row = conn.execute("SELECT status,reference FROM governance_data_request WHERE id=?",
                           (int(request_id),)).fetchone()
        if row is None:
            return False
        if row["status"] in {"fulfilled", "declined", "withdrawn"} and status != row["status"]:
            raise ValueError("terminal data requests cannot be reopened")
        conn.execute("""UPDATE governance_data_request SET status=?,outcome_note=?,updated_at=?
                        WHERE id=?""", (status, note, now, int(request_id)))
    live.log(actor, "governance.data_request.update", row["reference"], status, path=db)
    return True


def list_data_requests(status: str | None = None, path=None) -> list[dict]:
    query, params = "SELECT * FROM governance_data_request", ()
    if status:
        status = _required(status, "status", 30).lower()
        if status not in REQUEST_STATUSES:
            raise ValueError("unsupported request status")
        query, params = query + " WHERE status=?", (status,)
    query += " ORDER BY received_on,id"
    with live.connect(path or live.LIVE_DB) as conn:
        return [dict(row) for row in conn.execute(query, params)]


def propose_disposition(record_category: str, record_ref: str, proposed_action: str,
                        reason: str, actor: str, path=None) -> int:
    category = _required(record_category, "record_category", 100).lower()
    ref = _required(record_ref, "record_ref", 180)
    action = _required(proposed_action, "proposed_action", 40).lower()
    if action not in DISPOSITION_ACTIONS:
        raise ValueError("unsupported proposed_action")
    reason, actor = _required(reason, "reason", 1500), _required(actor, "actor", 120)
    db, now = path or live.LIVE_DB, _now()
    with live.connect(db) as conn:
        cur = conn.execute("""INSERT INTO governance_disposition
            (record_category,record_ref,proposed_action,reason,created_by,created_at)
            VALUES(?,?,?,?,?,?)""", (category, ref, action, reason, actor, now))
        item_id = int(cur.lastrowid)
    live.log(actor, "governance.disposition.propose", f"disposition:{item_id}", action, path=db)
    return item_id


def decide_disposition(disposition_id: int, status: str, approver: str, path=None) -> bool:
    status = _required(status, "status", 20).lower()
    if status not in {"approved", "rejected"}:
        raise ValueError("disposition decision must be approved or rejected")
    approver = _required(approver, "approver", 120)
    db, now = path or live.LIVE_DB, _now()
    with live.connect(db) as conn:
        row = conn.execute("SELECT status FROM governance_disposition WHERE id=?",
                           (int(disposition_id),)).fetchone()
        if row is None:
            return False
        if row["status"] != "proposed":
            raise ValueError("only proposed dispositions can be decided")
        conn.execute("""UPDATE governance_disposition SET status=?,approved_by=?,approved_at=?
                        WHERE id=?""", (status, approver, now, int(disposition_id)))
    live.log(approver, "governance.disposition.decide", f"disposition:{disposition_id}",
             status, path=db)
    return True


def governance_summary(path=None) -> dict:
    with live.connect(path or live.LIVE_DB) as conn:
        requests = {row["status"]: int(row["n"]) for row in conn.execute(
            "SELECT status,COUNT(*) n FROM governance_data_request GROUP BY status")}
        return {
            "active_retention_policies": int(conn.execute(
                "SELECT COUNT(*) FROM retention_policy WHERE active=1").fetchone()[0]),
            "access_reviews": int(conn.execute(
                "SELECT COUNT(*) FROM governance_access_review").fetchone()[0]),
            "requests_by_status": requests,
            "proposed_dispositions": int(conn.execute(
                "SELECT COUNT(*) FROM governance_disposition WHERE status='proposed'").fetchone()[0]),
            "approved_dispositions": int(conn.execute(
                "SELECT COUNT(*) FROM governance_disposition WHERE status='approved'").fetchone()[0]),
        }


def overdue_data_requests(as_of: str | None = None, path=None) -> list[dict]:
    """List non-terminal data requests whose due date is before the cutoff.

    The response is a restricted operational worklist; callers must enforce
    administrator access before exposing subject references.
    """
    cutoff = _date(as_of, "as_of") if as_of else date.today().isoformat()
    terminal = tuple(sorted({"fulfilled", "declined", "withdrawn"}))
    placeholders = ",".join("?" for _ in terminal)
    query = (
        "SELECT id,reference,request_type,subject_ref,received_on,due_on,status,"
        "assigned_to,created_by,created_at,updated_at "
        "FROM governance_data_request "
        f"WHERE due_on IS NOT NULL AND due_on < ? AND status NOT IN ({placeholders}) "
        "ORDER BY due_on,id"
    )
    with live.connect(path or live.LIVE_DB) as conn:
        rows = conn.execute(query, (cutoff, *terminal)).fetchall()
    return [dict(row) for row in rows]
