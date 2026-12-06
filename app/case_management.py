"""Case management services for referrals, consent, care teams and reviews.

This module records operational decisions; it does not make clinical decisions.
Sensitive narrative fields are deliberately bounded, and every state-changing
operation is attributed to an authenticated actor in the application audit log.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from app import live

SCHEMA = """
CREATE TABLE IF NOT EXISTS case_referral (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id TEXT NOT NULL,
    referred_by TEXT NOT NULL,
    referral_source TEXT NOT NULL,
    reason TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'routine',
    status TEXT NOT NULL DEFAULT 'received',
    received_on TEXT NOT NULL,
    due_on TEXT,
    assigned_to TEXT,
    decision_note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS case_team_member (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id TEXT NOT NULL,
    username TEXT NOT NULL,
    responsibility TEXT NOT NULL,
    starts_on TEXT NOT NULL,
    ends_on TEXT,
    active INTEGER NOT NULL DEFAULT 1,
    assigned_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(child_id, username, responsibility, starts_on)
);
CREATE TABLE IF NOT EXISTS case_consent (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id TEXT NOT NULL,
    consent_type TEXT NOT NULL,
    decision TEXT NOT NULL,
    granted_by TEXT NOT NULL,
    recorded_by TEXT NOT NULL,
    effective_on TEXT NOT NULL,
    expires_on TEXT,
    withdrawn_on TEXT,
    scope_note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS case_review (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id TEXT NOT NULL,
    review_type TEXT NOT NULL,
    reviewed_on TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    summary TEXT NOT NULL,
    actions TEXT NOT NULL DEFAULT '',
    next_review_on TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS case_incident (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id TEXT NOT NULL,
    category TEXT NOT NULL,
    occurred_on TEXT NOT NULL,
    reported_on TEXT NOT NULL,
    reported_by TEXT NOT NULL,
    severity TEXT NOT NULL,
    immediate_action TEXT NOT NULL,
    follow_up TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open',
    closed_on TEXT,
    closed_by TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_referral_child_status ON case_referral(child_id,status);
CREATE INDEX IF NOT EXISTS idx_referral_due ON case_referral(status,due_on);
CREATE INDEX IF NOT EXISTS idx_team_child_active ON case_team_member(child_id,active);
CREATE INDEX IF NOT EXISTS idx_consent_child_type ON case_consent(child_id,consent_type,effective_on);
CREATE INDEX IF NOT EXISTS idx_review_child_date ON case_review(child_id,reviewed_on);
CREATE INDEX IF NOT EXISTS idx_incident_child_status ON case_incident(child_id,status);
"""

REFERRAL_STATUSES = {"received", "screening", "accepted", "waitlisted", "declined", "closed"}
REFERRAL_PRIORITIES = {"routine", "soon", "urgent"}
CONSENT_DECISIONS = {"granted", "refused", "withdrawn"}
INCIDENT_SEVERITIES = {"low", "moderate", "high", "critical"}
INCIDENT_STATUSES = {"open", "investigating", "actioned", "closed"}


def init_db(path=None) -> None:
    """Create case-management tables in the live clinical database."""
    with live.connect(path or live.LIVE_DB) as conn:
        conn.executescript(SCHEMA)


def _text(value: Any, field: str, limit: int = 500) -> str:
    result = str(value or "").strip()
    if not result:
        raise ValueError(f"{field} is required")
    if len(result) > limit:
        raise ValueError(f"{field} must be at most {limit} characters")
    return result


def _date(value: str, field: str) -> str:
    try:
        return date.fromisoformat(str(value)).isoformat()
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD)") from None


def _child(child_id: str, path) -> str:
    value = _text(child_id, "child_id", 120)
    if live.get_child(value, path=path) is None:
        raise ValueError("child record does not exist")
    return value


def _actor(value: str) -> str:
    return _text(value, "actor", 120)


def _audit(actor: str, action: str, child_id: str, detail: str, path) -> None:
    live.log(actor, action, child_id, detail[:1000], path=path)


def create_referral(
    child_id: str, referred_by: str, referral_source: str, reason: str,
    received_on: str, actor: str, priority: str = "routine",
    due_on: str | None = None, assigned_to: str | None = None, path=None,
) -> int:
    """Register a referral without silently accepting unknown children."""
    db = path or live.LIVE_DB
    child_id = _child(child_id, db)
    referrer = _text(referred_by, "referred_by", 120)
    source = _text(referral_source, "referral_source", 120)
    reason = _text(reason, "reason", 2000)
    actor = _actor(actor)
    received = _date(received_on, "received_on")
    due = _date(due_on, "due_on") if due_on else None
    if due and due < received:
        raise ValueError("due_on cannot be earlier than received_on")
    if priority not in REFERRAL_PRIORITIES:
        raise ValueError("invalid referral priority")
    assigned = str(assigned_to or "").strip()[:120]
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            """INSERT INTO case_referral
            (child_id,referred_by,referral_source,reason,priority,status,
             received_on,due_on,assigned_to,created_at,updated_at)
            VALUES(?,?,?,?,?,'received',?,?,?,?,?)""",
            (child_id, referrer, source, reason, priority, received, due,
             assigned, now, now),
        )
        referral_id = int(cur.lastrowid)
    _audit(actor, "case_referral.create", child_id, f"referral_id={referral_id}", db)
    return referral_id


def update_referral(
    referral_id: int, status: str, actor: str, decision_note: str = "",
    assigned_to: str | None = None, path=None,
) -> bool:
    """Move a referral through its explicit workflow and retain an audit trail."""
    db = path or live.LIVE_DB
    if status not in REFERRAL_STATUSES:
        raise ValueError("invalid referral status")
    actor = _actor(actor)
    note = str(decision_note or "").strip()
    if len(note) > 2000:
        raise ValueError("decision_note must be at most 2000 characters")
    assigned = str(assigned_to or "").strip()[:120]
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        row = conn.execute("SELECT child_id,status FROM case_referral WHERE id=?",
                           (int(referral_id),)).fetchone()
        if row is None:
            return False
        conn.execute(
            """UPDATE case_referral SET status=?,decision_note=?,
               assigned_to=CASE WHEN ?='' THEN assigned_to ELSE ? END,updated_at=?
               WHERE id=?""",
            (status, note, assigned, assigned, now, int(referral_id)),
        )
    _audit(actor, "case_referral.update", row["child_id"],
           f"referral_id={referral_id}; {row['status']}->{status}", db)
    return True


def list_referrals(child_id: str, status: str | None = None, path=None) -> list[dict]:
    db = path or live.LIVE_DB
    child_id = _child(child_id, db)
    if status is not None and status not in REFERRAL_STATUSES:
        raise ValueError("invalid referral status")
    query = "SELECT * FROM case_referral WHERE child_id=?"
    params: list[Any] = [child_id]
    if status:
        query += " AND status=?"
        params.append(status)
    query += " ORDER BY received_on DESC,id DESC"
    with live.connect(db) as conn:
        return [dict(row) for row in conn.execute(query, params)]


def assign_team_member(
    child_id: str, username: str, responsibility: str, starts_on: str,
    assigned_by: str, ends_on: str | None = None, path=None,
) -> int:
    """Assign a named care-team responsibility for a bounded date interval."""
    db = path or live.LIVE_DB
    child_id = _child(child_id, db)
    username = _text(username, "username", 120)
    responsibility = _text(responsibility, "responsibility", 120)
    start = _date(starts_on, "starts_on")
    end = _date(ends_on, "ends_on") if ends_on else None
    if end and end < start:
        raise ValueError("ends_on cannot be earlier than starts_on")
    actor = _actor(assigned_by)
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            """INSERT INTO case_team_member
            (child_id,username,responsibility,starts_on,ends_on,assigned_by,created_at)
            VALUES(?,?,?,?,?,?,?)""",
            (child_id, username, responsibility, start, end, actor, now),
        )
        member_id = int(cur.lastrowid)
    _audit(actor, "case_team.assign", child_id, f"team_member_id={member_id}", db)
    return member_id


def end_team_assignment(member_id: int, ended_on: str, actor: str, path=None) -> bool:
    db = path or live.LIVE_DB
    ended = _date(ended_on, "ended_on")
    actor = _actor(actor)
    with live.connect(db) as conn:
        row = conn.execute(
            "SELECT child_id,starts_on,active FROM case_team_member WHERE id=?",
            (int(member_id),),
        ).fetchone()
        if row is None or not row["active"]:
            return False
        if ended < row["starts_on"]:
            raise ValueError("ended_on cannot be earlier than starts_on")
        conn.execute(
            "UPDATE case_team_member SET active=0,ends_on=? WHERE id=?",
            (ended, int(member_id)),
        )
    _audit(actor, "case_team.end", row["child_id"], f"team_member_id={member_id}", db)
    return True


def list_team(child_id: str, active_only: bool = True, path=None) -> list[dict]:
    db = path or live.LIVE_DB
    child_id = _child(child_id, db)
    query = "SELECT * FROM case_team_member WHERE child_id=?"
    params: list[Any] = [child_id]
    if active_only:
        query += " AND active=1"
    query += " ORDER BY starts_on DESC,id DESC"
    with live.connect(db) as conn:
        return [dict(row) for row in conn.execute(query, params)]


def record_consent(
    child_id: str, consent_type: str, decision: str, granted_by: str,
    recorded_by: str, effective_on: str, expires_on: str | None = None,
    scope_note: str = "", path=None,
) -> int:
    """Append a consent decision; never overwrite a previous decision."""
    db = path or live.LIVE_DB
    child_id = _child(child_id, db)
    kind = _text(consent_type, "consent_type", 120)
    if decision not in CONSENT_DECISIONS:
        raise ValueError("invalid consent decision")
    guardian = _text(granted_by, "granted_by", 120)
    actor = _actor(recorded_by)
    effective = _date(effective_on, "effective_on")
    expiry = _date(expires_on, "expires_on") if expires_on else None
    if expiry and expiry < effective:
        raise ValueError("expires_on cannot be earlier than effective_on")
    note = str(scope_note or "").strip()
    if len(note) > 1000:
        raise ValueError("scope_note must be at most 1000 characters")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            """INSERT INTO case_consent
            (child_id,consent_type,decision,granted_by,recorded_by,effective_on,
             expires_on,withdrawn_on,scope_note,created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (child_id, kind, decision, guardian, actor, effective, expiry,
             effective if decision == "withdrawn" else None, note, now),
        )
        consent_id = int(cur.lastrowid)
    _audit(actor, "case_consent.record", child_id,
           f"consent_id={consent_id}; type={kind}; decision={decision}", db)
    return consent_id


def consent_history(child_id: str, consent_type: str | None = None, path=None) -> list[dict]:
    db = path or live.LIVE_DB
    child_id = _child(child_id, db)
    query = "SELECT * FROM case_consent WHERE child_id=?"
    params: list[Any] = [child_id]
    if consent_type:
        query += " AND consent_type=?"
        params.append(consent_type)
    query += " ORDER BY effective_on,id"
    with live.connect(db) as conn:
        return [dict(row) for row in conn.execute(query, params)]


def record_case_review(
    child_id: str, review_type: str, reviewed_on: str, reviewer: str,
    summary: str, actor: str, actions: str = "",
    next_review_on: str | None = None, path=None,
) -> int:
    db = path or live.LIVE_DB
    child_id = _child(child_id, db)
    kind = _text(review_type, "review_type", 120)
    reviewed = _date(reviewed_on, "reviewed_on")
    reviewer = _text(reviewer, "reviewer", 120)
    summary = _text(summary, "summary", 4000)
    actor = _actor(actor)
    actions = str(actions or "").strip()
    if len(actions) > 4000:
        raise ValueError("actions must be at most 4000 characters")
    next_date = _date(next_review_on, "next_review_on") if next_review_on else None
    if next_date and next_date < reviewed:
        raise ValueError("next_review_on cannot be earlier than reviewed_on")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            """INSERT INTO case_review
            (child_id,review_type,reviewed_on,reviewer,summary,actions,next_review_on,created_at)
            VALUES(?,?,?,?,?,?,?,?)""",
            (child_id, kind, reviewed, reviewer, summary, actions, next_date, now),
        )
        review_id = int(cur.lastrowid)
    _audit(actor, "case_review.create", child_id, f"review_id={review_id}", db)
    return review_id


def list_case_reviews(child_id: str, path=None) -> list[dict]:
    db = path or live.LIVE_DB
    child_id = _child(child_id, db)
    with live.connect(db) as conn:
        return [dict(row) for row in conn.execute(
            "SELECT * FROM case_review WHERE child_id=? ORDER BY reviewed_on DESC,id DESC",
            (child_id,),
        )]


def report_incident(
    child_id: str, category: str, occurred_on: str, reported_on: str,
    reported_by: str, severity: str, immediate_action: str,
    follow_up: str = "", path=None,
) -> int:
    """Create an incident record with dates and a documented immediate response."""
    db = path or live.LIVE_DB
    child_id = _child(child_id, db)
    category = _text(category, "category", 120)
    occurred = _date(occurred_on, "occurred_on")
    reported = _date(reported_on, "reported_on")
    if reported < occurred:
        raise ValueError("reported_on cannot be earlier than occurred_on")
    reporter = _text(reported_by, "reported_by", 120)
    if severity not in INCIDENT_SEVERITIES:
        raise ValueError("invalid incident severity")
    action = _text(immediate_action, "immediate_action", 2000)
    follow_up = str(follow_up or "").strip()
    if len(follow_up) > 3000:
        raise ValueError("follow_up must be at most 3000 characters")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            """INSERT INTO case_incident
            (child_id,category,occurred_on,reported_on,reported_by,severity,
             immediate_action,follow_up,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (child_id, category, occurred, reported, reporter, severity,
             action, follow_up, now, now),
        )
        incident_id = int(cur.lastrowid)
    _audit(reporter, "case_incident.create", child_id,
           f"incident_id={incident_id}; severity={severity}", db)
    return incident_id


def update_incident(
    incident_id: int, status: str, actor: str, follow_up: str | None = None,
    closed_on: str | None = None, path=None,
) -> bool:
    db = path or live.LIVE_DB
    if status not in INCIDENT_STATUSES:
        raise ValueError("invalid incident status")
    actor = _actor(actor)
    note = None if follow_up is None else str(follow_up).strip()
    if note is not None and len(note) > 3000:
        raise ValueError("follow_up must be at most 3000 characters")
    closed = _date(closed_on, "closed_on") if closed_on else None
    if status == "closed" and not closed:
        raise ValueError("closed_on is required when closing an incident")
    if status != "closed" and closed:
        raise ValueError("closed_on is only valid for closed incidents")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        row = conn.execute("SELECT child_id,status FROM case_incident WHERE id=?",
                           (int(incident_id),)).fetchone()
        if row is None:
            return False
        if note is None:
            conn.execute(
                """UPDATE case_incident SET status=?,closed_on=?,closed_by=?,updated_at=?
                   WHERE id=?""",
                (status, closed, actor if closed else None, now, int(incident_id)),
            )
        else:
            conn.execute(
                """UPDATE case_incident SET status=?,follow_up=?,closed_on=?,closed_by=?,
                   updated_at=? WHERE id=?""",
                (status, note, closed, actor if closed else None, now, int(incident_id)),
            )
    _audit(actor, "case_incident.update", row["child_id"],
           f"incident_id={incident_id}; {row['status']}->{status}", db)
    return True


def list_incidents(child_id: str, status: str | None = None, path=None) -> list[dict]:
    db = path or live.LIVE_DB
    child_id = _child(child_id, db)
    if status is not None and status not in INCIDENT_STATUSES:
        raise ValueError("invalid incident status")
    query = "SELECT * FROM case_incident WHERE child_id=?"
    params: list[Any] = [child_id]
    if status:
        query += " AND status=?"
        params.append(status)
    query += " ORDER BY occurred_on DESC,id DESC"
    with live.connect(db) as conn:
        return [dict(row) for row in conn.execute(query, params)]


def case_summary(child_id: str, as_of: str | None = None, path=None) -> dict:
    """Return operational counts and upcoming review dates for one child."""
    db = path or live.LIVE_DB
    child_id = _child(child_id, db)
    cutoff = _date(as_of, "as_of") if as_of else date.today().isoformat()
    with live.connect(db) as conn:
        def count(sql: str, params: tuple = ()) -> int:
            return int(conn.execute(sql, params).fetchone()[0])
        return {
            "child_id": child_id,
            "as_of": cutoff,
            "open_referrals": count(
                "SELECT COUNT(*) FROM case_referral WHERE child_id=? AND status NOT IN ('declined','closed')",
                (child_id,),
            ),
            "active_team_members": count(
                "SELECT COUNT(*) FROM case_team_member WHERE child_id=? AND active=1",
                (child_id,),
            ),
            "open_incidents": count(
                "SELECT COUNT(*) FROM case_incident WHERE child_id=? AND status!='closed'",
                (child_id,),
            ),
            "reviews_due": count(
                "SELECT COUNT(*) FROM case_review WHERE child_id=? AND next_review_on IS NOT NULL AND next_review_on<=?",
                (child_id, cutoff),
            ),
            "consent_events": count(
                "SELECT COUNT(*) FROM case_consent WHERE child_id=?",
                (child_id,),
            ),
        }
