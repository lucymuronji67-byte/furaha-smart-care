"""Safeguarding concern and response-plan record management.

The module provides a structured, auditable record workflow. It does not
assess risk autonomously, determine whether a report is legally required, or
replace the organisation's safeguarding lead, local procedures, or emergency
services. Applications must enforce role-based access before calling it.
Collect only necessary information and follow local retention rules.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from app import live

SCHEMA = """
CREATE TABLE IF NOT EXISTS safeguarding_case (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reference TEXT NOT NULL UNIQUE,
    child_id TEXT NOT NULL,
    concern_type TEXT NOT NULL,
    description TEXT NOT NULL,
    immediate_safety_steps TEXT NOT NULL DEFAULT '',
    risk_level TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'reported',
    reported_by TEXT NOT NULL,
    reported_at TEXT NOT NULL,
    lead_owner TEXT,
    assigned_at TEXT,
    external_reference TEXT,
    closed_at TEXT,
    closure_summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(child_id) REFERENCES child(child_id)
);
CREATE TABLE IF NOT EXISTS safeguarding_action (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id INTEGER NOT NULL,
    action TEXT NOT NULL,
    owner TEXT NOT NULL,
    due_on TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    completion_note TEXT NOT NULL DEFAULT '',
    completed_at TEXT,
    completed_by TEXT,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(case_id) REFERENCES safeguarding_case(id)
);
CREATE TABLE IF NOT EXISTS safeguarding_review (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id INTEGER NOT NULL,
    reviewed_on TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    risk_level TEXT NOT NULL,
    status TEXT NOT NULL,
    rationale TEXT NOT NULL,
    next_review_on TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(case_id) REFERENCES safeguarding_case(id)
);
CREATE INDEX IF NOT EXISTS idx_safeguarding_child_status
    ON safeguarding_case(child_id,status,reported_at);
CREATE INDEX IF NOT EXISTS idx_safeguarding_risk_status
    ON safeguarding_case(risk_level,status,reported_at);
CREATE INDEX IF NOT EXISTS idx_safeguarding_action_due
    ON safeguarding_action(status,due_on);
CREATE INDEX IF NOT EXISTS idx_safeguarding_review_case
    ON safeguarding_review(case_id,reviewed_on);
"""

RISK_LEVELS = {"low", "moderate", "high", "immediate"}
CASE_STATUSES = {"reported", "triage", "active", "monitoring", "closed"}
ACTION_STATUSES = {"open", "in_progress", "completed", "cancelled"}


def init_db(path=None) -> None:
    with live.connect(path or live.LIVE_DB) as conn:
        conn.executescript(SCHEMA)


def _required(value: Any, field: str, limit: int = 500) -> str:
    result = str(value or "").strip()
    if not result:
        raise ValueError(f"{field} is required")
    if len(result) > limit:
        raise ValueError(f"{field} must be at most {limit} characters")
    return result


def _iso_date(value: str, field: str) -> str:
    try:
        return date.fromisoformat(str(value)).isoformat()
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD)") from None


def _now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def _reference(case_id: int) -> str:
    return f"SG-{case_id:07d}"


def report_concern(
    child_id: str,
    concern_type: str,
    description: str,
    risk_level: str,
    reported_by: str,
    immediate_safety_steps: str = "",
    path=None,
) -> int:
    """Create a concern record; a human reporter supplies the risk level."""
    db = path or live.LIVE_DB
    child = _required(child_id, "child_id", 120)
    kind = _required(concern_type, "concern_type", 100)
    detail = _required(description, "description", 4000)
    reporter = _required(reported_by, "reported_by", 120)
    if risk_level not in RISK_LEVELS:
        raise ValueError("invalid risk_level")
    steps = str(immediate_safety_steps or "").strip()
    if len(steps) > 3000:
        raise ValueError("immediate_safety_steps must be at most 3000 characters")
    if live.get_child(child, path=db) is None:
        raise ValueError("child record does not exist")
    now = _now()
    with live.connect(db) as conn:
        cur = conn.execute(
            """INSERT INTO safeguarding_case
            (reference,child_id,concern_type,description,immediate_safety_steps,
             risk_level,reported_by,reported_at,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?,?,?,?)""",
            ("PENDING", child, kind, detail, steps, risk_level, reporter, now, now, now),
        )
        case_id = int(cur.lastrowid)
        reference = _reference(case_id)
        conn.execute(
            "UPDATE safeguarding_case SET reference=? WHERE id=?",
            (reference, case_id),
        )
    live.log(reporter, "safeguarding.concern.report", child,
             f"case_ref={reference}; risk_level={risk_level}", path=db)
    return case_id


def get_case(case_id: int, path=None) -> dict | None:
    db = path or live.LIVE_DB
    with live.connect(db) as conn:
        row = conn.execute(
            "SELECT * FROM safeguarding_case WHERE id=?", (int(case_id),)
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["actions"] = [dict(x) for x in conn.execute(
            "SELECT * FROM safeguarding_action WHERE case_id=? ORDER BY due_on,id",
            (int(case_id),),
        )]
        result["reviews"] = [dict(x) for x in conn.execute(
            "SELECT * FROM safeguarding_review WHERE case_id=? ORDER BY reviewed_on,id",
            (int(case_id),),
        )]
    return result


def list_cases(
    status: str | None = None, risk_level: str | None = None,
    child_id: str | None = None, path=None,
) -> list[dict]:
    db = path or live.LIVE_DB
    if status and status not in CASE_STATUSES:
        raise ValueError("invalid case status")
    if risk_level and risk_level not in RISK_LEVELS:
        raise ValueError("invalid risk level")
    query = "SELECT * FROM safeguarding_case WHERE 1=1"
    params: list[Any] = []
    if status:
        query += " AND status=?"
        params.append(status)
    if risk_level:
        query += " AND risk_level=?"
        params.append(risk_level)
    if child_id:
        query += " AND child_id=?"
        params.append(str(child_id))
    query += " ORDER BY CASE risk_level WHEN 'immediate' THEN 0 WHEN 'high' THEN 1 WHEN 'moderate' THEN 2 ELSE 3 END, reported_at"
    with live.connect(db) as conn:
        return [dict(x) for x in conn.execute(query, params)]


def assign_owner(case_id: int, owner: str, actor: str, path=None) -> bool:
    db = path or live.LIVE_DB
    owner = _required(owner, "owner", 120)
    actor = _required(actor, "actor", 120)
    now = _now()
    with live.connect(db) as conn:
        row = conn.execute(
            "SELECT child_id,status FROM safeguarding_case WHERE id=?",
            (int(case_id),),
        ).fetchone()
        if row is None:
            return False
        if row["status"] == "closed":
            raise ValueError("closed safeguarding cases cannot be reassigned")
        conn.execute(
            """UPDATE safeguarding_case SET lead_owner=?,assigned_at=?,
            updated_at=? WHERE id=?""",
            (owner, now, now, int(case_id)),
        )
    live.log(actor, "safeguarding.case.assign", row["child_id"],
             f"case_id={case_id}; owner={owner}", path=db)
    return True


def update_case_status(
    case_id: int, status: str, actor: str, closure_summary: str = "",
    path=None,
) -> bool:
    db = path or live.LIVE_DB
    if status not in CASE_STATUSES:
        raise ValueError("invalid safeguarding case status")
    actor = _required(actor, "actor", 120)
    summary = str(closure_summary or "").strip()
    if len(summary) > 3000:
        raise ValueError("closure_summary must be at most 3000 characters")
    now = _now()
    with live.connect(db) as conn:
        row = conn.execute(
            "SELECT child_id,status FROM safeguarding_case WHERE id=?",
            (int(case_id),),
        ).fetchone()
        if row is None:
            return False
        if row["status"] == "closed" and status != "closed":
            raise ValueError("closed safeguarding cases cannot be reopened")
        if status == "closed":
            if not summary:
                raise ValueError("closure_summary is required to close a case")
            open_actions = conn.execute(
                """SELECT COUNT(*) n FROM safeguarding_action
                WHERE case_id=? AND status IN ('open','in_progress')""",
                (int(case_id),),
            ).fetchone()["n"]
            if open_actions:
                raise ValueError("all open actions must be completed or cancelled before closure")
        conn.execute(
            """UPDATE safeguarding_case SET status=?,closure_summary=?,
            closed_at=CASE WHEN ?='closed' THEN ? ELSE closed_at END,
            updated_at=? WHERE id=?""",
            (status, summary if status == "closed" else "", status, now, now, int(case_id)),
        )
    live.log(actor, "safeguarding.case.status", row["child_id"],
             f"case_id={case_id}; {row['status']}->{status}", path=db)
    return True


def add_action(
    case_id: int, action: str, owner: str, due_on: str,
    created_by: str, path=None,
) -> int:
    db = path or live.LIVE_DB
    action = _required(action, "action", 2000)
    owner = _required(owner, "owner", 120)
    actor = _required(created_by, "created_by", 120)
    due = _iso_date(due_on, "due_on")
    now = _now()
    with live.connect(db) as conn:
        case = conn.execute(
            "SELECT child_id,status FROM safeguarding_case WHERE id=?",
            (int(case_id),),
        ).fetchone()
        if case is None:
            raise ValueError("safeguarding case does not exist")
        if case["status"] == "closed":
            raise ValueError("actions cannot be added to a closed case")
        cur = conn.execute(
            """INSERT INTO safeguarding_action
            (case_id,action,owner,due_on,created_by,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?)""",
            (int(case_id), action, owner, due, actor, now, now),
        )
        action_id = int(cur.lastrowid)
    live.log(actor, "safeguarding.action.create", case["child_id"],
             f"case_id={case_id}; action_id={action_id}", path=db)
    return action_id


def update_action(
    action_id: int, status: str, actor: str,
    completion_note: str = "", path=None,
) -> bool:
    db = path or live.LIVE_DB
    if status not in ACTION_STATUSES:
        raise ValueError("invalid safeguarding action status")
    actor = _required(actor, "actor", 120)
    note = str(completion_note or "").strip()
    if status == "completed" and not note:
        raise ValueError("completion_note is required when completing an action")
    if len(note) > 2000:
        raise ValueError("completion_note must be at most 2000 characters")
    now = _now()
    with live.connect(db) as conn:
        row = conn.execute(
            """SELECT q.case_id,c.child_id,c.status AS case_status
            FROM safeguarding_action q JOIN safeguarding_case c ON c.id=q.case_id
            WHERE q.id=?""", (int(action_id),),
        ).fetchone()
        if row is None:
            return False
        if row["case_status"] == "closed":
            raise ValueError("actions on a closed case cannot be changed")
        conn.execute(
            """UPDATE safeguarding_action SET status=?,completion_note=?,
            completed_at=CASE WHEN ?='completed' THEN ? ELSE completed_at END,
            completed_by=CASE WHEN ?='completed' THEN ? ELSE completed_by END,
            updated_at=? WHERE id=?""",
            (status, note, status, now, status, actor, now, int(action_id)),
        )
    live.log(actor, "safeguarding.action.status", row["child_id"],
             f"action_id={action_id}; status={status}", path=db)
    return True


def record_review(
    case_id: int, reviewed_on: str, reviewer: str, risk_level: str,
    status: str, rationale: str, next_review_on: str | None = None,
    path=None,
) -> int:
    db = path or live.LIVE_DB
    reviewed = _iso_date(reviewed_on, "reviewed_on")
    next_review = _iso_date(next_review_on, "next_review_on") if next_review_on else None
    reviewer = _required(reviewer, "reviewer", 120)
    rationale = _required(rationale, "rationale", 3000)
    if risk_level not in RISK_LEVELS:
        raise ValueError("invalid risk level")
    if status not in CASE_STATUSES - {"closed"}:
        raise ValueError("review status must be an active case status")
    if next_review and next_review < reviewed:
        raise ValueError("next_review_on cannot be earlier than reviewed_on")
    now = _now()
    with live.connect(db) as conn:
        case = conn.execute(
            "SELECT child_id,status FROM safeguarding_case WHERE id=?",
            (int(case_id),),
        ).fetchone()
        if case is None:
            raise ValueError("safeguarding case does not exist")
        if case["status"] == "closed":
            raise ValueError("closed safeguarding cases cannot be reviewed")
        cur = conn.execute(
            """INSERT INTO safeguarding_review
            (case_id,reviewed_on,reviewer,risk_level,status,rationale,
             next_review_on,created_at) VALUES(?,?,?,?,?,?,?,?)""",
            (int(case_id), reviewed, reviewer, risk_level, status,
             rationale, next_review, now),
        )
        review_id = int(cur.lastrowid)
        conn.execute(
            """UPDATE safeguarding_case SET risk_level=?,status=?,updated_at=?
            WHERE id=?""",
            (risk_level, status, now, int(case_id)),
        )
    live.log(reviewer, "safeguarding.case.review", case["child_id"],
             f"case_id={case_id}; risk_level={risk_level}; status={status}",
             path=db)
    return review_id


def overdue_actions(as_of: str | None = None, path=None) -> list[dict]:
    db = path or live.LIVE_DB
    cutoff = _iso_date(as_of, "as_of") if as_of else date.today().isoformat()
    with live.connect(db) as conn:
        return [dict(x) for x in conn.execute(
            """SELECT q.*,c.reference,c.child_id,c.risk_level,c.status AS case_status
            FROM safeguarding_action q JOIN safeguarding_case c ON c.id=q.case_id
            WHERE q.due_on<? AND q.status IN ('open','in_progress')
            AND c.status!='closed' ORDER BY
            CASE c.risk_level WHEN 'immediate' THEN 0 WHEN 'high' THEN 1
            WHEN 'moderate' THEN 2 ELSE 3 END,q.due_on""", (cutoff,)
        )]


def safeguarding_summary(path=None) -> dict:
    db = path or live.LIVE_DB
    with live.connect(db) as conn:
        active = {x["risk_level"]: x["n"] for x in conn.execute(
            """SELECT risk_level,COUNT(*) n FROM safeguarding_case
            WHERE status!='closed' GROUP BY risk_level""")}
        statuses = {x["status"]: x["n"] for x in conn.execute(
            "SELECT status,COUNT(*) n FROM safeguarding_case GROUP BY status")}
        open_actions = conn.execute(
            """SELECT COUNT(*) n FROM safeguarding_action q
            JOIN safeguarding_case c ON c.id=q.case_id
            WHERE q.status IN ('open','in_progress') AND c.status!='closed'"""
        ).fetchone()["n"]
        next_reviews = conn.execute(
            """SELECT COUNT(*) n FROM safeguarding_review r
            JOIN safeguarding_case c ON c.id=r.case_id
            WHERE r.next_review_on IS NOT NULL AND r.next_review_on<=?
            AND c.status!='closed'""", (date.today().isoformat(),)
        ).fetchone()["n"]
    return {"active_cases_by_risk": active, "cases_by_status": statuses,
            "open_actions": int(open_actions), "reviews_due": int(next_reviews)}
