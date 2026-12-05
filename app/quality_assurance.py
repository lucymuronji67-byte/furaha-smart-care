"""Clinical quality assurance audits, findings and corrective actions.

This module records service-level and child-specific quality reviews. It is an
administrative evidence trail, not a substitute for clinical judgement,
statutory safeguarding duties, or a formally accredited audit framework.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from app import live

SCHEMA = """
CREATE TABLE IF NOT EXISTS quality_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    audit_type TEXT NOT NULL,
    scope TEXT NOT NULL,
    child_id TEXT,
    lead_reviewer TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'planned',
    planned_on TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    summary TEXT NOT NULL DEFAULT '',
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS quality_audit_item (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    audit_id INTEGER NOT NULL,
    item_key TEXT NOT NULL,
    requirement TEXT NOT NULL,
    result TEXT NOT NULL DEFAULT 'not_reviewed',
    evidence_note TEXT NOT NULL DEFAULT '',
    reviewed_by TEXT,
    reviewed_at TEXT,
    FOREIGN KEY(audit_id) REFERENCES quality_audit(id),
    UNIQUE(audit_id,item_key)
);
CREATE TABLE IF NOT EXISTS quality_finding (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    audit_id INTEGER NOT NULL,
    category TEXT NOT NULL,
    severity TEXT NOT NULL,
    description TEXT NOT NULL,
    immediate_containment TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open',
    raised_by TEXT NOT NULL,
    raised_at TEXT NOT NULL,
    resolved_at TEXT,
    FOREIGN KEY(audit_id) REFERENCES quality_audit(id)
);
CREATE TABLE IF NOT EXISTS quality_action (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    finding_id INTEGER NOT NULL,
    action TEXT NOT NULL,
    owner TEXT NOT NULL,
    due_on TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    completion_note TEXT NOT NULL DEFAULT '',
    verified_by TEXT,
    verified_at TEXT,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(finding_id) REFERENCES quality_finding(id)
);
CREATE INDEX IF NOT EXISTS idx_quality_audit_status_date
    ON quality_audit(status,planned_on);
CREATE INDEX IF NOT EXISTS idx_quality_item_audit_result
    ON quality_audit_item(audit_id,result);
CREATE INDEX IF NOT EXISTS idx_quality_finding_audit_status
    ON quality_finding(audit_id,status,severity);
CREATE INDEX IF NOT EXISTS idx_quality_action_due_status
    ON quality_action(status,due_on);
"""

AUDIT_STATUSES = {"planned", "in_progress", "completed", "cancelled"}
ITEM_RESULTS = {"not_reviewed", "pass", "fail", "not_applicable"}
FINDING_SEVERITIES = {"low", "moderate", "high", "critical"}
FINDING_STATUSES = {"open", "investigating", "actioned", "resolved"}
ACTION_STATUSES = {"open", "in_progress", "completed", "verified", "closed"}


def init_db(path=None) -> None:
    with live.connect(path or live.LIVE_DB) as conn:
        conn.executescript(SCHEMA)


def _text(value: Any, field: str, limit: int = 500) -> str:
    result = str(value or "").strip()
    if not result:
        raise ValueError(f"{field} is required")
    if len(result) > limit:
        raise ValueError(f"{field} must be at most {limit} characters")
    return result


def _date(value: str, field: str = "date") -> str:
    try:
        return date.fromisoformat(str(value)).isoformat()
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD)") from None


def _now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def create_audit(
    title: str, audit_type: str, scope: str, lead_reviewer: str,
    planned_on: str, created_by: str, child_id: str | None = None,
    checklist: list[dict[str, str]] | None = None, path=None,
) -> int:
    db = path or live.LIVE_DB
    title = _text(title, "title", 180)
    kind = _text(audit_type, "audit_type", 80).lower()
    scope = _text(scope, "scope", 120)
    lead = _text(lead_reviewer, "lead_reviewer", 120)
    actor = _text(created_by, "created_by", 120)
    planned = _date(planned_on, "planned_on")
    child = str(child_id or "").strip() or None
    if child and live.get_child(child, path=db) is None:
        raise ValueError("child record does not exist")
    if checklist is None:
        checklist = []
    if not isinstance(checklist, list) or len(checklist) > 200:
        raise ValueError("checklist must be a list with at most 200 items")
    cleaned = []
    seen = set()
    for item in checklist:
        if not isinstance(item, dict):
            raise ValueError("each checklist item must be an object")
        key = _text(item.get("item_key"), "item_key", 80)
        if key in seen:
            raise ValueError(f"duplicate checklist item: {key}")
        seen.add(key)
        requirement = _text(item.get("requirement"), "requirement", 1000)
        cleaned.append((key, requirement))
    now = _now()
    with live.connect(db) as conn:
        cur = conn.execute(
            """INSERT INTO quality_audit
            (title,audit_type,scope,child_id,lead_reviewer,status,planned_on,
             created_by,created_at,updated_at)
            VALUES(?,?,?,?,?,'planned',?,?,?,?,?)""".replace(
                "VALUES(?,?,?,?,?,'planned',?,?,?,?,?)",
                "VALUES(?,?,?,?,?,'planned',?,?,?,?)"
            ),
            (title, kind, scope, child, lead, planned, actor, now, now),
        )
        audit_id = int(cur.lastrowid)
        for key, requirement in cleaned:
            conn.execute(
                """INSERT INTO quality_audit_item
                (audit_id,item_key,requirement) VALUES(?,?,?)""",
                (audit_id, key, requirement),
            )
    live.log(actor, "quality_audit.create", child or f"audit:{audit_id}",
             f"audit_id={audit_id}; type={kind}", path=db)
    return audit_id


def get_audit(audit_id: int, path=None) -> dict | None:
    db = path or live.LIVE_DB
    with live.connect(db) as conn:
        row = conn.execute("SELECT * FROM quality_audit WHERE id=?",
                           (int(audit_id),)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["checklist"] = [dict(x) for x in conn.execute(
            "SELECT * FROM quality_audit_item WHERE audit_id=? ORDER BY id",
            (int(audit_id),))]
        result["findings"] = [dict(x) for x in conn.execute(
            "SELECT * FROM quality_finding WHERE audit_id=? ORDER BY id",
            (int(audit_id),))]
    return result


def list_audits(status: str | None = None, child_id: str | None = None,
                path=None) -> list[dict]:
    db = path or live.LIVE_DB
    if status is not None and status not in AUDIT_STATUSES:
        raise ValueError("invalid audit status")
    query = "SELECT * FROM quality_audit WHERE 1=1"
    params: list[Any] = []
    if status:
        query += " AND status=?"
        params.append(status)
    if child_id:
        query += " AND child_id=?"
        params.append(child_id)
    query += " ORDER BY planned_on DESC,id DESC"
    with live.connect(db) as conn:
        return [dict(row) for row in conn.execute(query, params)]


def set_audit_status(audit_id: int, status: str, actor: str, path=None) -> bool:
    db = path or live.LIVE_DB
    if status not in AUDIT_STATUSES:
        raise ValueError("invalid audit status")
    actor = _text(actor, "actor", 120)
    now = _now()
    with live.connect(db) as conn:
        row = conn.execute("SELECT child_id,status FROM quality_audit WHERE id=?",
                           (int(audit_id),)).fetchone()
        if row is None:
            return False
        if row["status"] == "completed" and status != "completed":
            raise ValueError("completed audits cannot be reopened or cancelled")
        started = now if status == "in_progress" and row["status"] == "planned" else None
        completed = now if status == "completed" else None
        conn.execute(
            """UPDATE quality_audit SET status=?,
            started_at=COALESCE(started_at,?), completed_at=COALESCE(?,completed_at),
            updated_at=? WHERE id=?""",
            (status, started, completed, now, int(audit_id)),
        )
    live.log(actor, "quality_audit.status", row["child_id"] or f"audit:{audit_id}",
             f"audit_id={audit_id}; {row['status']}->{status}", path=db)
    return True


def record_checklist_result(
    item_id: int, result: str, reviewer: str, evidence_note: str = "",
    path=None,
) -> bool:
    db = path or live.LIVE_DB
    if result not in ITEM_RESULTS:
        raise ValueError("invalid checklist result")
    actor = _text(reviewer, "reviewer", 120)
    note = str(evidence_note or "").strip()
    if len(note) > 2000:
        raise ValueError("evidence_note must be at most 2000 characters")
    now = _now()
    with live.connect(db) as conn:
        row = conn.execute(
            """SELECT i.audit_id,a.status,a.child_id FROM quality_audit_item i
            JOIN quality_audit a ON a.id=i.audit_id WHERE i.id=?""",
            (int(item_id),),
        ).fetchone()
        if row is None:
            return False
        if row["status"] in {"completed", "cancelled"}:
            raise ValueError("checklist cannot be changed after audit closure")
        conn.execute(
            """UPDATE quality_audit_item SET result=?,evidence_note=?,
            reviewed_by=?,reviewed_at=? WHERE id=?""",
            (result, note, actor, now, int(item_id)),
        )
    live.log(actor, "quality_audit.checklist", row["child_id"] or f"audit:{row['audit_id']}",
             f"item_id={item_id}; result={result}", path=db)
    return True


def raise_finding(
    audit_id: int, category: str, severity: str, description: str,
    raised_by: str, immediate_containment: str = "", path=None,
) -> int:
    db = path or live.LIVE_DB
    category = _text(category, "category", 80)
    description = _text(description, "description", 3000)
    actor = _text(raised_by, "raised_by", 120)
    if severity not in FINDING_SEVERITIES:
        raise ValueError("invalid finding severity")
    containment = str(immediate_containment or "").strip()
    if len(containment) > 2000:
        raise ValueError("immediate_containment must be at most 2000 characters")
    with live.connect(db) as conn:
        audit = conn.execute("SELECT child_id,status FROM quality_audit WHERE id=?",
                             (int(audit_id),)).fetchone()
        if audit is None:
            raise ValueError("quality audit does not exist")
        if audit["status"] in {"completed", "cancelled"}:
            raise ValueError("findings cannot be added after audit closure")
        cur = conn.execute(
            """INSERT INTO quality_finding
            (audit_id,category,severity,description,immediate_containment,
             raised_by,raised_at) VALUES(?,?,?,?,?,?,?)""",
            (int(audit_id), category, severity, description, containment,
             actor, _now()),
        )
        finding_id = int(cur.lastrowid)
    live.log(actor, "quality_finding.create", audit["child_id"] or f"audit:{audit_id}",
             f"finding_id={finding_id}; severity={severity}", path=db)
    return finding_id


def create_corrective_action(
    finding_id: int, action: str, owner: str, due_on: str,
    created_by: str, path=None,
) -> int:
    db = path or live.LIVE_DB
    action = _text(action, "action", 2000)
    owner = _text(owner, "owner", 120)
    actor = _text(created_by, "created_by", 120)
    due = _date(due_on, "due_on")
    with live.connect(db) as conn:
        finding = conn.execute(
            """SELECT f.id,f.audit_id,f.status,a.child_id,a.status AS audit_status
            FROM quality_finding f JOIN quality_audit a ON a.id=f.audit_id
            WHERE f.id=?""", (int(finding_id),),
        ).fetchone()
        if finding is None:
            raise ValueError("quality finding does not exist")
        if finding["audit_status"] in {"completed", "cancelled"}:
            raise ValueError("corrective actions cannot be added after audit closure")
        cur = conn.execute(
            """INSERT INTO quality_action
            (finding_id,action,owner,due_on,created_by,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?)""",
            (int(finding_id), action, owner, due, actor, _now(), _now()),
        )
        action_id = int(cur.lastrowid)
    live.log(actor, "quality_action.create", finding["child_id"] or f"audit:{finding['audit_id']}",
             f"action_id={action_id}; finding_id={finding_id}", path=db)
    return action_id


def update_corrective_action(
    action_id: int, status: str, actor: str,
    completion_note: str = "", verified_by: str | None = None, path=None,
) -> bool:
    db = path or live.LIVE_DB
    if status not in ACTION_STATUSES:
        raise ValueError("invalid corrective action status")
    actor = _text(actor, "actor", 120)
    note = str(completion_note or "").strip()
    if len(note) > 2000:
        raise ValueError("completion_note must be at most 2000 characters")
    verifier = str(verified_by or "").strip() or None
    if status in {"verified", "closed"} and not verifier:
        raise ValueError("verified_by is required to verify or close an action")
    now = _now()
    with live.connect(db) as conn:
        row = conn.execute(
            """SELECT q.id,q.finding_id,f.audit_id,a.child_id
            FROM quality_action q JOIN quality_finding f ON f.id=q.finding_id
            JOIN quality_audit a ON a.id=f.audit_id WHERE q.id=?""",
            (int(action_id),),
        ).fetchone()
        if row is None:
            return False
        conn.execute(
            """UPDATE quality_action SET status=?,completion_note=?,
            verified_by=CASE WHEN ? IS NULL THEN verified_by ELSE ? END,
            verified_at=CASE WHEN ? IS NULL THEN verified_at ELSE ? END,
            updated_at=? WHERE id=?""",
            (status, note, verifier, verifier, verifier, now, now, int(action_id)),
        )
    live.log(actor, "quality_action.status", row["child_id"] or f"audit:{row['audit_id']}",
             f"action_id={action_id}; status={status}", path=db)
    return True


def list_corrective_actions(status: str | None = None, overdue_on: str | None = None,
                            path=None) -> list[dict]:
    db = path or live.LIVE_DB
    query = """SELECT q.*,f.audit_id,f.severity,f.description AS finding,
               a.title AS audit_title,a.child_id
               FROM quality_action q JOIN quality_finding f ON f.id=q.finding_id
               JOIN quality_audit a ON a.id=f.audit_id WHERE 1=1"""
    params: list[Any] = []
    if status:
        if status not in ACTION_STATUSES:
            raise ValueError("invalid corrective action status")
        query += " AND q.status=?"
        params.append(status)
    if overdue_on:
        cutoff = _date(overdue_on, "overdue_on")
        query += " AND q.due_on<? AND q.status NOT IN ('verified','closed')"
        params.append(cutoff)
    query += " ORDER BY q.due_on,q.id"
    with live.connect(db) as conn:
        return [dict(row) for row in conn.execute(query, params)]


def quality_summary(path=None, as_of: str | None = None) -> dict:
    db = path or live.LIVE_DB
    cutoff = _date(as_of, "as_of") if as_of else date.today().isoformat()
    with live.connect(db) as conn:
        audits = {row["status"]: row["n"] for row in conn.execute(
            "SELECT status,COUNT(*) n FROM quality_audit GROUP BY status")}
        findings = {row["severity"]: row["n"] for row in conn.execute(
            "SELECT severity,COUNT(*) n FROM quality_finding WHERE status!='resolved' GROUP BY severity")}
        actions = {row["status"]: row["n"] for row in conn.execute(
            "SELECT status,COUNT(*) n FROM quality_action GROUP BY status")}
        overdue = conn.execute(
            "SELECT COUNT(*) n FROM quality_action WHERE due_on<? AND status NOT IN ('verified','closed')",
            (cutoff,),
        ).fetchone()["n"]
        failed_items = conn.execute(
            """SELECT COUNT(*) n FROM quality_audit_item i
            JOIN quality_audit a ON a.id=i.audit_id
            WHERE i.result='fail' AND a.status!='cancelled'"""
        ).fetchone()["n"]
    return {
        "as_of": cutoff, "audits": audits, "open_findings_by_severity": findings,
        "corrective_actions": actions, "overdue_actions": int(overdue),
        "failed_checklist_items": int(failed_items),
    }
