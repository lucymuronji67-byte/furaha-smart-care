"""Workforce planning and caseload allocation for clinic operations.

This module stores staff capacity, leave, coverage and child assignments. It
supports administrative workload visibility; it does not determine clinical
eligibility, staffing ratios or treatment recommendations.
"""
from __future__ import annotations

from datetime import date, datetime
from app import live

SCHEMA = """
CREATE TABLE IF NOT EXISTS clinic_staff (
 id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL UNIQUE,
 display_name TEXT NOT NULL, discipline TEXT NOT NULL, site TEXT NOT NULL,
 weekly_capacity INTEGER NOT NULL DEFAULT 20, active INTEGER NOT NULL DEFAULT 1,
 created_by TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS staff_leave (
 id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL,
 starts_on TEXT NOT NULL, ends_on TEXT NOT NULL, leave_type TEXT NOT NULL,
 status TEXT NOT NULL DEFAULT 'approved', note TEXT NOT NULL DEFAULT '',
 recorded_by TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS staff_caseload (
 id INTEGER PRIMARY KEY AUTOINCREMENT, child_id TEXT NOT NULL,
 username TEXT NOT NULL, service TEXT NOT NULL, assigned_on TEXT NOT NULL,
 expected_sessions INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'active',
 ended_on TEXT, assigned_by TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS staff_coverage (
 id INTEGER PRIMARY KEY AUTOINCREMENT, absent_username TEXT NOT NULL,
 covering_username TEXT NOT NULL, starts_on TEXT NOT NULL, ends_on TEXT NOT NULL,
 reason TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'planned',
 recorded_by TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_staff_active_site ON clinic_staff(active,site,discipline);
CREATE INDEX IF NOT EXISTS idx_staff_leave_dates ON staff_leave(username,status,starts_on,ends_on);
CREATE INDEX IF NOT EXISTS idx_staff_caseload_user ON staff_caseload(username,status);
CREATE INDEX IF NOT EXISTS idx_staff_caseload_child ON staff_caseload(child_id,status);
CREATE INDEX IF NOT EXISTS idx_staff_coverage_dates ON staff_coverage(covering_username,status,starts_on,ends_on);
"""
LEAVE_STATES = {"approved", "pending", "cancelled"}
CASE_STATES = {"active", "paused", "completed", "transferred"}
COVERAGE_STATES = {"planned", "confirmed", "cancelled", "completed"}


def init_db(path=None):
    with live.connect(path or live.LIVE_DB) as conn:
        conn.executescript(SCHEMA)


def _text(value, field, limit=160):
    result = str(value or "").strip()
    if not result or len(result) > limit:
        raise ValueError(f"{field} is required and must be at most {limit} characters")
    return result


def _date(value, field):
    try:
        return date.fromisoformat(str(value)).isoformat()
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be YYYY-MM-DD") from None


def _actor(value):
    return _text(value, "actor", 120)


def _audit(actor, action, child, detail, path):
    live.log(actor, action, child or "", detail[:1000], path=path)


def register_staff(username, display_name, discipline, site, actor,
                   weekly_capacity=20, path=None):
    db = path or live.LIVE_DB
    username = _text(username, "username", 120)
    display_name = _text(display_name, "display_name")
    discipline, site, actor = _text(discipline, "discipline"), _text(site, "site"), _actor(actor)
    if isinstance(weekly_capacity, bool) or not 1 <= int(weekly_capacity) <= 60:
        raise ValueError("weekly_capacity must be between 1 and 60")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            "INSERT INTO clinic_staff(username,display_name,discipline,site,weekly_capacity,created_by,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
            (username, display_name, discipline, site, int(weekly_capacity), actor, now, now))
        staff_id = int(cur.lastrowid)
    _audit(actor, "staff.register", "", f"staff_id={staff_id}; username={username}", db)
    return staff_id


def update_staff(username, actor, display_name=None, discipline=None, site=None,
                 weekly_capacity=None, active=None, path=None):
    db, actor = path or live.LIVE_DB, _actor(actor)
    fields, values = [], []
    for key, value, limit in (("display_name", display_name, 160),
                              ("discipline", discipline, 160), ("site", site, 160)):
        if value is not None:
            fields.append(f"{key}=?"); values.append(_text(value, key, limit))
    if weekly_capacity is not None:
        if isinstance(weekly_capacity, bool) or not 1 <= int(weekly_capacity) <= 60:
            raise ValueError("weekly_capacity must be between 1 and 60")
        fields.append("weekly_capacity=?"); values.append(int(weekly_capacity))
    if active is not None:
        fields.append("active=?"); values.append(int(bool(active)))
    if not fields:
        raise ValueError("at least one staff field must be supplied")
    fields.append("updated_at=?"); values.append(datetime.now().replace(microsecond=0).isoformat())
    values.append(_text(username, "username", 120))
    with live.connect(db) as conn:
        cur = conn.execute(f"UPDATE clinic_staff SET {','.join(fields)} WHERE username=?", values)
    if cur.rowcount:
        _audit(actor, "staff.update", "", f"username={username}; fields={','.join(fields)}", db)
    return bool(cur.rowcount)


def list_staff(site=None, discipline=None, active_only=True, path=None):
    query, params = "SELECT * FROM clinic_staff WHERE 1=1", []
    if site:
        query += " AND site=?"; params.append(site)
    if discipline:
        query += " AND discipline=?"; params.append(discipline)
    if active_only:
        query += " AND active=1"
    query += " ORDER BY site,discipline,display_name"
    with live.connect(path or live.LIVE_DB) as conn:
        return [dict(row) for row in conn.execute(query, params)]


def record_leave(username, starts_on, ends_on, leave_type, actor,
                 status="approved", note="", path=None):
    db = path or live.LIVE_DB
    username, leave_type, actor = _text(username, "username", 120), _text(leave_type, "leave_type"), _actor(actor)
    start, end = _date(starts_on, "starts_on"), _date(ends_on, "ends_on")
    if end < start:
        raise ValueError("ends_on cannot precede starts_on")
    if status not in LEAVE_STATES:
        raise ValueError("invalid leave status")
    note = str(note or "").strip()
    if len(note) > 1000:
        raise ValueError("note must be at most 1000 characters")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        if not conn.execute("SELECT 1 FROM clinic_staff WHERE username=?", (username,)).fetchone():
            raise ValueError("staff member does not exist")
        if status == "approved":
            conflict = conn.execute(
                "SELECT id FROM staff_leave WHERE username=? AND status='approved' AND starts_on<=? AND ends_on>=? LIMIT 1",
                (username, end, start)).fetchone()
            if conflict:
                raise ValueError(f"approved leave overlaps record {conflict['id']}")
        cur = conn.execute(
            "INSERT INTO staff_leave(username,starts_on,ends_on,leave_type,status,note,recorded_by,created_at) VALUES(?,?,?,?,?,?,?,?)",
            (username, start, end, leave_type, status, note, actor, now))
        leave_id = int(cur.lastrowid)
    _audit(actor, "staff.leave", "", f"leave_id={leave_id}; username={username}; {start}..{end}", db)
    return leave_id


def assign_caseload(child_id, username, service, assigned_on, actor,
                    expected_sessions=0, path=None):
    db = path or live.LIVE_DB
    child_id = _text(child_id, "child_id", 120)
    username, service, actor = _text(username, "username", 120), _text(service, "service"), _actor(actor)
    assigned = _date(assigned_on, "assigned_on")
    if isinstance(expected_sessions, bool) or not 0 <= int(expected_sessions) <= 1000:
        raise ValueError("expected_sessions must be between 0 and 1000")
    if live.get_child(child_id, path=db) is None:
        raise ValueError("child record does not exist")
    with live.connect(db) as conn:
        staff = conn.execute("SELECT active FROM clinic_staff WHERE username=?", (username,)).fetchone()
        if not staff or not staff["active"]:
            raise ValueError("active staff member does not exist")
        duplicate = conn.execute(
            "SELECT id FROM staff_caseload WHERE child_id=? AND username=? AND service=? AND status='active'",
            (child_id, username, service)).fetchone()
        if duplicate:
            raise ValueError("this active caseload assignment already exists")
        now = datetime.now().replace(microsecond=0).isoformat()
        cur = conn.execute(
            "INSERT INTO staff_caseload(child_id,username,service,assigned_on,expected_sessions,assigned_by,created_at) VALUES(?,?,?,?,?,?,?)",
            (child_id, username, service, assigned, int(expected_sessions), actor, now))
        assignment_id = int(cur.lastrowid)
    _audit(actor, "caseload.assign", child_id, f"assignment_id={assignment_id}; username={username}", db)
    return assignment_id


def update_caseload(assignment_id, status, actor, ended_on=None, path=None):
    db, actor = path or live.LIVE_DB, _actor(actor)
    if status not in CASE_STATES:
        raise ValueError("invalid caseload status")
    ended = _date(ended_on, "ended_on") if ended_on else None
    if status in {"completed", "transferred"} and not ended:
        raise ValueError("ended_on is required when completing or transferring an assignment")
    with live.connect(db) as conn:
        row = conn.execute("SELECT child_id,status FROM staff_caseload WHERE id=?", (int(assignment_id),)).fetchone()
        if not row:
            return False
        conn.execute("UPDATE staff_caseload SET status=?,ended_on=? WHERE id=?",
                     (status, ended, int(assignment_id)))
    _audit(actor, "caseload.update", row["child_id"], f"{assignment_id}:{row['status']}->{status}", db)
    return True


def record_coverage(absent_username, covering_username, starts_on, ends_on,
                    reason, actor, status="planned", path=None):
    db = path or live.LIVE_DB
    absent, cover = _text(absent_username, "absent_username", 120), _text(covering_username, "covering_username", 120)
    reason, actor = _text(reason, "reason", 500), _actor(actor)
    start, end = _date(starts_on, "starts_on"), _date(ends_on, "ends_on")
    if absent == cover:
        raise ValueError("covering staff member must differ from absent staff member")
    if end < start:
        raise ValueError("ends_on cannot precede starts_on")
    if status not in COVERAGE_STATES:
        raise ValueError("invalid coverage status")
    with live.connect(db) as conn:
        for username in (absent, cover):
            row = conn.execute("SELECT active FROM clinic_staff WHERE username=?", (username,)).fetchone()
            if not row or not row["active"]:
                raise ValueError(f"active staff member does not exist: {username}")
        now = datetime.now().replace(microsecond=0).isoformat()
        cur = conn.execute(
            "INSERT INTO staff_coverage(absent_username,covering_username,starts_on,ends_on,reason,status,recorded_by,created_at) VALUES(?,?,?,?,?,?,?,?)",
            (absent, cover, start, end, reason, status, actor, now))
        coverage_id = int(cur.lastrowid)
    _audit(actor, "staff.coverage", "", f"coverage_id={coverage_id}; {absent}->{cover}", db)
    return coverage_id


def caseload_for_staff(username, include_inactive=False, path=None):
    query = "SELECT c.*,s.display_name,s.discipline,s.site FROM staff_caseload c JOIN clinic_staff s ON s.username=c.username WHERE c.username=?"
    params = [username]
    if not include_inactive:
        query += " AND c.status='active'"
    query += " ORDER BY c.assigned_on DESC,c.id DESC"
    with live.connect(path or live.LIVE_DB) as conn:
        return [dict(row) for row in conn.execute(query, params)]


def workforce_summary(as_of=None, site=None, path=None):
    day = _date(as_of or date.today().isoformat(), "as_of")
    db = path or live.LIVE_DB
    with live.connect(db) as conn:
        staff_query = "SELECT * FROM clinic_staff WHERE active=1"
        staff_params = []
        if site:
            staff_query += " AND site=?"; staff_params.append(site)
        staff = [dict(r) for r in conn.execute(staff_query, staff_params)]
        usernames = [s["username"] for s in staff]
        result = {"as_of": day, "site": site, "active_staff": len(staff),
                  "weekly_capacity": sum(s["weekly_capacity"] for s in staff),
                  "active_assignments": 0, "children_assigned": 0,
                  "staff_on_leave": 0, "planned_coverage": 0, "staff": []}
        for member in staff:
            username = member["username"]
            assignments = conn.execute(
                "SELECT COUNT(*) n FROM staff_caseload WHERE username=? AND status='active'",
                (username,)).fetchone()["n"]
            leave = conn.execute(
                "SELECT COUNT(*) n FROM staff_leave WHERE username=? AND status='approved' AND starts_on<=? AND ends_on>=?",
                (username, day, day)).fetchone()["n"]
            coverage = conn.execute(
                "SELECT COUNT(*) n FROM staff_coverage WHERE covering_username=? AND status IN ('planned','confirmed') AND starts_on<=? AND ends_on>=?",
                (username, day, day)).fetchone()["n"]
            result["active_assignments"] += assignments
            result["staff_on_leave"] += int(bool(leave))
            result["planned_coverage"] += coverage
            result["staff"].append({"username": username, "display_name": member["display_name"],
                                    "discipline": member["discipline"], "site": member["site"],
                                    "weekly_capacity": member["weekly_capacity"],
                                    "active_assignments": assignments, "on_leave": bool(leave),
                                    "covering_assignments": coverage})
        result["children_assigned"] = conn.execute(
            "SELECT COUNT(DISTINCT c.child_id) n FROM staff_caseload c JOIN clinic_staff s ON s.username=c.username WHERE c.status='active' AND s.active=1" +
            (" AND s.site=?" if site else ""), ([site] if site else [])).fetchone()["n"]
        return result
