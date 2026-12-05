"""Clinical operations services: plans, scheduling, outcomes and validation.

This module deliberately builds on the live clinical database rather than
creating a second patient store. It contains no diagnostic rules or autonomous
treatment recommendations: clinicians remain responsible for care decisions.
"""
from __future__ import annotations

import csv
import io
import json
from datetime import date, datetime, time
from math import isfinite, isnan
from typing import Any, Iterable

from app import live, storage

SCHEMA = """
CREATE TABLE IF NOT EXISTS therapy_plan (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id TEXT NOT NULL,
    title TEXT NOT NULL,
    goal TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft',
    start_on TEXT NOT NULL,
    review_on TEXT,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS therapy_plan_activity (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id INTEGER NOT NULL,
    activity TEXT NOT NULL,
    domain TEXT NOT NULL,
    frequency_per_week INTEGER NOT NULL DEFAULT 3,
    duration_minutes INTEGER NOT NULL DEFAULT 15,
    home_practice INTEGER NOT NULL DEFAULT 1,
    success_criteria TEXT NOT NULL,
    sort_order INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY(plan_id) REFERENCES therapy_plan(id)
);
CREATE TABLE IF NOT EXISTS therapy_appointment (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id TEXT NOT NULL,
    therapist TEXT NOT NULL,
    starts_at TEXT NOT NULL,
    ends_at TEXT NOT NULL,
    appointment_type TEXT NOT NULL DEFAULT 'therapy',
    status TEXT NOT NULL DEFAULT 'scheduled',
    notes TEXT,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS clinical_observation (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id TEXT NOT NULL,
    domain TEXT NOT NULL,
    measure TEXT NOT NULL,
    value REAL NOT NULL,
    unit TEXT NOT NULL DEFAULT '',
    observed_on TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'therapist',
    note TEXT,
    recorded_by TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS therapy_activity_practice (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id INTEGER NOT NULL,
    activity_id INTEGER NOT NULL,
    performed_on TEXT NOT NULL,
    status TEXT NOT NULL,
    repetitions INTEGER,
    duration_minutes INTEGER,
    assistance_level TEXT NOT NULL DEFAULT '',
    note TEXT,
    recorded_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(plan_id) REFERENCES therapy_plan(id),
    FOREIGN KEY(activity_id) REFERENCES therapy_plan_activity(id)
);
CREATE INDEX IF NOT EXISTS idx_practice_activity_date
    ON therapy_activity_practice(activity_id, performed_on);
CREATE INDEX IF NOT EXISTS idx_plan_child_status ON therapy_plan(child_id, status);
CREATE INDEX IF NOT EXISTS idx_appointment_therapist_time ON therapy_appointment(therapist, starts_at, ends_at);
CREATE INDEX IF NOT EXISTS idx_appointment_child_time ON therapy_appointment(child_id, starts_at);
CREATE INDEX IF NOT EXISTS idx_observation_child_date ON clinical_observation(child_id, observed_on);
"""

PLAN_STATUSES = {"draft", "active", "completed", "archived"}
APPOINTMENT_STATUSES = {"scheduled", "completed", "cancelled", "no_show"}
APPOINTMENT_TYPES = {"therapy", "assessment", "reassessment", "caregiver_training", "review"}
DOMAINS = {"gross_motor", "fine_motor", "sensory", "adl", "play", "communication", "self_care", "school", "other"}


def init_db(path=None) -> None:
    """Create operations tables in the same database as live child records."""
    with live.connect(path or live.LIVE_DB) as conn:
        conn.executescript(SCHEMA)


def _required(value: str, field: str, maximum: int = 500) -> str:
    result = str(value or "").strip()
    if not result:
        raise ValueError(f"{field} is required")
    if len(result) > maximum:
        raise ValueError(f"{field} must be at most {maximum} characters")
    return result


def _iso_date(value: str, field: str) -> str:
    try:
        return date.fromisoformat(str(value)).isoformat()
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD)") from None


def _child_exists(child_id: str, path) -> None:
    if live.get_child(child_id, path=path) is None:
        raise ValueError("child record does not exist")


def create_therapy_plan(
    child_id: str, title: str, goal: str, start_on: str,
    created_by: str, review_on: str | None = None, activities: Iterable[dict] = (),
    path=None,
) -> int:
    """Create a draft plan and its measurable activities atomically."""
    db_path = path or live.LIVE_DB
    _child_exists(child_id, db_path)
    title = _required(title, "title", 160)
    goal = _required(goal, "goal", 2000)
    actor = _required(created_by, "created_by", 120)
    start = _iso_date(start_on, "start_on")
    review = _iso_date(review_on, "review_on") if review_on else None
    if review and review < start:
        raise ValueError("review_on cannot be earlier than start_on")

    cleaned = []
    for index, item in enumerate(activities):
        activity = _required(item.get("activity"), "activity", 240)
        domain = _required(item.get("domain"), "domain", 40).lower()
        if domain not in DOMAINS:
            raise ValueError(f"unsupported activity domain: {domain}")
        frequency = int(item.get("frequency_per_week", 3))
        duration = int(item.get("duration_minutes", 15))
        if not 1 <= frequency <= 14:
            raise ValueError("frequency_per_week must be between 1 and 14")
        if not 1 <= duration <= 180:
            raise ValueError("duration_minutes must be between 1 and 180")
        criteria = _required(item.get("success_criteria"), "success_criteria", 1000)
        cleaned.append((activity, domain, frequency, duration,
                        int(bool(item.get("home_practice", True))), criteria, index))

    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO therapy_plan(child_id,title,goal,status,start_on,review_on,created_by,created_at,updated_at) "
            "VALUES(?,?,?,'draft',?,?,?,?,?)",
            (child_id, title, goal, start, review, actor, now, now),
        )
        plan_id = int(cur.lastrowid)
        for item in cleaned:
            conn.execute(
                "INSERT INTO therapy_plan_activity(plan_id,activity,domain,frequency_per_week,"
                "duration_minutes,home_practice,success_criteria,sort_order) VALUES(?,?,?,?,?,?,?,?)",
                (plan_id, *item),
            )
    live.log(actor, "therapy_plan.create", child_id, f"plan_id={plan_id}", path=db_path)
    return plan_id


def get_therapy_plan(plan_id: int, path=None) -> dict[str, Any] | None:
    db_path = path or live.LIVE_DB
    with live.connect(db_path) as conn:
        row = conn.execute("SELECT * FROM therapy_plan WHERE id=?", (int(plan_id),)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["activities"] = [dict(r) for r in conn.execute(
            "SELECT * FROM therapy_plan_activity WHERE plan_id=? ORDER BY sort_order,id",
            (int(plan_id),))]
        return result


def get_appointment(appointment_id: int, path=None) -> dict[str, Any] | None:
    """Return one appointment for child-scope checks in request handlers."""
    db_path = path or live.LIVE_DB
    with live.connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM therapy_appointment WHERE id=?",
            (int(appointment_id),),
        ).fetchone()
        return dict(row) if row is not None else None


def list_therapy_plans(child_id: str, status: str | None = None, path=None) -> list[dict]:
    db_path = path or live.LIVE_DB
    if status is not None and status not in PLAN_STATUSES:
        raise ValueError("invalid plan status")
    query = "SELECT * FROM therapy_plan WHERE child_id=?"
    params: list[Any] = [child_id]
    if status:
        query += " AND status=?"
        params.append(status)
    query += " ORDER BY start_on DESC,id DESC"
    with live.connect(db_path) as conn:
        return [dict(r) for r in conn.execute(query, params)]


def change_plan_status(plan_id: int, status: str, actor: str, path=None) -> bool:
    db_path = path or live.LIVE_DB
    if status not in PLAN_STATUSES:
        raise ValueError("invalid plan status")
    actor = _required(actor, "actor", 120)
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db_path) as conn:
        row = conn.execute("SELECT child_id,status FROM therapy_plan WHERE id=?", (int(plan_id),)).fetchone()
        if row is None:
            return False
        old_status = row["status"]
        conn.execute("UPDATE therapy_plan SET status=?,updated_at=? WHERE id=?",
                     (status, now, int(plan_id)))
    live.log(actor, "therapy_plan.status", row["child_id"],
             f"plan_id={plan_id}; {old_status}->{status}", path=db_path)
    return True


def record_observation(
    child_id: str, domain: str, measure: str, value: float, observed_on: str,
    recorded_by: str, unit: str = "", source: str = "therapist",
    note: str = "", path=None,
) -> int:
    """Append one dated outcome observation; prior measurements are never overwritten."""
    db_path = path or live.LIVE_DB
    _child_exists(child_id, db_path)
    domain = _required(domain, "domain", 40).lower()
    if domain not in DOMAINS:
        raise ValueError("unsupported observation domain")
    measure = _required(measure, "measure", 120)
    actor = _required(recorded_by, "recorded_by", 120)
    observed = _iso_date(observed_on, "observed_on")
    number = float(value)
    if not isfinite(number) or not (-1_000_000 <= number <= 1_000_000):
        raise ValueError("value is outside the supported numeric range")
    unit = str(unit or "").strip()[:40]
    source = _required(source, "source", 40)
    note = str(note or "").strip()[:2000]
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO clinical_observation(child_id,domain,measure,value,unit,observed_on,source,note,recorded_by,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (child_id, domain, measure, number, unit, observed, source, note, actor, now),
        )
        observation_id = int(cur.lastrowid)
    live.log(actor, "clinical_observation.create", child_id,
             f"observation_id={observation_id}; measure={measure}", path=db_path)
    return observation_id


def outcome_timeline(child_id: str, measure: str | None = None, path=None) -> list[dict]:
    db_path = path or live.LIVE_DB
    query = "SELECT * FROM clinical_observation WHERE child_id=?"
    params: list[Any] = [child_id]
    if measure:
        query += " AND measure=?"
        params.append(measure)
    query += " ORDER BY observed_on,id"
    with live.connect(db_path) as conn:
        return [dict(r) for r in conn.execute(query, params)]


def validate_assessment_payload(payload: dict[str, Any]) -> list[dict[str, str]]:
    """Return actionable validation issues without modifying submitted values.

    Empty and NaN values represent unrecorded fields in the canonical form and
    are allowed. Non-finite numbers are rejected so they cannot reach scoring
    or be persisted as apparently valid clinical measurements.
    """
    issues: list[dict[str, str]] = []
    if not isinstance(payload, dict):
        return [{"field": "$", "code": "type", "message": "Assessment must be an object."}]

    def missing(value: Any) -> bool:
        if value is None or value == "":
            return True
        try:
            return isnan(float(value))
        except (TypeError, ValueError):
            return False

    for key, value in payload.items():
        if missing(value):
            continue
        if key.startswith("perf."):
            try:
                number = float(value)
            except (TypeError, ValueError):
                issues.append({"field": key, "code": "numeric", "message": "Expected a numeric severity score."})
                continue
            if not isfinite(number) or not 0 <= number <= 1:
                issues.append({"field": key, "code": "range", "message": "Severity score must be a finite number between 0 and 1."})
        elif key.startswith("adl."):
            try:
                number = float(value)
            except (TypeError, ValueError):
                issues.append({"field": key, "code": "numeric", "message": "Expected an ADL dependence level of 0, 1 or 2."})
                continue
            if not isfinite(number) or number not in (0, 1, 2):
                issues.append({"field": key, "code": "adl_range", "message": "ADL dependence must be 0 (independent), 1 (partial) or 2 (dependent)."})
        elif key == "child.age_months":
            try:
                age = float(value)
            except (TypeError, ValueError):
                age = float("nan")
            if not isfinite(age) or not 0 <= age <= 240:
                issues.append({"field": key, "code": "age_range", "message": "Age must be a finite number between 0 and 240 months."})
    return issues


def schedule_appointment(
    child_id: str, therapist: str, starts_at: str, ends_at: str,
    created_by: str, appointment_type: str = "therapy", notes: str = "",
    path=None,
) -> int:
    """Book an appointment; reject invalid intervals and active conflicts."""
    db_path = path or live.LIVE_DB
    _child_exists(child_id, db_path)
    therapist = _required(therapist, "therapist", 120)
    actor = _required(created_by, "created_by", 120)
    try:
        start = datetime.fromisoformat(starts_at)
        end = datetime.fromisoformat(ends_at)
    except (TypeError, ValueError):
        raise ValueError("appointment times must be ISO datetimes") from None
    if start.tzinfo != end.tzinfo:
        raise ValueError("appointment start and end must use the same timezone convention")
    if end <= start:
        raise ValueError("appointment end must be after start")
    if (end - start).total_seconds() > 8 * 3600:
        raise ValueError("appointment cannot exceed eight hours")
    if appointment_type not in APPOINTMENT_TYPES:
        raise ValueError("invalid appointment type")
    with live.connect(db_path) as conn:
        conflict = conn.execute(
            "SELECT id FROM therapy_appointment WHERE therapist=? AND status='scheduled' "
            "AND starts_at < ? AND ends_at > ? LIMIT 1",
            (therapist, end.isoformat(), start.isoformat()),
        ).fetchone()
        if conflict:
            raise ValueError(f"therapist already has an appointment during this interval (id={conflict['id']})")
        child_conflict = conn.execute(
            "SELECT id FROM therapy_appointment WHERE child_id=? AND status='scheduled' "
            "AND starts_at < ? AND ends_at > ? LIMIT 1",
            (child_id, end.isoformat(), start.isoformat()),
        ).fetchone()
        if child_conflict:
            raise ValueError(f"child already has an appointment during this interval (id={child_conflict['id']})")
        now = datetime.now().replace(microsecond=0).isoformat()
        cur = conn.execute(
            "INSERT INTO therapy_appointment(child_id,therapist,starts_at,ends_at,appointment_type,status,notes,created_by,created_at) "
            "VALUES(?,?,?,?,?,'scheduled',?,?,?)",
            (child_id, therapist, start.isoformat(), end.isoformat(),
             appointment_type, str(notes or "").strip()[:2000], actor, now),
        )
        appointment_id = int(cur.lastrowid)
    live.log(actor, "appointment.schedule", child_id,
             f"appointment_id={appointment_id}; therapist={therapist}", path=db_path)
    return appointment_id


def update_appointment_status(appointment_id: int, status: str, actor: str, path=None) -> bool:
    db_path = path or live.LIVE_DB
    if status not in APPOINTMENT_STATUSES:
        raise ValueError("invalid appointment status")
    actor = _required(actor, "actor", 120)
    with live.connect(db_path) as conn:
        row = conn.execute("SELECT child_id,status FROM therapy_appointment WHERE id=?",
                           (int(appointment_id),)).fetchone()
        if row is None:
            return False
        conn.execute("UPDATE therapy_appointment SET status=? WHERE id=?",
                     (status, int(appointment_id)))
    live.log(actor, "appointment.status", row["child_id"],
             f"appointment_id={appointment_id}; {row['status']}->{status}", path=db_path)
    return True


def list_appointments(
    from_at: str, to_at: str, therapist: str | None = None,
    path=None, child_id: str | None = None,
) -> list[dict]:
    db_path = path or live.LIVE_DB
    start, end = datetime.fromisoformat(from_at), datetime.fromisoformat(to_at)
    if end <= start:
        raise ValueError("to_at must be later than from_at")
    query = "SELECT * FROM therapy_appointment WHERE starts_at < ? AND ends_at > ?"
    params: list[Any] = [end.isoformat(), start.isoformat()]
    if therapist:
        query += " AND therapist=?"
        params.append(therapist)
    if child_id:
        query += " AND child_id=?"
        params.append(child_id)
    query += " ORDER BY starts_at"
    with live.connect(db_path) as conn:
        return [dict(r) for r in conn.execute(query, params)]


def caseload_summary(path=None) -> list[dict]:
    db_path = path or live.LIVE_DB
    with live.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT therapist, COUNT(*) AS scheduled_appointments, "
            "COUNT(DISTINCT child_id) AS children "
            "FROM therapy_appointment WHERE status='scheduled' "
            "GROUP BY therapist ORDER BY therapist"
        )
        return [dict(r) for r in rows]


def child_progress_summary(child_id: str, path=None) -> dict[str, Any]:
    """Summarise observed measures using first/last values, not a clinical judgement."""
    timeline = outcome_timeline(child_id, path=path)
    grouped: dict[str, list[dict]] = {}
    for row in timeline:
        grouped.setdefault(row["measure"], []).append(row)
    measures = {}
    for name, values in grouped.items():
        first, last = values[0], values[-1]
        measures[name] = {
            "observations": len(values),
            "first_value": first["value"], "first_date": first["observed_on"],
            "latest_value": last["value"], "latest_date": last["observed_on"],
            "numeric_change": round(float(last["value"]) - float(first["value"]), 4),
            "unit": last["unit"],
        }
    return {"child_id": child_id, "measures": measures,
            "observation_count": len(timeline)}



def longitudinal_progress_report(
    child_id: str, from_date: str | None = None,
    to_date: str | None = None, path=None,
) -> dict[str, Any]:
    """Return date-bounded, unit-safe measure trajectories for clinician review.

    Series are grouped by domain, measure and unit so unlike measurements are
    never combined. Numeric change is descriptive only; its clinical meaning
    depends on the measure's scoring direction and context.
    """
    db_path = path or live.LIVE_DB
    _child_exists(child_id, db_path)
    start = _iso_date(from_date, "from_date") if from_date else None
    end = _iso_date(to_date, "to_date") if to_date else None
    if start and end and end < start:
        raise ValueError("to_date cannot be earlier than from_date")

    query = "SELECT * FROM clinical_observation WHERE child_id=?"
    params: list[Any] = [child_id]
    if start:
        query += " AND observed_on>=?"
        params.append(start)
    if end:
        query += " AND observed_on<=?"
        params.append(end)
    query += " ORDER BY observed_on,id"
    with live.connect(db_path) as conn:
        rows = [dict(row) for row in conn.execute(query, params)]

    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        key = (row["domain"], row["measure"], row["unit"])
        grouped.setdefault(key, []).append(row)

    series = []
    for (domain, measure, unit), values in grouped.items():
        numbers = [float(item["value"]) for item in values]
        first, latest = values[0], values[-1]
        first_day = date.fromisoformat(first["observed_on"])
        latest_day = date.fromisoformat(latest["observed_on"])
        series.append({
            "domain": domain,
            "measure": measure,
            "unit": unit,
            "observation_count": len(values),
            "first_value": numbers[0],
            "first_date": first["observed_on"],
            "latest_value": numbers[-1],
            "latest_date": latest["observed_on"],
            "numeric_change": round(numbers[-1] - numbers[0], 4),
            "minimum": min(numbers),
            "maximum": max(numbers),
            "mean": round(sum(numbers) / len(numbers), 4),
            "elapsed_days": (latest_day - first_day).days,
            "observations": [{
                "id": item["id"],
                "observed_on": item["observed_on"],
                "value": item["value"],
                "source": item["source"],
                "recorded_by": item["recorded_by"],
            } for item in values],
        })
    series.sort(key=lambda item: (item["domain"], item["measure"], item["unit"]))
    return {
        "child_id": child_id,
        "from_date": start,
        "to_date": end,
        "observation_count": len(rows),
        "series_count": len(series),
        "series": series,
        "interpretation": (
            "Numeric changes are descriptive. They do not indicate improvement "
            "or deterioration without measure-specific clinical interpretation."
        ),
    }


def export_outcomes_csv(child_id: str | None = None, path=None) -> str:
    """Export only operational outcome observations; callers control file delivery."""
    db_path = path or live.LIVE_DB
    query = "SELECT child_id,domain,measure,value,unit,observed_on,source,recorded_by FROM clinical_observation"
    params: tuple = ()
    if child_id:
        query += " WHERE child_id=?"
        params = (child_id,)
    query += " ORDER BY child_id,measure,observed_on,id"
    with live.connect(db_path) as conn:
        rows = [dict(r) for r in conn.execute(query, params)]
    output = io.StringIO(newline="")
    fields = ["child_id","domain","measure","value","unit","observed_on","source","recorded_by"]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()



PRACTICE_STATUSES = {"completed", "partial", "skipped"}


def record_activity_practice(
    plan_id: int, activity_id: int, performed_on: str, status: str,
    recorded_by: str, repetitions: int | None = None,
    duration_minutes: int | None = None, assistance_level: str = "",
    note: str = "", path=None,
) -> int:
    """Append a dated home/clinic practice entry to an activity in its plan.

    Entries are append-only. The plan/activity relationship is checked in the
    same transaction as the insert, preventing cross-plan activity references.
    """
    db_path = path or live.LIVE_DB
    actor = _required(recorded_by, "recorded_by", 120)
    performed = _iso_date(performed_on, "performed_on")
    if status not in PRACTICE_STATUSES:
        raise ValueError("status must be completed, partial or skipped")

    def optional_count(value, field, maximum):
        if value is None or value == "":
            return None
        try:
            number = int(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{field} must be a whole number") from None
        if str(value).strip() not in (str(number), f"+{number}") and not isinstance(value, int):
            raise ValueError(f"{field} must be a whole number")
        if not 0 <= number <= maximum:
            raise ValueError(f"{field} must be between 0 and {maximum}")
        return number

    reps = optional_count(repetitions, "repetitions", 10000)
    duration = optional_count(duration_minutes, "duration_minutes", 480)
    assistance = str(assistance_level or "").strip()
    if len(assistance) > 80:
        raise ValueError("assistance_level must be at most 80 characters")
    clean_note = str(note or "").strip()
    if len(clean_note) > 2000:
        raise ValueError("note must be at most 2000 characters")
    if status == "skipped" and (reps not in (None, 0) or duration not in (None, 0)):
        raise ValueError("skipped practice cannot record repetitions or duration")

    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db_path) as conn:
        relationship = conn.execute(
            "SELECT p.child_id, a.activity FROM therapy_plan p "
            "JOIN therapy_plan_activity a ON a.plan_id=p.id "
            "WHERE p.id=? AND a.id=?",
            (int(plan_id), int(activity_id)),
        ).fetchone()
        if relationship is None:
            raise ValueError("activity does not belong to the specified plan")
        cur = conn.execute(
            "INSERT INTO therapy_activity_practice("
            "plan_id,activity_id,performed_on,status,repetitions,duration_minutes,"
            "assistance_level,note,recorded_by,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (int(plan_id), int(activity_id), performed, status, reps, duration,
             assistance, clean_note, actor, now),
        )
        entry_id = int(cur.lastrowid)
    live.log(actor, "therapy_activity.practice", relationship["child_id"],
             f"practice_id={entry_id}; plan_id={plan_id}; activity_id={activity_id}; status={status}",
             path=db_path)
    return entry_id


def activity_practice_report(
    child_id: str, from_date: str | None = None,
    to_date: str | None = None, path=None,
) -> dict[str, Any]:
    """Summarise recorded practice by plan/activity without imputing missing days.

    Completion percentage uses completed entries divided by all logged entries.
    It is a record-based measure, not proof of adherence on unrecorded days.
    """
    db_path = path or live.LIVE_DB
    _child_exists(child_id, db_path)
    start = _iso_date(from_date, "from_date") if from_date else None
    end = _iso_date(to_date, "to_date") if to_date else None
    if start and end and end < start:
        raise ValueError("to_date cannot be earlier than from_date")
    query = (
        "SELECT p.id AS plan_id,p.title AS plan_title,a.id AS activity_id,"
        "a.activity,a.domain,COUNT(r.id) AS logged_entries,"
        "SUM(CASE WHEN r.status='completed' THEN 1 ELSE 0 END) AS completed,"
        "SUM(CASE WHEN r.status='partial' THEN 1 ELSE 0 END) AS partial,"
        "SUM(CASE WHEN r.status='skipped' THEN 1 ELSE 0 END) AS skipped,"
        "SUM(CASE WHEN r.status='completed' THEN COALESCE(r.duration_minutes,0) ELSE 0 END) "
        "AS completed_minutes "
        "FROM therapy_plan p JOIN therapy_plan_activity a ON a.plan_id=p.id "
        "LEFT JOIN therapy_activity_practice r ON r.plan_id=p.id AND r.activity_id=a.id"
    )
    params: list[Any] = [child_id]
    filters = ["p.child_id=?"]
    if start:
        filters.append("(r.id IS NULL OR r.performed_on>=?)")
        params.append(start)
    if end:
        filters.append("(r.id IS NULL OR r.performed_on<=?)")
        params.append(end)
    query += " WHERE " + " AND ".join(filters)
    query += " GROUP BY p.id,a.id ORDER BY p.start_on DESC,p.id,a.sort_order,a.id"
    with live.connect(db_path) as conn:
        rows = [dict(row) for row in conn.execute(query, params)]
        entries = conn.execute(
            "SELECT COUNT(*) AS total FROM therapy_activity_practice r "
            "JOIN therapy_plan p ON p.id=r.plan_id WHERE p.child_id=?"
            + (" AND r.performed_on>=?" if start else "")
            + (" AND r.performed_on<=?" if end else ""),
            tuple([child_id] + ([start] if start else []) + ([end] if end else [])),
        ).fetchone()["total"]
    for row in rows:
        total = int(row["logged_entries"] or 0)
        row["completion_percent"] = round(
            100 * int(row["completed"] or 0) / total, 1
        ) if total else None
        for key in ("completed", "partial", "skipped", "completed_minutes"):
            row[key] = int(row[key] or 0)
    return {
        "child_id": child_id,
        "from_date": start,
        "to_date": end,
        "entry_count": int(entries),
        "activities": rows,
        "interpretation": (
            "Completion percentage is based only on logged practice entries. "
            "Unrecorded days are unknown and are not counted as missed practice."
        ),
    }
