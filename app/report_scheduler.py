"""Persisted aggregate-report schedules and data-quality monitoring.

This module stores schedules and generated aggregate artifacts. It does not
send email or run an unsafe in-process timer: deployments should invoke
run_due_schedules from a protected cron request.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from app import analytics, live

CADENCES = {"weekly", "monthly"}


def _next_run(cadence: str, from_dt: datetime) -> datetime:
    if cadence == "weekly":
        return from_dt + timedelta(days=7)
    if cadence == "monthly":
        year = from_dt.year + (1 if from_dt.month == 12 else 0)
        month = 1 if from_dt.month == 12 else from_dt.month + 1
        # Clamp to the final day of the destination month.
        import calendar
        day = min(from_dt.day, calendar.monthrange(year, month)[1])
        return from_dt.replace(year=year, month=month, day=day)
    raise ValueError("cadence must be weekly or monthly")


def init_db(path=None) -> None:
    with live.connect(path or live.LIVE_DB) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS analytics_report_schedule (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_key TEXT NOT NULL,
            cadence TEXT NOT NULL,
            next_run_at TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            created_by TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS analytics_scheduled_report (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            schedule_id INTEGER NOT NULL,
            period_start TEXT NOT NULL,
            period_end TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(schedule_id, period_start, period_end)
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS analytics_quality_snapshot (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            metrics_json TEXT NOT NULL,
            issue_count INTEGER NOT NULL,
            created_at TEXT NOT NULL
        )""")


def create_schedule(report_key: str, cadence: str, actor: str, role: str,
                    first_run_at: str | None = None, path=None) -> dict:
    actor, role = analytics._authorize(actor, role)
    if role != "admin":
        raise PermissionError("only administrators can manage report schedules")
    if report_key not in analytics.REPORTS:
        raise ValueError("unsupported report_key")
    if cadence not in CADENCES:
        raise ValueError("cadence must be weekly or monthly")
    now = datetime.now().replace(microsecond=0)
    next_run = datetime.fromisoformat(first_run_at) if first_run_at else _next_run(cadence, now)
    if next_run <= now:
        raise ValueError("first_run_at must be in the future")
    with live.connect(path or live.LIVE_DB) as conn:
        cur = conn.execute(
            "INSERT INTO analytics_report_schedule(report_key,cadence,next_run_at,created_by,created_at) VALUES(?,?,?,?,?)",
            (report_key, cadence, next_run.isoformat(), actor, now.isoformat()))
        schedule_id = int(cur.lastrowid)
    live.log(actor, "analytics.schedule.create", str(schedule_id), report_key)
    return {"id": schedule_id, "report_key": report_key, "cadence": cadence,
            "next_run_at": next_run.isoformat(), "active": True}


def list_schedules(actor: str, role: str, path=None) -> list[dict]:
    actor, role = analytics._authorize(actor, role)
    with live.connect(path or live.LIVE_DB) as conn:
        rows = conn.execute(
            "SELECT id,report_key,cadence,next_run_at,active,created_by,created_at "
            "FROM analytics_report_schedule ORDER BY id DESC").fetchall()
    return [dict(row) for row in rows]


def run_due_schedules(now: datetime | None = None, path=None) -> dict:
    """Generate overdue aggregate reports and one quality snapshot per run."""
    db = path or live.LIVE_DB
    now = (now or datetime.now()).replace(microsecond=0)
    init_db(db)
    with live.connect(db) as conn:
        due = conn.execute(
            "SELECT id,report_key,cadence,next_run_at FROM analytics_report_schedule "
            "WHERE active=1 AND next_run_at<=? ORDER BY id", (now.isoformat(),)).fetchall()
    generated = []
    for item in due:
        schedule_id = int(item["id"])
        cadence = str(item["cadence"])
        period_end = now.date() - timedelta(days=1)
        period_start = period_end - (timedelta(days=6) if cadence == "weekly" else timedelta(days=29))
        start_on, end_on = period_start.isoformat(), period_end.isoformat()
        payload = analytics._report(str(item["report_key"]), start_on, end_on, path=db)
        with live.connect(db) as conn:
            cur = conn.execute(
                "INSERT INTO analytics_scheduled_report"
                "(schedule_id,period_start,period_end,payload_json,created_at) VALUES(?,?,?,?,?) "
                "ON CONFLICT(schedule_id,period_start,period_end) DO NOTHING",
                (schedule_id, start_on, end_on, json.dumps(payload, sort_keys=True), now.isoformat()))
            inserted = cur.rowcount > 0
            next_run = _next_run(cadence, datetime.fromisoformat(str(item["next_run_at"])))
            while next_run <= now:
                next_run = _next_run(cadence, next_run)
            conn.execute("UPDATE analytics_report_schedule SET next_run_at=? WHERE id=?",
                         (next_run.isoformat(), schedule_id))
        if inserted:
            generated.append({"schedule_id": schedule_id, "report_key": item["report_key"],
                              "period_start": start_on, "period_end": end_on})
    metrics = analytics.data_quality_summary(path=db)
    issue_keys = [key for key, value in metrics.items()
                  if key != "privacy" and isinstance(value, int) and
                  (key.startswith("children_missing") or key.startswith("visits_without") or
                   key.startswith("assessments_without") or key.startswith("consented_children_missing"))]
    issue_count = sum(int(metrics[key]) for key in issue_keys)
    with live.connect(db) as conn:
        conn.execute(
            "INSERT INTO analytics_quality_snapshot(metrics_json,issue_count,created_at) VALUES(?,?,?)",
            (json.dumps(metrics, sort_keys=True), issue_count, now.isoformat()))
    live.log("system", "analytics.quality.snapshot", "", f"aggregate issues={issue_count}", path=db)
    return {"generated": generated, "quality_issue_count": issue_count,
            "quality_metrics": metrics}


def quality_history(limit: int = 30, path=None) -> list[dict]:
    limit = int(limit)
    if not 1 <= limit <= 365:
        raise ValueError("limit must be between 1 and 365")
    with live.connect(path or live.LIVE_DB) as conn:
        rows = conn.execute(
            "SELECT id,issue_count,created_at,metrics_json FROM analytics_quality_snapshot "
            "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{"id": int(row["id"]), "issue_count": int(row["issue_count"]),
             "created_at": row["created_at"], "metrics": json.loads(row["metrics_json"])}
            for row in rows]
