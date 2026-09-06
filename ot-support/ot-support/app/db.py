"""Daily activity monitoring store.

The assessment export is one row per child. Nothing in it is longitudinal, so
trajectory modelling is impossible on the historical data alone. This is the
component that fixes that: caregivers log the prescribed home programme, and
those logs accumulate into the dataset the current one can never be.

SQLite on purpose. A single clinic's monitoring data is small, the deployment
target is modest hardware with unreliable power, and a file that can be copied
to a USB stick is an operational feature, not a compromise.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterator

from app.clock import days_since, stamp, today
from app.paths import db_path

DB_PATH = db_path("monitoring.sqlite3")

SCHEMA = """
CREATE TABLE IF NOT EXISTS home_programme (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id      TEXT NOT NULL,
    activity      TEXT NOT NULL,
    domain        TEXT NOT NULL,
    target_per_week INTEGER NOT NULL DEFAULT 5,
    prescribed_by TEXT,
    created_at    TEXT NOT NULL,
    active        INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS activity_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id      TEXT NOT NULL,
    programme_id  INTEGER,
    logged_on     TEXT NOT NULL,
    completed     INTEGER NOT NULL DEFAULT 1,
    difficulty    INTEGER,
    minutes       INTEGER,
    note          TEXT,
    client_ref    TEXT,
    created_at    TEXT NOT NULL,
    FOREIGN KEY (programme_id) REFERENCES home_programme(id)
);

CREATE TABLE IF NOT EXISTS adl_checkin (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id      TEXT NOT NULL,
    logged_on     TEXT NOT NULL,
    domain        TEXT NOT NULL,
    dependence    INTEGER NOT NULL,
    note          TEXT,
    client_ref    TEXT,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chart_draft (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    title         TEXT NOT NULL,
    spec          TEXT NOT NULL,
    note          TEXT,
    created_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_log_child   ON activity_log(child_id, logged_on);
CREATE INDEX IF NOT EXISTS idx_check_child ON adl_checkin(child_id, logged_on);
CREATE INDEX IF NOT EXISTS idx_prog_child  ON home_programme(child_id, active);
CREATE UNIQUE INDEX IF NOT EXISTS idx_log_client   ON activity_log(client_ref) WHERE client_ref IS NOT NULL AND client_ref <> '';
CREATE UNIQUE INDEX IF NOT EXISTS idx_check_client ON adl_checkin(client_ref) WHERE client_ref IS NOT NULL AND client_ref <> '';
"""

ADL_DOMAINS = ["feeding", "dressing", "toileting", "hygiene", "play_leisure"]
PROGRAMME_DOMAINS = ["gross_motor", "fine_motor", "sensory", "adl", "play", "communication"]
DEPENDENCE_LABELS = {0: "Independent", 1: "With some help", 2: "Fully dependent"}


@contextmanager
def connect(path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(path: Path = DB_PATH) -> None:
    with connect(path) as conn:
        # Databases created before offline sync existed lack client_ref; add it
        # before the schema script tries to build a unique index on it.
        for table in ("activity_log", "adl_checkin"):
            existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
            if existing and "client_ref" not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN client_ref TEXT")
        conn.executescript(SCHEMA)


# ---------------------------------------------------------------------------
# Home programme
# ---------------------------------------------------------------------------

def add_programme(child_id: str, activity: str, domain: str,
                  target_per_week: int = 5, prescribed_by: str = "",
                  path: Path = DB_PATH) -> int:
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO home_programme (child_id, activity, domain, target_per_week,"
            " prescribed_by, created_at) VALUES (?,?,?,?,?,?)",
            (child_id, activity, domain, target_per_week, prescribed_by,
             stamp()),
        )
        return int(cur.lastrowid)


def get_programmes(child_id: str, active_only: bool = True,
                   path: Path = DB_PATH) -> list[dict[str, Any]]:
    query = "SELECT * FROM home_programme WHERE child_id = ?"
    if active_only:
        query += " AND active = 1"
    query += " ORDER BY created_at DESC"
    with connect(path) as conn:
        return [dict(r) for r in conn.execute(query, (child_id,))]


def deactivate_programme(programme_id: int, path: Path = DB_PATH) -> None:
    with connect(path) as conn:
        conn.execute("UPDATE home_programme SET active = 0 WHERE id = ?", (programme_id,))


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log_activity(child_id: str, programme_id: int | None, logged_on: str,
                 completed: bool = True, difficulty: int | None = None,
                 minutes: int | None = None, note: str = "",
                 client_ref: str = "", path: Path = DB_PATH) -> int:
    """`client_ref` makes an offline replay idempotent.

    A phone that queued entries with no signal will retry the whole batch; the
    unique index turns a duplicate into a no-op rather than a second log.
    """
    with connect(path) as conn:
        if client_ref:
            existing = conn.execute(
                "SELECT id FROM activity_log WHERE client_ref = ?",
                (client_ref,)).fetchone()
            if existing:
                return int(existing["id"])
        cur = conn.execute(
            "INSERT INTO activity_log (child_id, programme_id, logged_on, completed,"
            " difficulty, minutes, note, client_ref, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (child_id, programme_id, logged_on, int(completed), difficulty, minutes,
             note, client_ref or None, stamp()),
        )
        return int(cur.lastrowid)


def log_adl_checkin(child_id: str, logged_on: str, domain: str, dependence: int,
                    note: str = "", client_ref: str = "",
                    path: Path = DB_PATH) -> int:
    with connect(path) as conn:
        if client_ref:
            existing = conn.execute(
                "SELECT id FROM adl_checkin WHERE client_ref = ?",
                (client_ref,)).fetchone()
            if existing:
                return int(existing["id"])
        cur = conn.execute(
            "INSERT INTO adl_checkin (child_id, logged_on, domain, dependence, note,"
            " client_ref, created_at) VALUES (?,?,?,?,?,?,?)",
            (child_id, logged_on, domain, dependence, note, client_ref or None,
             stamp()),
        )
        return int(cur.lastrowid)


def recent_logs(child_id: str, days: int = 60, path: Path = DB_PATH) -> list[dict[str, Any]]:
    since = (today() - timedelta(days=days)).isoformat()
    with connect(path) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT l.*, p.activity, p.domain FROM activity_log l "
            "LEFT JOIN home_programme p ON p.id = l.programme_id "
            "WHERE l.child_id = ? AND l.logged_on >= ? ORDER BY l.logged_on DESC",
            (child_id, since))]


def adl_history(child_id: str, path: Path = DB_PATH) -> list[dict[str, Any]]:
    with connect(path) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM adl_checkin WHERE child_id = ? ORDER BY logged_on ASC",
            (child_id,))]


# ---------------------------------------------------------------------------
# Engagement signals
# ---------------------------------------------------------------------------

def engagement(child_id: str, window_days: int = 28,
               path: Path = DB_PATH) -> dict[str, Any]:
    """Observed engagement, computed from logs rather than predicted.

    This is the half the baseline model cannot see. A child whose predicted
    disengagement risk is moderate but who has not logged for three weeks is a
    call to make today; the prediction alone could never say that.
    """
    since = (today() - timedelta(days=window_days)).isoformat()
    with connect(path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n, SUM(completed) AS done, MAX(logged_on) AS last "
            "FROM activity_log WHERE child_id = ? AND logged_on >= ?",
            (child_id, since)).fetchone()
        targets = conn.execute(
            "SELECT COALESCE(SUM(target_per_week),0) AS weekly FROM home_programme "
            "WHERE child_id = ? AND active = 1", (child_id,)).fetchone()
        ever = conn.execute(
            "SELECT MAX(logged_on) AS last FROM activity_log WHERE child_id = ?",
            (child_id,)).fetchone()

    logged = int(row["n"] or 0)
    completed = int(row["done"] or 0)
    weekly_target = int(targets["weekly"] or 0)
    expected = weekly_target * (window_days / 7.0)
    adherence = (completed / expected) if expected > 0 else None

    last_log = ever["last"]
    days_since_last = days_since(last_log)

    if weekly_target == 0:
        status = "no programme"
    elif days_since_last is None:
        status = "never logged"
    elif days_since_last > 21:
        status = "silent"
    elif adherence is not None and adherence < 0.4:
        status = "struggling"
    elif adherence is not None and adherence >= 0.8:
        status = "on track"
    else:
        status = "partial"

    return {
        "logs_in_window": logged,
        "completed_in_window": completed,
        "weekly_target": weekly_target,
        "expected_in_window": round(expected, 1),
        "adherence": round(adherence, 3) if adherence is not None else None,
        "last_log": last_log,
        "days_since_log": days_since_last,
        "status": status,
        "window_days": window_days,
    }


def cohort_engagement(path: Path = DB_PATH) -> list[dict[str, Any]]:
    with connect(path) as conn:
        children = [r["child_id"] for r in conn.execute(
            "SELECT DISTINCT child_id FROM home_programme WHERE active = 1")]
    return [{"child_id": c, **engagement(c, path=path)} for c in children]


def adl_trend(child_id: str, path: Path = DB_PATH) -> dict[str, list[dict]]:
    """Per-domain dependence over time - the trajectory the export cannot show."""
    history = adl_history(child_id, path=path)
    trend: dict[str, list[dict]] = {}
    for entry in history:
        trend.setdefault(entry["domain"], []).append(
            {"date": entry["logged_on"], "dependence": entry["dependence"]})
    return trend


# ---------------------------------------------------------------------------
# Chart drafts
# ---------------------------------------------------------------------------

def save_draft(title: str, spec: dict[str, Any], note: str = "",
               path: Path = DB_PATH) -> int:
    """Persist a chart definition, not a rendered image.

    Storing the spec means a saved draft re-renders against whatever the data
    says today - a chart saved last month reflects this month's check-ins.
    """
    import json as _json
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO chart_draft (title, spec, note, created_at) VALUES (?,?,?,?)",
            (title, _json.dumps(spec), note,
             stamp()),
        )
        return int(cur.lastrowid)


def list_drafts(path: Path = DB_PATH) -> list[dict[str, Any]]:
    import json as _json
    with connect(path) as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM chart_draft ORDER BY created_at DESC")]
    for row in rows:
        try:
            row["spec"] = _json.loads(row["spec"])
        except (ValueError, TypeError):
            row["spec"] = {}
    return rows


def delete_draft(draft_id: int, path: Path = DB_PATH) -> None:
    with connect(path) as conn:
        conn.execute("DELETE FROM chart_draft WHERE id = ?", (draft_id,))


def stats(path: Path = DB_PATH) -> dict[str, int]:
    with connect(path) as conn:
        def count(table: str) -> int:
            return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

        # Every read must happen inside the context; the connection closes on exit.
        return {
            "children_monitored": int(conn.execute(
                "SELECT COUNT(DISTINCT child_id) FROM home_programme").fetchone()[0]),
            "programmes": count("home_programme"),
            "activity_logs": count("activity_log"),
            "adl_checkins": count("adl_checkin"),
            "chart_drafts": count("chart_draft"),
        }
