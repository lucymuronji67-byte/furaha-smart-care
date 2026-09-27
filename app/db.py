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
from otsupport import schema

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
    """Engagement for the full cohort, calculated in one database query."""
    window_days = 28
    since = (today() - timedelta(days=window_days)).isoformat()
    with connect(path) as conn:
        rows = conn.execute("""
            WITH programmes AS (
                SELECT child_id, SUM(target_per_week) AS weekly_target
                FROM home_programme WHERE active = 1 GROUP BY child_id
            ), logs AS (
                SELECT child_id,
                    SUM(CASE WHEN logged_on >= ? THEN 1 ELSE 0 END) AS logs_in_window,
                    SUM(CASE WHEN logged_on >= ? THEN completed ELSE 0 END) AS completed_in_window,
                    MAX(logged_on) AS last_log
                FROM activity_log GROUP BY child_id
            )
            SELECT p.child_id, p.weekly_target, l.logs_in_window,
                   l.completed_in_window, l.last_log
            FROM programmes p LEFT JOIN logs l ON l.child_id = p.child_id
        """, (since, since)).fetchall()

    results = []
    for row in rows:
        weekly_target = int(row["weekly_target"] or 0)
        logged = int(row["logs_in_window"] or 0)
        completed = int(row["completed_in_window"] or 0)
        expected = weekly_target * (window_days / 7.0)
        adherence = completed / expected if expected else None
        last_log = row["last_log"]
        days_since_last = days_since(last_log)
        if days_since_last is None:
            status = "never logged"
        elif days_since_last > 21:
            status = "silent"
        elif adherence is not None and adherence < 0.4:
            status = "struggling"
        elif adherence is not None and adherence >= 0.8:
            status = "on track"
        else:
            status = "partial"
        results.append({
            "child_id": row["child_id"], "logs_in_window": logged,
            "completed_in_window": completed, "weekly_target": weekly_target,
            "expected_in_window": round(expected, 1),
            "adherence": round(adherence, 3) if adherence is not None else None,
            "last_log": last_log, "days_since_log": days_since_last,
            "status": status, "window_days": window_days,
        })
    return results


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
def export_child_excel(child_id: str, destination, path: Path = DB_PATH) -> Path:
    """Export one child's complete record to a single Excel workbook."""

    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with connect(path) as conn:
        # ---------------------------------------------------------
        # CHILD INFORMATION
        # ---------------------------------------------------------
        child_row = conn.execute(
            "SELECT * FROM child WHERE child_id = ?",
            (child_id,),
        ).fetchone()

        if not child_row:
            raise ValueError(f"Child not found: {child_id}")

        child = dict(child_row)

        # ---------------------------------------------------------
        # ASSESSMENTS
        # ---------------------------------------------------------
        assessments = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM assessment "
                "WHERE child_id = ? "
                "ORDER BY assessed_on ASC, id ASC",
                (child_id,),
            )
        ]

        # ---------------------------------------------------------
        # VISITS
        # ---------------------------------------------------------
        visits = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM visit "
                "WHERE child_id = ? "
                "ORDER BY visited_on ASC, id ASC",
                (child_id,),
            )
        ]

        # ---------------------------------------------------------
        # PREDICTION FEEDBACK
        # ---------------------------------------------------------
        feedback = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM prediction_feedback "
                "WHERE child_id = ? "
                "ORDER BY created_at ASC, id ASC",
                (child_id,),
            )
        ]

        # ---------------------------------------------------------
        # OBSERVED OUTCOMES
        # ---------------------------------------------------------
        outcomes = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM observed_outcome "
                "WHERE child_id = ? "
                "ORDER BY observed_on ASC, id ASC",
                (child_id,),
            )
        ]

    # =============================================================
    # CREATE EXCEL WORKBOOK
    # =============================================================

    wb = Workbook()

    child_columns = [
        "child_id",
        "display_ref",
        "site",
        "date_of_birth",
        "sex",
        "guardian_relationship",
        "guardian_phone",
        "delivery_mode",
        "payment_status",
        "created_at",
        "created_by",
        "active",
        "consent_data_use",
        "consent_decision_support",
        "consent_recorded_on",
        "consent_recorded_by",
    ]

    # Remove default sheet
    ws = wb.active
    ws.title = "Child Record"

    # ---------------------------------------------------------
    # CHILD RECORD SHEET
    # ---------------------------------------------------------

    export_child = dict(child)
    export_child["child_id"] = child_id

    for key in list(export_child.keys()):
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
            export_child.pop(key, None)

    ordered = {}
    for key in child_columns:
        if key in export_child:
            ordered[key] = export_child.get(key)
    for key in export_child:
        if key not in ordered:
            ordered[key] = export_child.get(key)

    ws.append(child_columns)
    ws.append([ordered.get(column, "") for column in child_columns])

    # ---------------------------------------------------------
    # ASSESSMENTS SHEET
    # ---------------------------------------------------------

    assessment_ws = wb.create_sheet("Assessments")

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
            return ""
        if isinstance(value, bool):
            return "Achieved" if value else "Not Achieved"
        if isinstance(value, (int, float)):
            return "Achieved" if float(value) > 0 else "Not Achieved"
        text = str(value).strip().lower()
        if not text:
            return ""
        if text in {"achieved", "independent", "yes", "true", "full", "good", "normal", "past midline", "completed"}:
            return "Achieved"
        if any(token in text for token in ["not achieved", "not walking", "not sitting", "not standing", "not rolling", "partial", "with support", "half way", "average", "moderate", "poor", "needs prompting", "with assistance", "still on diapers", "dependent", "depedent", "unable", "over responsive", "under responsive", "hypoactive", "hyperactive", "over stimulated", "under stimulated", "hypo sensitive", "hyper sensitive"]):
            return "Not Achieved"
        return "Achieved" if text in {"yes", "y", "1", "true", "full", "good"} else "Not Achieved"

    if assessments:
        rows = []

        for assessment in assessments:
            row = {}

            for key, value in assessment.items():
                if key not in {"payload", "predictions"}:
                    row[key] = value

            payload = assessment.get("payload") or {}
            predictions = assessment.get("predictions") or []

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

            rows.append(row)

        performance_columns = ["gross_motor", "fine_motor", "sensory"]
        explicit_performance_items = [
            "head_control", "trunk_stability", "rolling_over", "sitting",
            "crawling", "standing", "walking", "eye_tracking",
            "eye_hand_coordination", "bilateral_hand_use", "grasp",
            "manipulation", "release", "muscle_tone", "auditory",
            "vestibular", "visual", "tactile",
        ]
        adl_columns = [
            "feeding", "dressing", "toileting", "hygiene",
            "communication", "play_leisure", "school",
        ]
        preferred_order = [
            "id", "child_id", "assessed_on", "assessed_by", "notes", "created_at",
        ]

        assessment_columns = []
        for key in preferred_order:
            if any(key in row for row in rows):
                assessment_columns.append(key)
        for key in performance_columns:
            if any(key in row for row in rows):
                assessment_columns.append(key)
        for item in explicit_performance_items:
            key = f"assessment_perf.{item}"
            if any(key in row for row in rows):
                assessment_columns.append(key)
            status_key = f"assessment_status.{item}"
            if any(status_key in row for row in rows):
                assessment_columns.append(status_key)
        for item in adl_columns:
            key = f"assessment_adl.{item}"
            if any(key in row for row in rows):
                assessment_columns.append(key)
            status_key = f"assessment_adl_status.{item}"
            if any(status_key in row for row in rows):
                assessment_columns.append(status_key)
        for row in rows:
            for key in row:
                if key not in assessment_columns and key.startswith("assessment_"):
                    assessment_columns.append(key)
        for row in rows:
            for key in row:
                if key not in assessment_columns and key in {"gross_motor", "fine_motor", "sensory"}:
                    assessment_columns.append(key)
        for row in rows:
            for key in row:
                if key not in assessment_columns:
                    assessment_columns.append(key)

        assessment_ws.append(assessment_columns)

        for row in rows:
            assessment_ws.append(
                [row.get(column, "") for column in assessment_columns]
            )

    else:
        assessment_ws.append(["No assessments recorded"])

    # ---------------------------------------------------------
    # VISITS SHEET
    # ---------------------------------------------------------

    visit_ws = wb.create_sheet("Therapy Visits")

    if visits:
        visit_columns = list(visits[0].keys())
        visit_ws.append(visit_columns)

        for visit in visits:
            visit_ws.append(
                [visit.get(column, "") for column in visit_columns]
            )
    else:
        visit_ws.append(["No therapy visits recorded"])

    # ---------------------------------------------------------
    # PREDICTION FEEDBACK SHEET
    # ---------------------------------------------------------

    feedback_ws = wb.create_sheet("Prediction Feedback")

    if feedback:
        feedback_columns = list(feedback[0].keys())
        feedback_ws.append(feedback_columns)

        for row in feedback:
            feedback_ws.append(
                [row.get(column, "") for column in feedback_columns]
            )
    else:
        feedback_ws.append(["No prediction feedback recorded"])

    # ---------------------------------------------------------
    # OBSERVED OUTCOMES SHEET
    # ---------------------------------------------------------

    outcome_ws = wb.create_sheet("Observed Outcomes")

    if outcomes:
        outcome_columns = list(outcomes[0].keys())
        outcome_ws.append(outcome_columns)

        for row in outcomes:
            outcome_ws.append(
                [row.get(column, "") for column in outcome_columns]
            )
    else:
        outcome_ws.append(["No observed outcomes recorded"])

    # =============================================================
    # FORMAT ALL SHEETS
    # =============================================================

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
                    value_length = len(str(cell.value or ""))
                    max_length = max(max_length, value_length)
                except Exception:
                    pass

            width = min(max(max_length + 2, 12), 45)

            sheet.column_dimensions[
                get_column_letter(column_cells[0].column)
            ].width = width

    wb.save(destination)

    return destination
