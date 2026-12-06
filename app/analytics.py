"""Permission-aware aggregate analytics and auditable report exports.

Only allow-listed aggregate reports can be exported. No child-level rows,
clinical notes, identifiers, or raw assessment payloads are included.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from datetime import datetime
from app import live, reporting

ALLOWED_ROLES = {"admin", "therapist"}
REPORTS = {"clinical_activity", "quality_safeguarding"}


def _authorize(actor: str, role: str) -> tuple[str, str]:
    actor, role = str(actor or "").strip(), str(role or "").strip().lower()
    if not actor or len(actor) > 120:
        raise ValueError("actor is required")
    if role not in ALLOWED_ROLES:
        raise PermissionError("role is not permitted to export aggregate reports")
    return actor, role


def data_quality_summary(path=None) -> dict:
    """Return counts of completeness and relationship issues, never row details."""
    db = path or live.LIVE_DB
    with live.connect(db) as conn:
        children = int(conn.execute("SELECT COUNT(*) FROM child WHERE active=1").fetchone()[0])
        missing_ref = int(conn.execute(
            "SELECT COUNT(*) FROM child WHERE active=1 AND "
            "(display_ref IS NULL OR TRIM(display_ref)='')").fetchone()[0])
        missing_created_by = int(conn.execute(
            "SELECT COUNT(*) FROM child WHERE active=1 AND "
            "(created_by IS NULL OR TRIM(created_by)='')").fetchone()[0])
        visits = int(conn.execute("SELECT COUNT(*) FROM visit WHERE active=1").fetchone()[0])
        orphan_visits = int(conn.execute(
            "SELECT COUNT(*) FROM visit v LEFT JOIN child c ON c.child_id=v.child_id "
            "WHERE v.active=1 AND c.child_id IS NULL").fetchone()[0])
        assessments = int(conn.execute("SELECT COUNT(*) FROM assessment").fetchone()[0])
        orphan_assessments = int(conn.execute(
            "SELECT COUNT(*) FROM assessment a LEFT JOIN child c ON c.child_id=a.child_id "
            "WHERE c.child_id IS NULL").fetchone()[0])
        missing_consent_record = int(conn.execute(
            "SELECT COUNT(*) FROM child WHERE active=1 AND "
            "(consent_data_use=1 OR consent_decision_support=1) "
            "AND (consent_recorded_on IS NULL OR consent_recorded_by IS NULL)").fetchone()[0])
    return {
        "active_children": children,
        "children_missing_display_reference": missing_ref,
        "children_missing_creator": missing_created_by,
        "active_visits": visits,
        "visits_without_child_record": orphan_visits,
        "assessments": assessments,
        "assessments_without_child_record": orphan_assessments,
        "consented_children_missing_consent_metadata": missing_consent_record,
        "privacy": "aggregate_counts_only",
    }


def _report(report_key: str, start_on: str, end_on: str, path=None) -> dict:
    if report_key == "clinical_activity":
        return reporting.clinical_activity_report(start_on, end_on, path=path)
    if report_key == "quality_safeguarding":
        return reporting.quality_safeguarding_report(start_on, end_on, path=path)
    raise ValueError("unsupported report_key")


def _rows(payload: dict) -> list[tuple[str, str]]:
    """Flatten a nested aggregate report into stable CSV metric/value rows."""
    rows: list[tuple[str, str]] = []
    def walk(prefix: str, value) -> None:
        if isinstance(value, dict):
            for key in sorted(value):
                walk(f"{prefix}.{key}" if prefix else str(key), value[key])
        elif isinstance(value, (list, tuple)):
            rows.append((prefix, json.dumps(value, separators=(",", ":"))))
        else:
            rows.append((prefix, str(value)))
    walk("", payload)
    return rows


def export_aggregate_report(report_key: str, start_on: str, end_on: str,
                            actor: str, role: str, path=None) -> dict:
    """Build a CSV in memory and persist an audit record for the export."""
    actor, role = _authorize(actor, role)
    payload = _report(str(report_key or "").strip(), start_on, end_on, path=path)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["metric", "value"])
    rows = _rows(payload)
    writer.writerows(rows)
    content = buffer.getvalue().encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    db, now = path or live.LIVE_DB, datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            """INSERT INTO analytics_export_audit
               (report_key,start_on,end_on,actor,role,row_count,sha256,created_at)
               VALUES(?,?,?,?,?,?,?,?)""",
            (report_key, payload["period"]["start_on"], payload["period"]["end_on"],
             actor, role, len(rows), digest, now))
        export_id = int(cur.lastrowid)
    live.log(actor, "analytics.report.export", f"export:{export_id}",
             f"{report_key} rows={len(rows)} sha256={digest}", path=db)
    return {"export_id": export_id, "filename": f"{report_key}_{start_on}_{end_on}.csv",
            "content": content, "content_type": "text/csv; charset=utf-8",
            "row_count": len(rows), "sha256": digest}


def list_export_audit(actor: str, role: str, limit: int = 50, path=None) -> list[dict]:
    actor, role = _authorize(actor, role)
    limit = int(limit)
    if not 1 <= limit <= 200:
        raise ValueError("limit must be between 1 and 200")
    with live.connect(path or live.LIVE_DB) as conn:
        if role == "admin":
            rows = conn.execute(
                "SELECT id,report_key,start_on,end_on,actor,role,row_count,sha256,created_at "
                "FROM analytics_export_audit ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        else:
            rows = conn.execute(
                "SELECT id,report_key,start_on,end_on,actor,role,row_count,sha256,created_at "
                "FROM analytics_export_audit WHERE actor=? ORDER BY id DESC LIMIT ?",
                (actor, limit)).fetchall()
    return [dict(row) for row in rows]


def init_db(path=None) -> None:
    with live.connect(path or live.LIVE_DB) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS analytics_export_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_key TEXT NOT NULL,
            start_on TEXT NOT NULL,
            end_on TEXT NOT NULL,
            actor TEXT NOT NULL,
            role TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_analytics_export_actor "
                     "ON analytics_export_audit(actor,created_at)")


def export_aggregate_report_pdf(report_key: str, start_on: str, end_on: str,
                                actor: str, role: str, path=None) -> dict:
    """Render an allow-listed aggregate report as an audited PDF."""
    actor, role = _authorize(actor, role)
    payload = _report(str(report_key or "").strip(), start_on, end_on, path=path)
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    except ImportError as exc:
        raise RuntimeError("PDF export dependency is not installed") from exc

    rows = [["Metric", "Value"]] + [[key, value] for key, value in _rows(payload)]
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, title=f"{report_key} aggregate report")
    styles = getSampleStyleSheet()
    story = [Paragraph("Furaha SmartCare — Aggregate Report", styles["Title"]),
             Paragraph(f"Report: {report_key}", styles["Heading2"]),
             Paragraph(f"Period: {payload['period']['start_on']} to {payload['period']['end_on']}",
                       styles["BodyText"]), Spacer(1, 12)]
    table = Table(rows, colWidths=[300, 190], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef2")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#172b3a")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#b8c3cc")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(table)
    doc.build(story)
    content = buffer.getvalue()
    digest = hashlib.sha256(content).hexdigest()
    db, now = path or live.LIVE_DB, datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            """INSERT INTO analytics_export_audit
               (report_key,start_on,end_on,actor,role,row_count,sha256,created_at)
               VALUES(?,?,?,?,?,?,?,?)""",
            (report_key, payload["period"]["start_on"], payload["period"]["end_on"],
             actor, role, len(rows) - 1, digest, now))
        export_id = int(cur.lastrowid)
    live.log(actor, "analytics.report.export.pdf", f"export:{export_id}",
             f"{report_key} rows={len(rows)-1} sha256={digest}", path=db)
    return {"export_id": export_id, "filename": f"{report_key}_{start_on}_{end_on}.pdf",
            "content": content, "content_type": "application/pdf",
            "row_count": len(rows) - 1, "sha256": digest}
