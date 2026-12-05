"""Privacy-minimised operational and clinical reporting.

Outputs are aggregate service metrics only. This module does not produce
individual clinical decisions, diagnostic conclusions, or identifiable exports.
"""
from __future__ import annotations

from datetime import date
from app import live


def _period(start_on: str, end_on: str) -> tuple[str, str]:
    try:
        start, end = date.fromisoformat(str(start_on)), date.fromisoformat(str(end_on))
    except (TypeError, ValueError):
        raise ValueError("report dates must use YYYY-MM-DD") from None
    if end < start:
        raise ValueError("end_on cannot be earlier than start_on")
    if (end - start).days > 3660:
        raise ValueError("report period cannot exceed ten years")
    return start.isoformat(), end.isoformat()


def clinical_activity_report(start_on: str, end_on: str, path=None) -> dict:
    """Return non-identifying counts for a bounded reporting period."""
    start, end = _period(start_on, end_on)
    db = path or live.LIVE_DB
    with live.connect(db) as conn:
        visits = conn.execute("""SELECT COUNT(*) total,
            SUM(CASE WHEN attended=1 THEN 1 ELSE 0 END) attended,
            SUM(CASE WHEN attended=0 THEN 1 ELSE 0 END) not_attended
            FROM visit WHERE visited_on BETWEEN ? AND ? AND active=1""",
            (start, end)).fetchone()
        assessments = conn.execute(
            "SELECT COUNT(*) FROM assessment WHERE assessed_on BETWEEN ? AND ?",
            (start, end)).fetchone()[0]
        appointments = conn.execute("""SELECT status,COUNT(*) n
            FROM therapy_appointment WHERE substr(starts_at,1,10) BETWEEN ? AND ?
            GROUP BY status""", (start, end)).fetchall()
        plans = conn.execute("""SELECT status,COUNT(*) n FROM therapy_plan
            WHERE substr(created_at,1,10) BETWEEN ? AND ? GROUP BY status""",
            (start, end)).fetchall()
        observations = conn.execute("""SELECT COUNT(*) FROM clinical_observation
            WHERE observed_on BETWEEN ? AND ?""", (start, end)).fetchone()[0]
        active_children = conn.execute(
            "SELECT COUNT(*) FROM child WHERE active=1").fetchone()[0]
    return {
        "period": {"start_on": start, "end_on": end},
        "privacy": "aggregate_only_no_child_identifiers",
        "visits": {"total": int(visits["total"] or 0),
                   "attended": int(visits["attended"] or 0),
                   "not_attended": int(visits["not_attended"] or 0)},
        "assessments_completed": int(assessments),
        "appointments_by_status": {row["status"]: int(row["n"]) for row in appointments},
        "therapy_plans_created_by_status": {row["status"]: int(row["n"]) for row in plans},
        "clinical_observations_recorded": int(observations),
        "active_child_records_current": int(active_children),
    }


def quality_safeguarding_report(start_on: str, end_on: str, path=None) -> dict:
    """Aggregate QA and safeguarding workload without exposing case details."""
    start, end = _period(start_on, end_on)
    db = path or live.LIVE_DB
    with live.connect(db) as conn:
        qa = {row["status"]: int(row["n"]) for row in conn.execute(
            """SELECT status,COUNT(*) n FROM quality_audit
               WHERE substr(created_at,1,10) BETWEEN ? AND ? GROUP BY status""",
            (start, end))}
        findings = {row["severity"]: int(row["n"]) for row in conn.execute(
            """SELECT severity,COUNT(*) n FROM quality_finding
               WHERE substr(raised_at,1,10) BETWEEN ? AND ? GROUP BY severity""",
            (start, end))}
        cases = {row["status"]: int(row["n"]) for row in conn.execute(
            """SELECT status,COUNT(*) n FROM safeguarding_case
               WHERE substr(reported_at,1,10) BETWEEN ? AND ? GROUP BY status""",
            (start, end))}
        open_actions = int(conn.execute(
            """SELECT COUNT(*) FROM safeguarding_action
               WHERE status NOT IN ('completed','cancelled')""").fetchone()[0])
    return {"period": {"start_on": start, "end_on": end},
            "quality_audits_by_status": qa, "quality_findings_by_severity": findings,
            "safeguarding_cases_by_status": cases, "open_safeguarding_actions_current": open_actions,
            "privacy": "aggregate_only_no_child_identifiers"}


def report_catalog() -> list[dict[str, str]]:
    return [
        {"key": "clinical_activity", "description": "Visits, attendance, assessments, appointments, plans and observations"},
        {"key": "quality_safeguarding", "description": "Aggregate quality audit, finding and safeguarding workload"},
    ]
