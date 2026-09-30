"""Real-time triage: who needs attention today, and why.

A model score alone is not a worklist. The clinically useful signal is the
combination of predicted risk with what has actually happened since the last
visit - and the observed half usually dominates. A child with moderate predicted
risk who has not logged for three weeks is a call to make this morning; a child
with high predicted risk who came in on Tuesday is not.

Every item carries its reasons in plain language. A priority number nobody can
interrogate is a number nobody should act on.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app import db, live
from app.clock import days_since, today

# Weights are deliberate, legible, and bounded. This is a rules engine, not a
# second model: there is no outcome data to fit a triage model on yet, and
# pretending otherwise would dress a guess up as evidence.
SILENT_DAYS = 21
STALE_VISIT_DAYS = 60
LOW_ADHERENCE = 0.40


@dataclass
class TriageItem:
    child_id: str
    score: int
    band: str
    reasons: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    engagement: dict[str, Any] = field(default_factory=dict)
    visits: dict[str, Any] = field(default_factory=dict)
    risk: float | None = None
    display_ref: str = ""

    def to_dict(self) -> dict:
        return {
            "child_id": self.child_id, "score": self.score, "band": self.band,
            "reasons": self.reasons, "actions": self.actions,
            "engagement": self.engagement, "visits": self.visits,
            "risk": self.risk, "display_ref": self.display_ref,
        }


def _band(score: int) -> str:
    if score >= 60:
        return "high"
    if score >= 30:
        return "moderate"
    return "low"


def assess_child(child_id: str, risk: float | None = None,
                 display_ref: str = "",
                 monitoring_path=db.DB_PATH,
                 live_path=live.LIVE_DB,
                 engagement_data: dict[str, Any] | None = None,
                 visit_data: dict[str, Any] | None = None) -> TriageItem:
    engagement = engagement_data if engagement_data is not None else db.engagement(child_id, path=monitoring_path)
    visits = visit_data if visit_data is not None else live.visit_summary(child_id, path=live_path)

    score = 0
    reasons: list[str] = []
    actions: list[str] = []

    # -- observed engagement: the strongest signal available ---------------
    status = engagement.get("status")
    days_since_log = engagement.get("days_since_log")

    if status == "never logged" :
        score += 45
        reasons.append("A home programme was prescribed but never logged.")
        actions.append("Call the caregiver and check the programme was understood.")
    elif status == "silent":
        score += 45
        reasons.append(f"No home-programme log for {days_since_log} days.")
        actions.append("Call the caregiver - this family has gone quiet.")
    elif status == "struggling":
        score += 25
        adherence = engagement.get("adherence")
        reasons.append(
            f"Home-programme adherence is {adherence:.0%}."
            if adherence is not None else "Home-programme adherence is low.")
        actions.append("Review whether the programme is realistic for this household.")
    elif status == "partial":
        score += 10
        reasons.append("Home-programme adherence is partial.")

    # -- attendance --------------------------------------------------------
    days_since_visit = visits.get("days_since_visit")
    if visits.get("visits", 0) == 0:
        score += 15
        reasons.append("No clinic visit recorded since registration.")
        actions.append("Confirm the first therapy appointment was booked.")
    elif days_since_visit is not None and days_since_visit > STALE_VISIT_DAYS:
        score += 25
        reasons.append(f"Last clinic visit was {days_since_visit} days ago.")
        actions.append("Offer an appointment before the gap widens.")

    # -- predicted risk: a modifier, never the headline ---------------------
    if risk is not None:
        if risk >= 0.75:
            score += 15
            reasons.append("Model ranks this child in the high disengagement band.")
        elif risk >= 0.45:
            score += 7
            reasons.append("Model ranks this child in the moderate disengagement band.")

    score = max(0, min(score, 100))
    if not reasons:
        reasons.append("Nothing outstanding.")

    return TriageItem(
        child_id=child_id, score=score, band=_band(score),
        reasons=reasons, actions=actions,
        engagement=engagement, visits=visits, risk=risk,
        display_ref=display_ref,
    )


def worklist(risk_lookup: dict[str, float] | None = None,
             refs: dict[str, str] | None = None,
             monitoring_path=db.DB_PATH,
             live_path=live.LIVE_DB) -> list[TriageItem]:
    """Every child with a programme or a live record, ranked by urgency."""
    risk_lookup = risk_lookup or {}
    refs = refs or {}

    engagement_rows = db.cohort_engagement(path=monitoring_path)
    engagement_by_child = {row["child_id"]: row for row in engagement_rows}
    snapshots = live.monitoring_snapshot(path=live_path)
    child_ids = set(engagement_by_child) | set(snapshots)

    def visit_data(child_id: str) -> dict[str, Any]:
        snapshot = snapshots.get(child_id, {})
        summary = snapshot.get("summary") or {}
        last = snapshot.get("last_attended")
        return {
            "visits": sum(int(summary.get(key) or 0) for key in ("attended", "missed", "planned", "cancelled")),
            "attended": int(summary.get("attended") or 0),
            "last_visit": last,
            "days_since_visit": days_since(last),
        }

    no_programme = {"status": "no programme", "days_since_log": None,
                    "adherence": None}

    items = [
        assess_child(child_id, risk=risk_lookup.get(child_id),
                     display_ref=refs.get(child_id, ""),
                     monitoring_path=monitoring_path, live_path=live_path,
                     engagement_data=engagement_by_child.get(child_id, no_programme),
                     visit_data=visit_data(child_id))
        for child_id in child_ids
    ]
    items.sort(key=lambda item: (-item.score, item.child_id))
    return items


def summarise(items: list[TriageItem]) -> dict[str, int]:
    return {
        "total": len(items),
        "high": sum(1 for i in items if i.band == "high"),
        "moderate": sum(1 for i in items if i.band == "moderate"),
        "low": sum(1 for i in items if i.band == "low"),
        "generated_on": 0,
    } | {"generated_on": int(today().strftime("%Y%m%d"))}
