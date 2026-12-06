"""Versioned, transparent outcome-measure definitions and administrations.

This module stores locally configured measure definitions. It does not ship,
reproduce, or claim validation for proprietary or standardised instruments.
Scoring is limited to explicitly configured item ranges and simple sum/mean
rules; clinicians remain responsible for interpretation and care decisions.
"""
from __future__ import annotations

import json
from datetime import date, datetime
from math import isfinite
from typing import Any

from app import live

SCHEMA = """
CREATE TABLE IF NOT EXISTS outcome_measure_definition (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    measure_key TEXT NOT NULL,
    version INTEGER NOT NULL,
    title TEXT NOT NULL,
    domain TEXT NOT NULL,
    scoring_method TEXT NOT NULL,
    missing_policy TEXT NOT NULL,
    items_json TEXT NOT NULL,
    minimum_score REAL NOT NULL,
    maximum_score REAL NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(measure_key, version)
);
CREATE TABLE IF NOT EXISTS outcome_measure_administration (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    definition_id INTEGER NOT NULL,
    child_id TEXT NOT NULL,
    administered_on TEXT NOT NULL,
    administered_by TEXT NOT NULL,
    score REAL NOT NULL,
    answered_count INTEGER NOT NULL,
    item_count INTEGER NOT NULL,
    completion REAL NOT NULL,
    responses_json TEXT NOT NULL,
    interpretation_note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY(definition_id) REFERENCES outcome_measure_definition(id)
);
CREATE INDEX IF NOT EXISTS idx_measure_admin_child_date
    ON outcome_measure_administration(child_id, administered_on);
CREATE INDEX IF NOT EXISTS idx_measure_admin_definition
    ON outcome_measure_administration(definition_id, administered_on);
"""

SCORING_METHODS = {"sum", "mean"}
MISSING_POLICIES = {"complete", "available"}


def init_db(path=None) -> None:
    with live.connect(path or live.LIVE_DB) as conn:
        conn.executescript(SCHEMA)


def _required(value: Any, field: str, limit: int = 160) -> str:
    result = str(value or "").strip()
    if not result:
        raise ValueError(f"{field} is required")
    if len(result) > limit:
        raise ValueError(f"{field} must be at most {limit} characters")
    return result


def _date(value: str) -> str:
    try:
        return date.fromisoformat(str(value)).isoformat()
    except (TypeError, ValueError):
        raise ValueError("administered_on must be an ISO date (YYYY-MM-DD)") from None


def _finite(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be numeric") from None
    if not isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def create_definition(
    measure_key: str,
    version: int,
    title: str,
    domain: str,
    items: list[dict[str, Any]],
    created_by: str,
    scoring_method: str = "sum",
    missing_policy: str = "complete",
    path=None,
) -> int:
    """Register an immutable, versioned measure definition and item ranges."""
    db = path or live.LIVE_DB
    key = _required(measure_key, "measure_key", 80).lower()
    title = _required(title, "title", 160)
    domain = _required(domain, "domain", 60).lower()
    actor = _required(created_by, "created_by", 120)
    if isinstance(version, bool) or int(version) != version or int(version) < 1:
        raise ValueError("version must be a positive integer")
    version = int(version)
    if scoring_method not in SCORING_METHODS:
        raise ValueError("scoring_method must be sum or mean")
    if missing_policy not in MISSING_POLICIES:
        raise ValueError("missing_policy must be complete or available")
    if not isinstance(items, list) or not items or len(items) > 100:
        raise ValueError("items must contain between 1 and 100 entries")

    cleaned = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each item must be an object")
        code = _required(item.get("code"), "item code", 60)
        if code in seen:
            raise ValueError(f"duplicate item code: {code}")
        seen.add(code)
        label = _required(item.get("label"), "item label", 240)
        minimum = _finite(item.get("minimum", 0), f"{code}.minimum")
        maximum = _finite(item.get("maximum", 1), f"{code}.maximum")
        if maximum <= minimum:
            raise ValueError(f"{code} maximum must be greater than minimum")
        reverse = item.get("reverse", False)
        if not isinstance(reverse, bool):
            raise ValueError(f"{code}.reverse must be boolean")
        cleaned.append({
            "code": code, "label": label, "minimum": minimum,
            "maximum": maximum, "reverse": reverse,
        })

    if scoring_method == "sum":
        low = sum(x["minimum"] for x in cleaned)
        high = sum(x["maximum"] for x in cleaned)
    else:
        low = sum(x["minimum"] for x in cleaned) / len(cleaned)
        high = sum(x["maximum"] for x in cleaned) / len(cleaned)
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            """INSERT INTO outcome_measure_definition
            (measure_key,version,title,domain,scoring_method,missing_policy,
             items_json,minimum_score,maximum_score,created_by,created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (key, version, title, domain, scoring_method, missing_policy,
             json.dumps(cleaned, separators=(",", ":"), sort_keys=True),
             low, high, actor, now),
        )
        definition_id = int(cur.lastrowid)
    live.log(actor, "outcome_measure.definition.create", key,
             f"definition_id={definition_id}; version={version}", path=db)
    return definition_id


def get_definition(definition_id: int, path=None) -> dict | None:
    db = path or live.LIVE_DB
    with live.connect(db) as conn:
        row = conn.execute(
            "SELECT * FROM outcome_measure_definition WHERE id=?",
            (int(definition_id),),
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["items"] = json.loads(result.pop("items_json"))
    return result


def list_definitions(measure_key: str | None = None, path=None) -> list[dict]:
    db = path or live.LIVE_DB
    query = "SELECT * FROM outcome_measure_definition"
    params: list[Any] = []
    if measure_key:
        query += " WHERE measure_key=?"
        params.append(str(measure_key).strip().lower())
    query += " ORDER BY measure_key,version DESC"
    with live.connect(db) as conn:
        rows = [dict(row) for row in conn.execute(query, params)]
    for row in rows:
        row["items"] = json.loads(row.pop("items_json"))
    return rows


def administer(
    definition_id: int,
    child_id: str,
    administered_on: str,
    administered_by: str,
    responses: dict[str, Any],
    interpretation_note: str = "",
    path=None,
) -> int:
    """Validate item responses and append a scored administration snapshot."""
    db = path or live.LIVE_DB
    child = _required(child_id, "child_id", 120)
    actor = _required(administered_by, "administered_by", 120)
    observed = _date(administered_on)
    note = str(interpretation_note or "").strip()
    if len(note) > 2000:
        raise ValueError("interpretation_note must be at most 2000 characters")
    if not isinstance(responses, dict):
        raise ValueError("responses must be an object")
    if live.get_child(child, path=db) is None:
        raise ValueError("child record does not exist")
    definition = get_definition(definition_id, path=db)
    if definition is None:
        raise ValueError("outcome measure definition does not exist")

    items = definition["items"]
    codes = {item["code"] for item in items}
    unknown = set(responses) - codes
    if unknown:
        raise ValueError(f"unknown response item(s): {', '.join(sorted(unknown))}")
    values = []
    clean_responses: dict[str, float | None] = {}
    for item in items:
        raw = responses.get(item["code"])
        if raw is None or raw == "":
            clean_responses[item["code"]] = None
            continue
        value = _finite(raw, item["code"])
        if not item["minimum"] <= value <= item["maximum"]:
            raise ValueError(
                f"{item['code']} must be between {item['minimum']} and {item['maximum']}"
            )
        scored = item["minimum"] + item["maximum"] - value if item["reverse"] else value
        values.append(scored)
        clean_responses[item["code"]] = value

    if definition["missing_policy"] == "complete" and len(values) != len(items):
        raise ValueError("all items must be answered for this measure")
    if not values:
        raise ValueError("at least one item must be answered")
    score = sum(values) if definition["scoring_method"] == "sum" else sum(values) / len(values)
    completion = len(values) / len(items)
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            """INSERT INTO outcome_measure_administration
            (definition_id,child_id,administered_on,administered_by,score,
             answered_count,item_count,completion,responses_json,
             interpretation_note,created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (int(definition_id), child, observed, actor, score, len(values),
             len(items), completion,
             json.dumps(clean_responses, separators=(",", ":"), sort_keys=True),
             note, now),
        )
        administration_id = int(cur.lastrowid)
    live.log(actor, "outcome_measure.administer", child,
             f"administration_id={administration_id}; definition_id={definition_id}",
             path=db)
    return administration_id


def get_administration(administration_id: int, path=None) -> dict | None:
    db = path or live.LIVE_DB
    with live.connect(db) as conn:
        row = conn.execute(
            "SELECT * FROM outcome_measure_administration WHERE id=?",
            (int(administration_id),),
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["responses"] = json.loads(result.pop("responses_json"))
    result["score_range"] = None
    definition = get_definition(result["definition_id"], path=db)
    if definition:
        result["measure_key"] = definition["measure_key"]
        result["measure_title"] = definition["title"]
        result["measure_version"] = definition["version"]
        result["score_range"] = [
            definition["minimum_score"], definition["maximum_score"]
        ]
    return result


def administration_history(
    child_id: str, measure_key: str | None = None, path=None,
) -> list[dict]:
    db = path or live.LIVE_DB
    child = _required(child_id, "child_id", 120)
    query = """SELECT a.id FROM outcome_measure_administration a
               JOIN outcome_measure_definition d ON d.id=a.definition_id
               WHERE a.child_id=?"""
    params: list[Any] = [child]
    if measure_key:
        query += " AND d.measure_key=?"
        params.append(str(measure_key).strip().lower())
    query += " ORDER BY a.administered_on,a.id"
    with live.connect(db) as conn:
        ids = [row["id"] for row in conn.execute(query, params)]
    return [get_administration(row_id, path=db) for row_id in ids]
