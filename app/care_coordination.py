"""Care coordination workflows for multidisciplinary clinical teams.

The module tracks operational actions agreed during case reviews, their owners,
due dates, dependencies and completion evidence. It does not recommend care,
assign clinical risk, or replace a clinician's judgement.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Iterable

from app import live

SCHEMA = """
CREATE TABLE IF NOT EXISTS coordination_action (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    child_id TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'routine',
    status TEXT NOT NULL DEFAULT 'open',
    assigned_to TEXT NOT NULL,
    created_by TEXT NOT NULL,
    due_on TEXT,
    completed_on TEXT,
    completion_note TEXT NOT NULL DEFAULT '',
    source_type TEXT NOT NULL DEFAULT 'case_review',
    source_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS coordination_action_event (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    action_id INTEGER NOT NULL,
    child_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY(action_id) REFERENCES coordination_action(id)
);
CREATE TABLE IF NOT EXISTS coordination_action_dependency (
    action_id INTEGER NOT NULL,
    depends_on_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(action_id, depends_on_id),
    FOREIGN KEY(action_id) REFERENCES coordination_action(id),
    FOREIGN KEY(depends_on_id) REFERENCES coordination_action(id)
);
CREATE INDEX IF NOT EXISTS idx_coord_action_child_status
    ON coordination_action(child_id, status, due_on);
CREATE INDEX IF NOT EXISTS idx_coord_action_owner_due
    ON coordination_action(assigned_to, status, due_on);
CREATE INDEX IF NOT EXISTS idx_coord_action_event_action
    ON coordination_action_event(action_id, created_at);
CREATE TABLE IF NOT EXISTS coordination_template (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    version INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'draft',
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    published_at TEXT,
    archived_at TEXT
);
CREATE TABLE IF NOT EXISTS coordination_template_step (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    template_id INTEGER NOT NULL,
    step_order INTEGER NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'routine',
    due_after_days INTEGER,
    UNIQUE(template_id,step_order),
    FOREIGN KEY(template_id) REFERENCES coordination_template(id)
);
CREATE INDEX IF NOT EXISTS idx_coord_template_status
    ON coordination_template(status,name);
"""

STATUSES = {"open", "in_progress", "blocked", "completed", "cancelled"}
PRIORITIES = {"routine", "soon", "urgent"}
CATEGORIES = {
    "therapy", "assessment", "caregiver_support", "school_liaison",
    "equipment", "referral", "review", "administrative", "other",
}
TERMINAL = {"completed", "cancelled"}


def init_db(path=None) -> None:
    """Create care-coordination tables in the shared live database."""
    with live.connect(path or live.LIVE_DB) as conn:
        conn.executescript(SCHEMA)


def _text(value: Any, field: str, maximum: int = 500, required: bool = True) -> str:
    result = str(value or "").strip()
    if required and not result:
        raise ValueError(f"{field} is required")
    if len(result) > maximum:
        raise ValueError(f"{field} must be at most {maximum} characters")
    return result


def _date(value: str | None, field: str, optional: bool = False) -> str | None:
    if optional and not value:
        return None
    try:
        return date.fromisoformat(str(value)).isoformat()
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD)") from None


def _actor(value: str) -> str:
    return _text(value, "actor", 120)


def _child(child_id: str, path) -> str:
    value = _text(child_id, "child_id", 120)
    if live.get_child(value, path=path) is None:
        raise ValueError("child record does not exist")
    return value


def _event(conn, action_id: int, child_id: str, event_type: str,
           actor: str, detail: str = "") -> None:
    conn.execute(
        """INSERT INTO coordination_action_event
           (action_id,child_id,event_type,actor,detail,created_at)
           VALUES(?,?,?,?,?,?)""",
        (action_id, child_id, event_type, actor, detail[:1000],
         datetime.now().replace(microsecond=0).isoformat()),
    )


def create_action(
    child_id: str,
    title: str,
    category: str,
    assigned_to: str,
    created_by: str,
    due_on: str | None = None,
    description: str = "",
    priority: str = "routine",
    source_type: str = "case_review",
    source_id: str = "",
    depends_on: Iterable[int] = (),
    path=None,
) -> int:
    """Create an action and its dependency links in one transaction."""
    db = path or live.LIVE_DB
    child = _child(child_id, db)
    title = _text(title, "title", 180)
    description = _text(description, "description", 3000, required=False)
    owner = _text(assigned_to, "assigned_to", 120)
    actor = _actor(created_by)
    source_type = _text(source_type, "source_type", 40)
    source_id = _text(source_id, "source_id", 120, required=False)
    due = _date(due_on, "due_on", optional=True)
    if category not in CATEGORIES:
        raise ValueError("invalid action category")
    if priority not in PRIORITIES:
        raise ValueError("invalid action priority")
    dependencies = sorted({int(item) for item in depends_on})
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        for dependency_id in dependencies:
            dependency = conn.execute(
                "SELECT child_id,status FROM coordination_action WHERE id=?",
                (dependency_id,),
            ).fetchone()
            if dependency is None:
                raise ValueError(f"dependency {dependency_id} does not exist")
            if dependency["child_id"] != child:
                raise ValueError("dependencies must belong to the same child")
            if dependency["status"] == "cancelled":
                raise ValueError("a cancelled action cannot be a dependency")
        cur = conn.execute(
            """INSERT INTO coordination_action
               (child_id,title,description,category,priority,status,assigned_to,
                created_by,due_on,source_type,source_id,created_at,updated_at)
               VALUES(?,?,?,?,?,'open',?,?,?,?,?,?,?)""",
            (child,title,description,category,priority,owner,actor,due,
             source_type,source_id,now,now),
        )
        action_id = int(cur.lastrowid)
        for dependency_id in dependencies:
            if dependency_id == action_id:
                raise ValueError("an action cannot depend on itself")
            conn.execute(
                """INSERT INTO coordination_action_dependency
                   (action_id,depends_on_id,created_at) VALUES(?,?,?)""",
                (action_id,dependency_id,now),
            )
        _event(conn, action_id, child, "created", actor,
               f"category={category}; priority={priority}")
    live.log(actor, "coordination_action.create", child,
             f"action_id={action_id}", path=db)
    return action_id


def get_action(action_id: int, path=None) -> dict[str, Any] | None:
    db = path or live.LIVE_DB
    with live.connect(db) as conn:
        row = conn.execute(
            "SELECT * FROM coordination_action WHERE id=?", (int(action_id),)
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["dependencies"] = [int(r["depends_on_id"]) for r in conn.execute(
            "SELECT depends_on_id FROM coordination_action_dependency "
            "WHERE action_id=? ORDER BY depends_on_id", (int(action_id),)
        )]
        result["events"] = [dict(r) for r in conn.execute(
            "SELECT event_type,actor,detail,created_at FROM coordination_action_event "
            "WHERE action_id=? ORDER BY id", (int(action_id),)
        )]
        return result


def list_actions(
    child_id: str | None = None,
    assigned_to: str | None = None,
    status: str | None = None,
    due_before: str | None = None,
    include_terminal: bool = True,
    path=None,
) -> list[dict]:
    """Filter actions without exposing free-text descriptions in summaries."""
    db = path or live.LIVE_DB
    clauses: list[str] = []
    params: list[Any] = []
    if child_id:
        clauses.append("child_id=?")
        params.append(_text(child_id, "child_id", 120))
    if assigned_to:
        clauses.append("assigned_to=?")
        params.append(_text(assigned_to, "assigned_to", 120))
    if status:
        if status not in STATUSES:
            raise ValueError("invalid action status")
        clauses.append("status=?")
        params.append(status)
    elif not include_terminal:
        clauses.append("status NOT IN ('completed','cancelled')")
    if due_before:
        clauses.append("due_on IS NOT NULL AND due_on<=?")
        params.append(_date(due_before, "due_before"))
    query = "SELECT * FROM coordination_action"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY CASE priority WHEN 'urgent' THEN 0 WHEN 'soon' THEN 1 ELSE 2 END, due_on, id"
    with live.connect(db) as conn:
        return [dict(row) for row in conn.execute(query, params)]


def update_action(
    action_id: int,
    status: str,
    actor: str,
    assigned_to: str | None = None,
    due_on: str | None = None,
    completion_note: str | None = None,
    path=None,
) -> bool:
    """Update workflow state while enforcing dependencies and terminal states."""
    db = path or live.LIVE_DB
    if status not in STATUSES:
        raise ValueError("invalid action status")
    actor = _actor(actor)
    owner = _text(assigned_to, "assigned_to", 120) if assigned_to is not None else None
    due = _date(due_on, "due_on", optional=True) if due_on is not None else None
    note = _text(completion_note, "completion_note", 2000, required=False) if completion_note is not None else None
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        row = conn.execute(
            "SELECT child_id,status,assigned_to,due_on FROM coordination_action WHERE id=?",
            (int(action_id),),
        ).fetchone()
        if row is None:
            return False
        old_status = row["status"]
        if old_status in TERMINAL and status != old_status:
            raise ValueError("terminal actions cannot be reopened")
        if status == "completed":
            pending = conn.execute(
                """SELECT COUNT(*) AS n FROM coordination_action_dependency d
                   JOIN coordination_action a ON a.id=d.depends_on_id
                   WHERE d.action_id=? AND a.status!='completed'""",
                (int(action_id),),
            ).fetchone()["n"]
            if pending:
                raise ValueError("all dependencies must be completed first")
            if note is not None and not note:
                raise ValueError("completion_note is required when supplied empty")
        completed_on = now[:10] if status == "completed" else None
        new_owner = owner if owner is not None else row["assigned_to"]
        new_due = due if due_on is not None else row["due_on"]
        new_note = note if note is not None else ""
        conn.execute(
            """UPDATE coordination_action SET status=?,assigned_to=?,due_on=?,
               completed_on=?,completion_note=?,updated_at=? WHERE id=?""",
            (status,new_owner,new_due,completed_on,new_note,now,int(action_id)),
        )
        details = f"{old_status}->{status}"
        if owner is not None:
            details += f"; assigned_to={owner}"
        if due_on is not None:
            details += f"; due_on={new_due or 'cleared'}"
        _event(conn,int(action_id),row["child_id"],"updated",actor,details)
    live.log(actor, "coordination_action.update", row["child_id"],
             f"action_id={action_id}; {details}", path=db)
    return True


def overdue_actions(as_of: str | None = None, assigned_to: str | None = None,
                    path=None) -> list[dict]:
    """Return open, in-progress and blocked actions past their due date."""
    cutoff = _date(as_of or date.today().isoformat(), "as_of")
    return [
        item for item in list_actions(
            assigned_to=assigned_to, include_terminal=False, path=path
        )
        if item["due_on"] and item["due_on"] < cutoff
    ]


def action_summary(as_of: str | None = None, path=None) -> dict:
    """Return aggregate workflow counts without child IDs or narrative fields."""
    cutoff = _date(as_of or date.today().isoformat(), "as_of")
    with live.connect(path or live.LIVE_DB) as conn:
        rows = [dict(row) for row in conn.execute(
            "SELECT status,priority,due_on FROM coordination_action"
        )]
    by_status = {key: 0 for key in sorted(STATUSES)}
    by_priority = {key: 0 for key in sorted(PRIORITIES)}
    overdue = 0
    for row in rows:
        by_status[row["status"]] = by_status.get(row["status"], 0) + 1
        by_priority[row["priority"]] = by_priority.get(row["priority"], 0) + 1
        if row["status"] not in TERMINAL and row["due_on"] and row["due_on"] < cutoff:
            overdue += 1
    total = len(rows)
    completed = by_status["completed"]
    return {
        "as_of": cutoff,
        "total": total,
        "by_status": by_status,
        "by_priority": by_priority,
        "overdue": overdue,
        "completion_percent": round(100 * completed / total, 1) if total else 0.0,
    }


def action_history(action_id: int, path=None) -> list[dict]:
    """Return an ordered, append-only event history for one action."""
    with live.connect(path or live.LIVE_DB) as conn:
        exists = conn.execute(
            "SELECT 1 FROM coordination_action WHERE id=?", (int(action_id),)
        ).fetchone()
        if exists is None:
            return []
        return [dict(row) for row in conn.execute(
            """SELECT event_type,actor,detail,created_at
               FROM coordination_action_event WHERE action_id=? ORDER BY id""",
            (int(action_id),),
        )]


def dependency_graph(child_id: str, path=None) -> dict[int, list[int]]:
    """Describe dependencies for one child, excluding unrelated records."""
    child = _text(child_id, "child_id", 120)
    with live.connect(path or live.LIVE_DB) as conn:
        rows = conn.execute(
            """SELECT d.action_id,d.depends_on_id
               FROM coordination_action_dependency d
               JOIN coordination_action a ON a.id=d.action_id
               WHERE a.child_id=? ORDER BY d.action_id,d.depends_on_id""",
            (child,),
        )
        graph: dict[int, list[int]] = {}
        for row in rows:
            graph.setdefault(int(row["action_id"]), []).append(int(row["depends_on_id"]))
        return graph


def create_template(name: str, description: str, steps: Iterable[dict],
                    created_by: str, path=None) -> int:
    """Create a reusable draft sequence; publication is a separate action."""
    db = path or live.LIVE_DB
    name = _text(name, "name", 160)
    description = _text(description, "description", 2000, required=False)
    actor = _actor(created_by)
    cleaned = []
    for position, item in enumerate(steps, start=1):
        title = _text(item.get("title"), "step title", 180)
        detail = _text(item.get("description", ""), "step description", 2000,
                       required=False)
        category = item.get("category", "other")
        priority = item.get("priority", "routine")
        if category not in CATEGORIES or priority not in PRIORITIES:
            raise ValueError("template step has an invalid category or priority")
        offset = item.get("due_after_days")
        if offset is not None:
            offset = int(offset)
            if not 0 <= offset <= 365:
                raise ValueError("due_after_days must be between 0 and 365")
        cleaned.append((position, title, detail, category, priority, offset))
    if not cleaned:
        raise ValueError("a template must contain at least one step")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            """INSERT INTO coordination_template
               (name,description,created_by,created_at)
               VALUES(?,?,?,?)""", (name, description, actor, now)
        )
        template_id = int(cur.lastrowid)
        for step in cleaned:
            conn.execute(
                """INSERT INTO coordination_template_step
                   (template_id,step_order,title,description,category,priority,
                    due_after_days) VALUES(?,?,?,?,?,?,?)""",
                (template_id, *step),
            )
    live.log(actor, "coordination_template.create", str(template_id),
             f"steps={len(cleaned)}", path=db)
    return template_id


def get_template(template_id: int, path=None) -> dict | None:
    with live.connect(path or live.LIVE_DB) as conn:
        row = conn.execute(
            "SELECT * FROM coordination_template WHERE id=?", (int(template_id),)
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["steps"] = [dict(step) for step in conn.execute(
            "SELECT * FROM coordination_template_step WHERE template_id=? "
            "ORDER BY step_order", (int(template_id),)
        )]
        return result


def update_template(template_id: int, name: str, description: str,
                    steps: Iterable[dict], actor: str, path=None) -> bool:
    """Replace a draft template's steps; published versions remain immutable."""
    db = path or live.LIVE_DB
    name = _text(name, "name", 160)
    description = _text(description, "description", 2000, required=False)
    actor = _actor(actor)
    cleaned = []
    for position, item in enumerate(steps, start=1):
        title = _text(item.get("title"), "step title", 180)
        detail = _text(item.get("description", ""), "step description", 2000,
                       required=False)
        category = item.get("category", "other")
        priority = item.get("priority", "routine")
        offset = item.get("due_after_days")
        if category not in CATEGORIES or priority not in PRIORITIES:
            raise ValueError("template step has an invalid category or priority")
        if offset is not None:
            offset = int(offset)
            if not 0 <= offset <= 365:
                raise ValueError("due_after_days must be between 0 and 365")
        cleaned.append((position, title, detail, category, priority, offset))
    if not cleaned:
        raise ValueError("a template must contain at least one step")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        row = conn.execute(
            "SELECT status FROM coordination_template WHERE id=?",
            (int(template_id),),
        ).fetchone()
        if row is None:
            return False
        if row["status"] != "draft":
            raise ValueError("only draft templates can be edited")
        conn.execute(
            "UPDATE coordination_template SET name=?,description=? WHERE id=?",
            (name, description, int(template_id)),
        )
        conn.execute(
            "DELETE FROM coordination_template_step WHERE template_id=?",
            (int(template_id),),
        )
        for step in cleaned:
            conn.execute(
                """INSERT INTO coordination_template_step
                   (template_id,step_order,title,description,category,priority,
                    due_after_days) VALUES(?,?,?,?,?,?,?)""",
                (int(template_id), *step),
            )
    live.log(actor, "coordination_template.update", str(template_id),
             f"steps={len(cleaned)} at {now}", path=db)
    return True


def publish_template(template_id: int, actor: str, path=None) -> bool:
    """Publish a complete draft; published templates cannot be edited."""
    db = path or live.LIVE_DB
    actor = _actor(actor)
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        row = conn.execute(
            "SELECT status FROM coordination_template WHERE id=?",
            (int(template_id),),
        ).fetchone()
        if row is None:
            return False
        if row["status"] != "draft":
            raise ValueError("only draft templates can be published")
        count = conn.execute(
            "SELECT COUNT(*) AS n FROM coordination_template_step WHERE template_id=?",
            (int(template_id),),
        ).fetchone()["n"]
        if not count:
            raise ValueError("cannot publish a template without steps")
        conn.execute(
            "UPDATE coordination_template SET status='published',published_at=? WHERE id=?",
            (now, int(template_id)),
        )
    live.log(actor, "coordination_template.publish", str(template_id),
             f"steps={count}", path=db)
    return True


def archive_template(template_id: int, actor: str, path=None) -> bool:
    """Archive a published template without altering previously created actions."""
    db = path or live.LIVE_DB
    actor = _actor(actor)
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        row = conn.execute(
            "SELECT status FROM coordination_template WHERE id=?",
            (int(template_id),),
        ).fetchone()
        if row is None:
            return False
        if row["status"] != "published":
            raise ValueError("only published templates can be archived")
        conn.execute(
            "UPDATE coordination_template SET status='archived',archived_at=? WHERE id=?",
            (now, int(template_id)),
        )
    live.log(actor, "coordination_template.archive", str(template_id),
             "template archived", path=db)
    return True


def list_templates(status: str | None = "published", path=None) -> list[dict]:
    """List templates with step counts; descriptions are not returned."""
    if status is not None and status not in {"draft", "published", "archived"}:
        raise ValueError("invalid template status")
    query = """SELECT t.id,t.name,t.version,t.status,t.created_at,
                      COUNT(s.id) AS step_count
               FROM coordination_template t
               LEFT JOIN coordination_template_step s ON s.template_id=t.id"""
    params = []
    if status:
        query += " WHERE t.status=?"
        params.append(status)
    query += " GROUP BY t.id ORDER BY t.name,t.version DESC"
    with live.connect(path or live.LIVE_DB) as conn:
        return [dict(row) for row in conn.execute(query, params)]


def instantiate_template(template_id: int, child_id: str, assigned_to: str,
                         actor: str, start_on: str | None = None,
                         path=None) -> list[int]:
    """Create a linked action sequence from a published template atomically."""
    db = path or live.LIVE_DB
    child = _child(child_id, db)
    owner = _text(assigned_to, "assigned_to", 120)
    actor = _actor(actor)
    start = _date(start_on or date.today().isoformat(), "start_on")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        template = conn.execute(
            "SELECT * FROM coordination_template WHERE id=?",
            (int(template_id),),
        ).fetchone()
        if template is None:
            raise ValueError("template does not exist")
        if template["status"] != "published":
            raise ValueError("only published templates can be used")
        steps = [dict(row) for row in conn.execute(
            "SELECT * FROM coordination_template_step WHERE template_id=? ORDER BY step_order",
            (int(template_id),),
        )]
        if not steps:
            raise ValueError("published template has no steps")
        created_ids = []
        previous_id = None
        for step in steps:
            due = None
            if step["due_after_days"] is not None:
                due = (date.fromisoformat(start) +
                       __import__("datetime").timedelta(days=step["due_after_days"])).isoformat()
            cur = conn.execute(
                """INSERT INTO coordination_action
                   (child_id,title,description,category,priority,status,assigned_to,
                    created_by,due_on,source_type,source_id,created_at,updated_at)
                   VALUES(?,?,?,?,?,'open',?,?,?,?,?,?,?)""",
                (child, step["title"], step["description"], step["category"],
                 step["priority"], owner, actor, due, "template",
                 f"{template_id}:v{template['version']}", now, now),
            )
            action_id = int(cur.lastrowid)
            if previous_id is not None:
                conn.execute(
                    """INSERT INTO coordination_action_dependency
                       (action_id,depends_on_id,created_at) VALUES(?,?,?)""",
                    (action_id, previous_id, now),
                )
            _event(conn, action_id, child, "created_from_template", actor,
                   f"template_id={template_id}; step={step['step_order']}")
            created_ids.append(action_id)
            previous_id = action_id
    live.log(actor, "coordination_template.instantiate", child,
             f"template_id={template_id}; actions={len(created_ids)}", path=db)
    return created_ids


def assignee_workload(as_of: str | None = None, path=None) -> list[dict]:
    """Summarize open workload by assigned staff account, without child IDs."""
    cutoff = _date(as_of or date.today().isoformat(), "as_of")
    with live.connect(path or live.LIVE_DB) as conn:
        rows = conn.execute(
            """SELECT assigned_to,status,priority,due_on
               FROM coordination_action WHERE status NOT IN ('completed','cancelled')
               ORDER BY assigned_to"""
        )
        totals: dict[str, dict] = {}
        for row in rows:
            item = totals.setdefault(row["assigned_to"], {
                "assigned_to": row["assigned_to"], "open": 0, "in_progress": 0,
                "blocked": 0, "urgent": 0, "overdue": 0,
            })
            item[row["status"]] = item.get(row["status"], 0) + 1
            if row["priority"] == "urgent":
                item["urgent"] += 1
            if row["due_on"] and row["due_on"] < cutoff:
                item["overdue"] += 1
    return sorted(totals.values(), key=lambda item: item["assigned_to"].casefold())


def action_calendar(start_on: str, end_on: str, assigned_to: str | None = None,
                    path=None) -> list[dict]:
    """Return a bounded due-date calendar; maximum range is 366 days."""
    start = _date(start_on, "start_on")
    end = _date(end_on, "end_on")
    if end < start:
        raise ValueError("end_on cannot be earlier than start_on")
    if (date.fromisoformat(end) - date.fromisoformat(start)).days > 366:
        raise ValueError("calendar range cannot exceed 366 days")
    clauses = ["due_on>=?", "due_on<=?", "status NOT IN ('completed','cancelled')"]
    params: list[Any] = [start, end]
    if assigned_to:
        clauses.append("assigned_to=?")
        params.append(_text(assigned_to, "assigned_to", 120))
    with live.connect(path or live.LIVE_DB) as conn:
        return [dict(row) for row in conn.execute(
            "SELECT id,child_id,title,category,priority,status,assigned_to,due_on "
            "FROM coordination_action WHERE " + " AND ".join(clauses) +
            " ORDER BY due_on,assigned_to,id", params
        )]


def dependency_readiness(action_id: int, path=None) -> dict:
    """Explain whether an action's prerequisites allow it to be completed."""
    with live.connect(path or live.LIVE_DB) as conn:
        row = conn.execute(
            "SELECT id,status FROM coordination_action WHERE id=?",
            (int(action_id),),
        ).fetchone()
        if row is None:
            return {"exists": False, "ready": False, "pending": []}
        pending = [dict(item) for item in conn.execute(
            """SELECT a.id,a.title,a.status FROM coordination_action_dependency d
               JOIN coordination_action a ON a.id=d.depends_on_id
               WHERE d.action_id=? AND a.status!='completed'
               ORDER BY a.id""", (int(action_id),)
        )]
    return {
        "exists": True,
        "ready": not pending and row["status"] not in TERMINAL,
        "status": row["status"],
        "pending": pending,
    }
