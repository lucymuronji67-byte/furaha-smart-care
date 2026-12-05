"""Auditable communication queue for appointment and care reminders.

This module queues messages for an external delivery worker. It never sends
messages itself and does not claim delivery until a worker records an outcome.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from app import live

SCHEMA = """
CREATE TABLE IF NOT EXISTS communication_preference (
 id INTEGER PRIMARY KEY AUTOINCREMENT, child_id TEXT NOT NULL,
 contact_name TEXT NOT NULL, channel TEXT NOT NULL, destination TEXT NOT NULL,
 purpose TEXT NOT NULL DEFAULT 'care_updates', consent_status TEXT NOT NULL DEFAULT 'unknown',
 active INTEGER NOT NULL DEFAULT 1, updated_by TEXT NOT NULL, updated_at TEXT NOT NULL,
 UNIQUE(child_id,channel,destination,purpose));
CREATE TABLE IF NOT EXISTS communication_message (
 id INTEGER PRIMARY KEY AUTOINCREMENT, child_id TEXT NOT NULL,
 preference_id INTEGER, channel TEXT NOT NULL, destination TEXT NOT NULL,
 subject TEXT NOT NULL DEFAULT '', body TEXT NOT NULL,
 message_type TEXT NOT NULL, scheduled_at TEXT NOT NULL,
 status TEXT NOT NULL DEFAULT 'queued', idempotency_key TEXT NOT NULL UNIQUE,
 attempts INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL DEFAULT 3,
 last_attempt_at TEXT, delivered_at TEXT, last_error TEXT NOT NULL DEFAULT '',
 created_by TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS communication_attempt (
 id INTEGER PRIMARY KEY AUTOINCREMENT, message_id INTEGER NOT NULL,
 attempted_at TEXT NOT NULL, outcome TEXT NOT NULL, provider_reference TEXT NOT NULL DEFAULT '',
 error TEXT NOT NULL DEFAULT '', recorded_by TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_message_queue ON communication_message(status,scheduled_at);
CREATE INDEX IF NOT EXISTS idx_message_child ON communication_message(child_id,created_at);
CREATE INDEX IF NOT EXISTS idx_message_preference ON communication_message(preference_id,status);
CREATE INDEX IF NOT EXISTS idx_attempt_message ON communication_attempt(message_id,attempted_at);
"""
CHANNELS = {"sms", "email", "phone", "letter"}
CONSENT = {"unknown", "granted", "declined", "withdrawn"}
MESSAGE_STATES = {"queued", "processing", "delivered", "failed", "cancelled"}
OUTCOMES = {"delivered", "temporary_failure", "permanent_failure"}


def init_db(path=None):
    with live.connect(path or live.LIVE_DB) as conn:
        conn.executescript(SCHEMA)


def _required(value, field, limit=5000):
    result = str(value or "").strip()
    if not result or len(result) > limit:
        raise ValueError(f"{field} is required and must be at most {limit} characters")
    return result


def _actor(value):
    return _required(value, "actor", 120)


def _day(value, field):
    try:
        return date.fromisoformat(str(value)).isoformat()
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be YYYY-MM-DD") from None


def _audit(actor, action, child_id, detail, db):
    live.log(actor, action, child_id or "", detail[:1000], path=db)


def set_preference(child_id, contact_name, channel, destination, actor,
                   purpose="care_updates", consent_status="unknown", active=True,
                   path=None):
    db = path or live.LIVE_DB
    child = _required(child_id, "child_id", 120)
    contact = _required(contact_name, "contact_name", 160)
    destination = _required(destination, "destination", 320)
    purpose, actor = _required(purpose, "purpose", 120), _actor(actor)
    if channel not in CHANNELS:
        raise ValueError("unsupported communication channel")
    if consent_status not in CONSENT:
        raise ValueError("invalid consent status")
    if live.get_child(child, path=db) is None:
        raise ValueError("child record does not exist")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        conn.execute(
            "INSERT INTO communication_preference(child_id,contact_name,channel,destination,purpose,consent_status,active,updated_by,updated_at) "
            "VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(child_id,channel,destination,purpose) DO UPDATE SET "
            "contact_name=excluded.contact_name,consent_status=excluded.consent_status,active=excluded.active,updated_by=excluded.updated_by,updated_at=excluded.updated_at",
            (child, contact, channel, destination, purpose, consent_status, int(bool(active)), actor, now))
        row = conn.execute(
            "SELECT id FROM communication_preference WHERE child_id=? AND channel=? AND destination=? AND purpose=?",
            (child, channel, destination, purpose)).fetchone()
        preference_id = int(row["id"])
    _audit(actor, "communication.preference", child,
           f"preference_id={preference_id}; channel={channel}; consent={consent_status}; active={bool(active)}", db)
    return preference_id


def list_preferences(child_id, path=None):
    with live.connect(path or live.LIVE_DB) as conn:
        return [dict(row) for row in conn.execute(
            "SELECT * FROM communication_preference WHERE child_id=? ORDER BY contact_name,channel",
            (child_id,))]


def queue_message(child_id, channel, destination, body, message_type,
                  scheduled_at, actor, idempotency_key, subject="",
                  preference_id=None, max_attempts=3, path=None):
    db = path or live.LIVE_DB
    child, destination = _required(child_id, "child_id", 120), _required(destination, "destination", 320)
    body, message_type = _required(body, "body", 10000), _required(message_type, "message_type", 120)
    actor, key = _actor(actor), _required(idempotency_key, "idempotency_key", 200)
    if channel not in CHANNELS:
        raise ValueError("unsupported communication channel")
    try:
        scheduled = datetime.fromisoformat(scheduled_at)
    except (TypeError, ValueError):
        raise ValueError("scheduled_at must be an ISO datetime") from None
    if scheduled.tzinfo is not None:
        raise ValueError("scheduled_at must use a timezone-naive ISO datetime")
    if isinstance(max_attempts, bool) or not 1 <= int(max_attempts) <= 10:
        raise ValueError("max_attempts must be between 1 and 10")
    if live.get_child(child, path=db) is None:
        raise ValueError("child record does not exist")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        if preference_id is not None:
            pref = conn.execute(
                "SELECT child_id,channel,destination,active,consent_status FROM communication_preference WHERE id=?",
                (int(preference_id),)).fetchone()
            if not pref or pref["child_id"] != child or pref["channel"] != channel or pref["destination"] != destination:
                raise ValueError("communication preference does not match message recipient")
            if not pref["active"] or pref["consent_status"] != "granted":
                raise ValueError("recipient preference is inactive or consent is not granted")
        cur = conn.execute(
            "INSERT OR IGNORE INTO communication_message(child_id,preference_id,channel,destination,subject,body,message_type,scheduled_at,idempotency_key,max_attempts,created_by,created_at,updated_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (child, preference_id, channel, destination, str(subject or "")[:300],
             body, message_type, scheduled.replace(microsecond=0).isoformat(), key,
             int(max_attempts), actor, now, now))
        row = conn.execute("SELECT id FROM communication_message WHERE idempotency_key=?", (key,)).fetchone()
        message_id = int(row["id"])
        created = cur.rowcount == 1
    if created:
        _audit(actor, "communication.queue", child, f"message_id={message_id}; type={message_type}", db)
    return message_id


def claim_due_messages(now=None, limit=50, path=None):
    db = path or live.LIVE_DB
    moment = datetime.fromisoformat(now) if now else datetime.now().replace(microsecond=0)
    if moment.tzinfo is not None:
        raise ValueError("now must be timezone-naive")
    if isinstance(limit, bool) or not 1 <= int(limit) <= 500:
        raise ValueError("limit must be between 1 and 500")
    with live.connect(db) as conn:
        rows = conn.execute(
            "SELECT * FROM communication_message WHERE status='queued' AND scheduled_at<=? ORDER BY scheduled_at,id LIMIT ?",
            (moment.isoformat(), int(limit))).fetchall()
        claimed = []
        for row in rows:
            cur = conn.execute(
                "UPDATE communication_message SET status='processing',updated_at=? WHERE id=? AND status='queued'",
                (moment.replace(microsecond=0).isoformat(), row["id"]))
            if cur.rowcount:
                claimed.append(dict(row))
        return claimed


def record_attempt(message_id, outcome, actor, attempted_at=None,
                   provider_reference="", error="", path=None):
    db, actor = path or live.LIVE_DB, _actor(actor)
    if outcome not in OUTCOMES:
        raise ValueError("invalid delivery outcome")
    moment = datetime.fromisoformat(attempted_at) if attempted_at else datetime.now().replace(microsecond=0)
    if moment.tzinfo is not None:
        raise ValueError("attempted_at must be timezone-naive")
    now = moment.replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        row = conn.execute("SELECT * FROM communication_message WHERE id=?", (int(message_id),)).fetchone()
        if not row or row["status"] != "processing":
            raise ValueError("message is not currently processing")
        attempts = int(row["attempts"]) + 1
        if outcome == "delivered":
            status, delivered = "delivered", now
        elif outcome == "permanent_failure" or attempts >= row["max_attempts"]:
            status, delivered = "failed", None
        else:
            status, delivered = "queued", None
        safe_error = str(error or "")[:1000]
        conn.execute(
            "INSERT INTO communication_attempt(message_id,attempted_at,outcome,provider_reference,error,recorded_by) VALUES(?,?,?,?,?,?)",
            (int(message_id), now, outcome, str(provider_reference or "")[:300], safe_error, actor))
        conn.execute(
            "UPDATE communication_message SET attempts=?,status=?,last_attempt_at=?,delivered_at=?,last_error=?,updated_at=? WHERE id=?",
            (attempts, status, now, delivered, safe_error, now, int(message_id)))
        child = row["child_id"]
    _audit(actor, "communication.attempt", child, f"message_id={message_id}; outcome={outcome}; status={status}", db)
    return status


def cancel_message(message_id, actor, path=None):
    db, actor = path or live.LIVE_DB, _actor(actor)
    with live.connect(db) as conn:
        row = conn.execute("SELECT child_id,status FROM communication_message WHERE id=?", (int(message_id),)).fetchone()
        if not row or row["status"] not in {"queued", "processing"}:
            return False
        conn.execute("UPDATE communication_message SET status='cancelled',updated_at=? WHERE id=?",
                     (datetime.now().replace(microsecond=0).isoformat(), int(message_id)))
    _audit(actor, "communication.cancel", row["child_id"], f"message_id={message_id}", db)
    return True


def list_messages(status=None, child_id=None, limit=100, path=None):
    if status and status not in MESSAGE_STATES:
        raise ValueError("invalid message status")
    if isinstance(limit, bool) or not 1 <= int(limit) <= 1000:
        raise ValueError("limit must be between 1 and 1000")
    query, params = "SELECT * FROM communication_message WHERE 1=1", []
    if status:
        query += " AND status=?"; params.append(status)
    if child_id:
        query += " AND child_id=?"; params.append(child_id)
    query += " ORDER BY created_at DESC,id DESC LIMIT ?"; params.append(int(limit))
    with live.connect(path or live.LIVE_DB) as conn:
        return [dict(row) for row in conn.execute(query, params)]


def communication_summary(as_of=None, path=None):
    day = _day(as_of or date.today().isoformat(), "as_of")
    with live.connect(path or live.LIVE_DB) as conn:
        counts = {state: conn.execute(
            "SELECT COUNT(*) n FROM communication_message WHERE status=?", (state,)).fetchone()["n"]
            for state in MESSAGE_STATES}
        due = conn.execute(
            "SELECT COUNT(*) n FROM communication_message WHERE status='queued' AND scheduled_at<=?",
            (day + "T23:59:59",)).fetchone()["n"]
        attempts = conn.execute("SELECT COUNT(*) n FROM communication_attempt").fetchone()["n"]
    return {"as_of": day, "by_status": counts, "due_to_send": due, "delivery_attempts": attempts}
