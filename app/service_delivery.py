"""Clinic service-delivery operations for rooms, equipment, waitlists and transport.

These records support clinic administration; they do not prescribe treatment.
All child-linked changes are attributed to an actor in the live audit log.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from app import live

SCHEMA = """
CREATE TABLE IF NOT EXISTS clinic_room (
 id INTEGER PRIMARY KEY AUTOINCREMENT, site TEXT NOT NULL, room_name TEXT NOT NULL,
 capacity INTEGER NOT NULL DEFAULT 1, accessible INTEGER NOT NULL DEFAULT 0,
 active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL,
 UNIQUE(site, room_name));
CREATE TABLE IF NOT EXISTS room_booking (
 id INTEGER PRIMARY KEY AUTOINCREMENT, room_id INTEGER NOT NULL, child_id TEXT,
 starts_at TEXT NOT NULL, ends_at TEXT NOT NULL, purpose TEXT NOT NULL,
 status TEXT NOT NULL DEFAULT 'booked', booked_by TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS clinic_equipment (
 id INTEGER PRIMARY KEY AUTOINCREMENT, site TEXT NOT NULL, asset_tag TEXT NOT NULL UNIQUE,
 name TEXT NOT NULL, category TEXT NOT NULL, condition TEXT NOT NULL DEFAULT 'good',
 status TEXT NOT NULL DEFAULT 'available', purchased_on TEXT, next_service_on TEXT,
 notes TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS equipment_checkout (
 id INTEGER PRIMARY KEY AUTOINCREMENT, equipment_id INTEGER NOT NULL, child_id TEXT,
 checked_out_to TEXT NOT NULL, checked_out_on TEXT NOT NULL, due_on TEXT,
 returned_on TEXT, condition_out TEXT NOT NULL, condition_in TEXT,
 recorded_by TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS service_waitlist (
 id INTEGER PRIMARY KEY AUTOINCREMENT, child_id TEXT NOT NULL, service TEXT NOT NULL,
 priority TEXT NOT NULL DEFAULT 'routine', requested_on TEXT NOT NULL,
 preferred_site TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'waiting',
 offered_on TEXT, outcome_note TEXT NOT NULL DEFAULT '', recorded_by TEXT NOT NULL,
 created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS transport_plan (
 id INTEGER PRIMARY KEY AUTOINCREMENT, child_id TEXT NOT NULL, service_date TEXT NOT NULL,
 direction TEXT NOT NULL, provider TEXT NOT NULL, pickup_note TEXT NOT NULL DEFAULT '',
 status TEXT NOT NULL DEFAULT 'requested', recorded_by TEXT NOT NULL,
 created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS caregiver_contact (
 id INTEGER PRIMARY KEY AUTOINCREMENT, child_id TEXT NOT NULL, contacted_on TEXT NOT NULL,
 channel TEXT NOT NULL, purpose TEXT NOT NULL, outcome TEXT NOT NULL,
 next_action TEXT NOT NULL DEFAULT '', follow_up_on TEXT, recorded_by TEXT NOT NULL,
 created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_room_booking_interval ON room_booking(room_id, starts_at, ends_at);
CREATE INDEX IF NOT EXISTS idx_equipment_status ON clinic_equipment(site, status, category);
CREATE INDEX IF NOT EXISTS idx_checkout_due ON equipment_checkout(returned_on, due_on);
CREATE INDEX IF NOT EXISTS idx_waitlist_queue ON service_waitlist(status, priority, requested_on);
CREATE INDEX IF NOT EXISTS idx_transport_date ON transport_plan(service_date, status);
CREATE INDEX IF NOT EXISTS idx_caregiver_followup ON caregiver_contact(follow_up_on);
"""

PRIORITIES = {"routine", "soon", "urgent"}
WAITLIST_STATES = {"waiting", "offered", "accepted", "declined", "started", "closed"}
TRANSPORT_STATES = {"requested", "confirmed", "completed", "cancelled", "not_required"}
ROOM_STATES = {"booked", "cancelled", "completed"}
EQUIPMENT_STATES = {"available", "checked_out", "maintenance", "retired"}


def init_db(path=None) -> None:
    with live.connect(path or live.LIVE_DB) as conn:
        conn.executescript(SCHEMA)


def _required(value: Any, field: str, limit: int = 240) -> str:
    result = str(value or "").strip()
    if not result:
        raise ValueError(f"{field} is required")
    if len(result) > limit:
        raise ValueError(f"{field} must be at most {limit} characters")
    return result


def _iso_date(value: str, field: str) -> str:
    try:
        return date.fromisoformat(str(value)).isoformat()
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be YYYY-MM-DD") from None


def _child(child_id: str, path) -> str:
    value = _required(child_id, "child_id", 120)
    if live.get_child(value, path=path) is None:
        raise ValueError("child record does not exist")
    return value


def _actor(actor: str) -> str:
    return _required(actor, "actor", 120)


def _audit(actor: str, action: str, child_id: str, detail: str, path) -> None:
    live.log(actor, action, child_id, detail[:1000], path=path)


def create_room(site: str, room_name: str, actor: str, capacity: int = 1,
                accessible: bool = False, path=None) -> int:
    db = path or live.LIVE_DB
    site, name, actor = _required(site, "site"), _required(room_name, "room_name"), _actor(actor)
    if isinstance(capacity, bool) or not 1 <= int(capacity) <= 100:
        raise ValueError("capacity must be between 1 and 100")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            "INSERT INTO clinic_room(site,room_name,capacity,accessible,created_at) VALUES(?,?,?,?,?)",
            (site, name, int(capacity), int(bool(accessible)), now))
        room_id = int(cur.lastrowid)
    _audit(actor, "clinic_room.create", "", f"room_id={room_id}; site={site}", db)
    return room_id


def list_rooms(site: str | None = None, active_only: bool = True, path=None) -> list[dict]:
    query, params = "SELECT * FROM clinic_room WHERE 1=1", []
    if site:
        query += " AND site=?"; params.append(site)
    if active_only:
        query += " AND active=1"
    query += " ORDER BY site,room_name"
    with live.connect(path or live.LIVE_DB) as conn:
        return [dict(r) for r in conn.execute(query, params)]


def book_room(room_id: int, starts_at: str, ends_at: str, purpose: str,
              actor: str, child_id: str | None = None, path=None) -> int:
    db = path or live.LIVE_DB
    actor, purpose = _actor(actor), _required(purpose, "purpose", 500)
    try:
        start, end = datetime.fromisoformat(starts_at), datetime.fromisoformat(ends_at)
    except (TypeError, ValueError):
        raise ValueError("booking times must be ISO datetimes") from None
    if start.tzinfo != end.tzinfo or end <= start or (end-start).total_seconds() > 12*3600:
        raise ValueError("invalid room booking interval")
    child = _child(child_id, db) if child_id else None
    with live.connect(db) as conn:
        room = conn.execute("SELECT active FROM clinic_room WHERE id=?", (int(room_id),)).fetchone()
        if not room or not room["active"]:
            raise ValueError("active room does not exist")
        conflict = conn.execute(
            "SELECT id FROM room_booking WHERE room_id=? AND status='booked' AND starts_at < ? AND ends_at > ? LIMIT 1",
            (int(room_id), end.isoformat(), start.isoformat())).fetchone()
        if conflict:
            raise ValueError(f"room is already booked (booking_id={conflict['id']})")
        now = datetime.now().replace(microsecond=0).isoformat()
        cur = conn.execute(
            "INSERT INTO room_booking(room_id,child_id,starts_at,ends_at,purpose,booked_by,created_at) VALUES(?,?,?,?,?,?,?)",
            (int(room_id), child, start.isoformat(), end.isoformat(), purpose, actor, now))
        booking_id = int(cur.lastrowid)
    _audit(actor, "room_booking.create", child or "", f"booking_id={booking_id}", db)
    return booking_id


def update_room_booking(booking_id: int, status: str, actor: str, path=None) -> bool:
    db, actor = path or live.LIVE_DB, _actor(actor)
    if status not in ROOM_STATES:
        raise ValueError("invalid room booking status")
    with live.connect(db) as conn:
        row = conn.execute("SELECT child_id,status FROM room_booking WHERE id=?", (int(booking_id),)).fetchone()
        if not row:
            return False
        conn.execute("UPDATE room_booking SET status=? WHERE id=?", (status, int(booking_id)))
    _audit(actor, "room_booking.status", row["child_id"] or "", f"{booking_id}:{row['status']}->{status}", db)
    return True


def register_equipment(site: str, asset_tag: str, name: str, category: str,
                       actor: str, purchased_on: str | None = None,
                       next_service_on: str | None = None, notes: str = "", path=None) -> int:
    db = path or live.LIVE_DB
    site, tag = _required(site, "site"), _required(asset_tag, "asset_tag", 80)
    name, category, actor = _required(name, "name"), _required(category, "category"), _actor(actor)
    purchased = _iso_date(purchased_on, "purchased_on") if purchased_on else None
    service = _iso_date(next_service_on, "next_service_on") if next_service_on else None
    if purchased and service and service < purchased:
        raise ValueError("next service date cannot precede purchase date")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            "INSERT INTO clinic_equipment(site,asset_tag,name,category,purchased_on,next_service_on,notes,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (site, tag, name, category, purchased, service, str(notes or "")[:2000], now, now))
        equipment_id = int(cur.lastrowid)
    _audit(actor, "equipment.register", "", f"equipment_id={equipment_id}; tag={tag}", db)
    return equipment_id


def set_equipment_status(equipment_id: int, status: str, actor: str,
                         condition: str | None = None, path=None) -> bool:
    db, actor = path or live.LIVE_DB, _actor(actor)
    if status not in EQUIPMENT_STATES:
        raise ValueError("invalid equipment status")
    condition = _required(condition, "condition", 80) if condition else None
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        row = conn.execute("SELECT asset_tag,status FROM clinic_equipment WHERE id=?", (int(equipment_id),)).fetchone()
        if not row:
            return False
        conn.execute("UPDATE clinic_equipment SET status=?,condition=COALESCE(?,condition),updated_at=? WHERE id=?",
                     (status, condition, now, int(equipment_id)))
    _audit(actor, "equipment.status", "", f"{row['asset_tag']}:{row['status']}->{status}", db)
    return True


def list_equipment(site: str | None = None, status: str | None = None, path=None) -> list[dict]:
    query, params = "SELECT * FROM clinic_equipment WHERE 1=1", []
    if site:
        query += " AND site=?"; params.append(site)
    if status:
        if status not in EQUIPMENT_STATES: raise ValueError("invalid equipment status")
        query += " AND status=?"; params.append(status)
    query += " ORDER BY site,category,name"
    with live.connect(path or live.LIVE_DB) as conn:
        return [dict(r) for r in conn.execute(query, params)]


def checkout_equipment(equipment_id: int, checked_out_to: str, checked_out_on: str,
                       actor: str, child_id: str | None = None, due_on: str | None = None,
                       condition_out: str = "good", path=None) -> int:
    db = path or live.LIVE_DB
    recipient, actor = _required(checked_out_to, "checked_out_to"), _actor(actor)
    start = _iso_date(checked_out_on, "checked_out_on")
    due = _iso_date(due_on, "due_on") if due_on else None
    if due and due < start: raise ValueError("due_on cannot precede checkout")
    child = _child(child_id, db) if child_id else None
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        item = conn.execute("SELECT status,asset_tag FROM clinic_equipment WHERE id=?", (int(equipment_id),)).fetchone()
        if not item or item["status"] != "available":
            raise ValueError("equipment is not available")
        cur = conn.execute(
            "INSERT INTO equipment_checkout(equipment_id,child_id,checked_out_to,checked_out_on,due_on,condition_out,recorded_by,created_at) VALUES(?,?,?,?,?,?,?,?)",
            (int(equipment_id), child, recipient, start, due, _required(condition_out,"condition_out",80), actor, now))
        conn.execute("UPDATE clinic_equipment SET status='checked_out',updated_at=? WHERE id=?", (now,int(equipment_id)))
        checkout_id = int(cur.lastrowid)
    _audit(actor, "equipment.checkout", child or "", f"checkout_id={checkout_id}; asset={item['asset_tag']}", db)
    return checkout_id


def return_equipment(checkout_id: int, returned_on: str, condition_in: str,
                     actor: str, path=None) -> bool:
    db, actor = path or live.LIVE_DB, _actor(actor)
    returned, condition = _iso_date(returned_on,"returned_on"), _required(condition_in,"condition_in",80)
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        row = conn.execute(
            "SELECT c.equipment_id,c.child_id,c.checked_out_on,c.returned_on,e.asset_tag FROM equipment_checkout c JOIN clinic_equipment e ON e.id=c.equipment_id WHERE c.id=?",
            (int(checkout_id),)).fetchone()
        if not row or row["returned_on"]: return False
        if returned < row["checked_out_on"]: raise ValueError("return date cannot precede checkout")
        conn.execute("UPDATE equipment_checkout SET returned_on=?,condition_in=? WHERE id=?",
                     (returned,condition,int(checkout_id)))
        new_status = "maintenance" if condition.lower() not in {"good","clean","working"} else "available"
        conn.execute("UPDATE clinic_equipment SET status=?,condition=?,updated_at=? WHERE id=?",
                     (new_status,condition,now,row["equipment_id"]))
    _audit(actor,"equipment.return",row["child_id"] or "",f"checkout_id={checkout_id}; asset={row['asset_tag']}; status={new_status}",db)
    return True


def add_to_waitlist(child_id: str, service: str, requested_on: str, actor: str,
                    priority: str = "routine", preferred_site: str = "", path=None) -> int:
    db = path or live.LIVE_DB
    child, service, actor = _child(child_id,db), _required(service,"service"), _actor(actor)
    requested = _iso_date(requested_on,"requested_on")
    if priority not in PRIORITIES: raise ValueError("invalid priority")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            "INSERT INTO service_waitlist(child_id,service,priority,requested_on,preferred_site,recorded_by,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
            (child,service,priority,requested,str(preferred_site or "")[:120],actor,now,now))
        item_id = int(cur.lastrowid)
    _audit(actor,"waitlist.add",child,f"waitlist_id={item_id}; service={service}; priority={priority}",db)
    return item_id


def update_waitlist(item_id: int, status: str, actor: str, outcome_note: str = "", path=None) -> bool:
    db, actor = path or live.LIVE_DB, _actor(actor)
    if status not in WAITLIST_STATES: raise ValueError("invalid waitlist status")
    note = str(outcome_note or "").strip()
    if len(note)>2000: raise ValueError("outcome_note must be at most 2000 characters")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        row = conn.execute("SELECT child_id,status FROM service_waitlist WHERE id=?", (int(item_id),)).fetchone()
        if not row: return False
        offered = now[:10] if status == "offered" else None
        conn.execute("UPDATE service_waitlist SET status=?,offered_on=COALESCE(?,offered_on),outcome_note=?,updated_at=? WHERE id=?",
                     (status,offered,note,now,int(item_id)))
    _audit(actor,"waitlist.update",row["child_id"],f"{item_id}:{row['status']}->{status}",db)
    return True


def list_waitlist(status: str = "waiting", path=None) -> list[dict]:
    if status not in WAITLIST_STATES: raise ValueError("invalid waitlist status")
    with live.connect(path or live.LIVE_DB) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM service_waitlist WHERE status=? ORDER BY CASE priority WHEN 'urgent' THEN 0 WHEN 'soon' THEN 1 ELSE 2 END,requested_on,id",
            (status,))]


def record_transport(child_id: str, service_date: str, direction: str, provider: str,
                     actor: str, pickup_note: str = "", path=None) -> int:
    db = path or live.LIVE_DB
    child, actor = _child(child_id,db), _actor(actor)
    day = _iso_date(service_date,"service_date")
    if direction not in {"to_clinic","from_clinic","both"}: raise ValueError("invalid transport direction")
    provider = _required(provider,"provider",160)
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            "INSERT INTO transport_plan(child_id,service_date,direction,provider,pickup_note,recorded_by,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
            (child,day,direction,provider,str(pickup_note or "")[:1000],actor,now,now))
        transport_id = int(cur.lastrowid)
    _audit(actor,"transport.request",child,f"transport_id={transport_id}; date={day}",db)
    return transport_id


def update_transport(transport_id: int, status: str, actor: str, path=None) -> bool:
    db, actor = path or live.LIVE_DB, _actor(actor)
    if status not in TRANSPORT_STATES: raise ValueError("invalid transport status")
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        row = conn.execute("SELECT child_id,status FROM transport_plan WHERE id=?", (int(transport_id),)).fetchone()
        if not row: return False
        conn.execute("UPDATE transport_plan SET status=?,updated_at=? WHERE id=?",(status,now,int(transport_id)))
    _audit(actor,"transport.status",row["child_id"],f"{transport_id}:{row['status']}->{status}",db)
    return True


def record_caregiver_contact(child_id: str, contacted_on: str, channel: str,
                             purpose: str, outcome: str, actor: str,
                             next_action: str = "", follow_up_on: str | None = None,
                             path=None) -> int:
    db = path or live.LIVE_DB
    child, actor = _child(child_id,db), _actor(actor)
    day = _iso_date(contacted_on,"contacted_on")
    follow = _iso_date(follow_up_on,"follow_up_on") if follow_up_on else None
    if follow and follow < day: raise ValueError("follow_up_on cannot precede contact date")
    channel = _required(channel,"channel",80)
    purpose = _required(purpose,"purpose",300)
    outcome = _required(outcome,"outcome",2000)
    now = datetime.now().replace(microsecond=0).isoformat()
    with live.connect(db) as conn:
        cur = conn.execute(
            "INSERT INTO caregiver_contact(child_id,contacted_on,channel,purpose,outcome,next_action,follow_up_on,recorded_by,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (child,day,channel,purpose,outcome,str(next_action or "")[:1000],follow,actor,now))
        contact_id = int(cur.lastrowid)
    _audit(actor,"caregiver_contact.record",child,f"contact_id={contact_id}; channel={channel}",db)
    return contact_id


def due_equipment_returns(as_of: str | None = None, path=None) -> list[dict]:
    day = _iso_date(as_of or date.today().isoformat(),"as_of")
    with live.connect(path or live.LIVE_DB) as conn:
        return [dict(r) for r in conn.execute(
            "SELECT c.*,e.asset_tag,e.name AS equipment_name FROM equipment_checkout c JOIN clinic_equipment e ON e.id=c.equipment_id WHERE c.returned_on IS NULL AND c.due_on IS NOT NULL AND c.due_on<=? ORDER BY c.due_on,c.id",(day,))]


def service_delivery_summary(as_of: str | None = None, path=None) -> dict[str, Any]:
    day = _iso_date(as_of or date.today().isoformat(),"as_of")
    with live.connect(path or live.LIVE_DB) as conn:
        def count(sql, params=()):
            return int(conn.execute(sql,params).fetchone()[0])
        return {
            "as_of": day,
            "active_rooms": count("SELECT COUNT(*) FROM clinic_room WHERE active=1"),
            "available_equipment": count("SELECT COUNT(*) FROM clinic_equipment WHERE status='available'"),
            "equipment_in_maintenance": count("SELECT COUNT(*) FROM clinic_equipment WHERE status='maintenance'"),
            "waiting_children": count("SELECT COUNT(*) FROM service_waitlist WHERE status='waiting'"),
            "urgent_waiting": count("SELECT COUNT(*) FROM service_waitlist WHERE status='waiting' AND priority='urgent'"),
            "transport_requested": count("SELECT COUNT(*) FROM transport_plan WHERE status='requested' AND service_date>=?",(day,)),
            "caregiver_followups_due": count("SELECT COUNT(*) FROM caregiver_contact WHERE follow_up_on<=?",(day,)),
            "equipment_returns_due": count("SELECT COUNT(*) FROM equipment_checkout WHERE returned_on IS NULL AND due_on<=?",(day,)),
        }
