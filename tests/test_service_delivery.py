"""Tests for clinic resource and service-delivery workflows."""
from __future__ import annotations

import pytest

from app import live
from app import service_delivery as service


@pytest.fixture()
def store(tmp_path):
    path = tmp_path / "service.sqlite3"
    live.init_db(path)
    service.init_db(path)
    child = live.register_child(display_ref="SERVICE-1", path=path)
    return path, child


def test_room_booking_rejects_overlapping_intervals_and_audits(store):
    path, child = store
    room = service.create_room("main", "Sensory room", "admin", accessible=True, path=path)
    first = service.book_room(room, "2026-12-07T09:00:00", "2026-12-07T10:00:00",
                              "therapy", "admin", child, path)
    assert first > 0
    with pytest.raises(ValueError, match="already booked"):
        service.book_room(room, "2026-12-07T09:30:00", "2026-12-07T10:30:00",
                          "assessment", "admin", path=path)
    assert service.update_room_booking(first, "completed", "admin", path)
    assert any(x["action"] == "room_booking.create" for x in live.recent_audit(path=path))


def test_equipment_checkout_and_return_routes_damaged_item_to_maintenance(store):
    path, child = store
    item = service.register_equipment("main", "ASSET-001", "Balance board",
                                       "gross_motor", "admin", path=path)
    checkout = service.checkout_equipment(item, "Guardian", "2026-12-01",
                                          "admin", child, "2026-12-10", path=path)
    assert service.list_equipment(path=path)[0]["status"] == "checked_out"
    assert service.return_equipment(checkout, "2026-12-08", "damaged", "admin", path)
    assert service.list_equipment(path=path)[0]["status"] == "maintenance"
    assert service.due_equipment_returns("2026-12-09", path) == []


def test_equipment_checkout_prevents_double_checkout(store):
    path, _ = store
    item = service.register_equipment("main", "ASSET-002", "Therapy ball",
                                       "sensory", "admin", path=path)
    service.checkout_equipment(item, "Staff", "2026-12-01", "admin", path=path)
    with pytest.raises(ValueError, match="not available"):
        service.checkout_equipment(item, "Other staff", "2026-12-02", "admin", path=path)


def test_waitlist_orders_urgent_before_routine(store):
    path, child = store
    routine = service.add_to_waitlist(child, "occupational therapy", "2026-12-01",
                                      "admin", path=path)
    urgent = service.add_to_waitlist(child, "sensory assessment", "2026-12-02",
                                     "admin", priority="urgent", path=path)
    rows = service.list_waitlist(path=path)
    assert [row["id"] for row in rows] == [urgent, routine]
    assert service.update_waitlist(urgent, "offered", "admin", "Appointment offered", path)
    assert service.list_waitlist("offered", path)[0]["offered_on"]


def test_transport_and_caregiver_followup_are_summarised(store):
    path, child = store
    transport = service.record_transport(child, "2026-12-10", "both", "Clinic driver",
                                         "admin", "Call on arrival", path)
    assert service.update_transport(transport, "confirmed", "admin", path)
    service.record_caregiver_contact(
        child, "2026-12-01", "phone", "attendance", "Guardian requested a reminder",
        "admin", next_action="Call before next session", follow_up_on="2026-12-05",
        path=path,
    )
    summary = service.service_delivery_summary("2026-12-05", path)
    assert summary["caregiver_followups_due"] == 1
    assert summary["transport_requested"] == 0


def test_invalid_child_dates_and_statuses_are_rejected(store):
    path, _ = store
    with pytest.raises(ValueError, match="does not exist"):
        service.add_to_waitlist("unknown", "therapy", "2026-12-01", "admin", path=path)
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        service.record_transport("unknown", "not-a-date", "both", "driver", "admin", path=path)
    with pytest.raises(ValueError, match="status"):
        service.update_waitlist(1, "made-up", "admin", path=path)


def test_service_summary_counts_rooms_equipment_and_waitlist(store):
    path, child = store
    service.create_room("main", "Room 1", "admin", path=path)
    service.register_equipment("main", "ASSET-003", "Fine motor kit",
                               "fine_motor", "admin", path=path)
    service.add_to_waitlist(child, "therapy", "2026-12-01", "admin", priority="urgent", path=path)
    summary = service.service_delivery_summary("2026-12-01", path)
    assert summary["active_rooms"] == 1
    assert summary["available_equipment"] == 1
    assert summary["waiting_children"] == 1
    assert summary["urgent_waiting"] == 1
