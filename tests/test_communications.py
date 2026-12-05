"""Tests for auditable reminder queue and delivery tracking."""
import pytest

from app import live
from app import communications as comms


@pytest.fixture()
def store(tmp_path):
    path = tmp_path / "communications.sqlite3"
    live.init_db(path)
    comms.init_db(path)
    child = live.register_child(display_ref="COMMS-1", path=path)
    return path, child


def test_preference_requires_explicit_grant_before_queueing(store):
    path, child = store
    preference = comms.set_preference(child, "Parent", "sms", "+10000000000",
                                      "admin", consent_status="unknown", path=path)
    with pytest.raises(ValueError, match="consent is not granted"):
        comms.queue_message(child, "sms", "+10000000000", "Reminder",
                            "appointment_reminder", "2026-12-06T08:00:00",
                            "admin", "reminder-1", preference_id=preference, path=path)
    comms.set_preference(child, "Parent", "sms", "+10000000000",
                         "admin", consent_status="granted", path=path)
    assert comms.list_preferences(child, path)[0]["consent_status"] == "granted"


def test_queue_is_idempotent_and_due_messages_are_claimed(store):
    path, child = store
    first = comms.queue_message(child, "email", "parent@example.test",
                                "Session tomorrow", "appointment_reminder",
                                "2026-12-06T08:00:00", "admin", "same-key", path=path)
    second = comms.queue_message(child, "email", "parent@example.test",
                                 "Duplicate", "appointment_reminder",
                                 "2026-12-06T08:00:00", "admin", "same-key", path=path)
    assert first == second
    claimed = comms.claim_due_messages("2026-12-06T09:00:00", path=path)
    assert [row["id"] for row in claimed] == [first]
    assert comms.claim_due_messages("2026-12-06T09:00:00", path=path) == []


def test_temporary_failure_requeues_and_success_marks_delivered(store):
    path, child = store
    message = comms.queue_message(child, "sms", "+10000000000", "Reminder",
                                  "appointment_reminder", "2026-12-06T08:00:00",
                                  "admin", "retry-key", max_attempts=2, path=path)
    assert comms.claim_due_messages("2026-12-06T09:00:00", path=path)
    assert comms.record_attempt(message, "temporary_failure", "worker",
                                error="provider unavailable", path=path) == "queued"
    assert comms.claim_due_messages("2026-12-06T09:01:00", path=path)
    assert comms.record_attempt(message, "delivered", "worker",
                                provider_reference="provider-123", path=path) == "delivered"
    row = comms.list_messages(child_id=child, path=path)[0]
    assert row["attempts"] == 2
    assert row["delivered_at"]


def test_retry_limit_and_permanent_failure_close_message(store):
    path, child = store
    message = comms.queue_message(child, "email", "parent@example.test", "Update",
                                  "care_update", "2026-12-06T08:00:00", "admin",
                                  "fail-key", max_attempts=1, path=path)
    comms.claim_due_messages("2026-12-06T09:00:00", path=path)
    assert comms.record_attempt(message, "temporary_failure", "worker", path=path) == "failed"
    assert comms.list_messages(status="failed", path=path)[0]["attempts"] == 1


def test_cancellation_and_summary_are_audited(store):
    path, child = store
    message = comms.queue_message(child, "letter", "Clinic office", "Please call",
                                  "follow_up", "2026-12-08T08:00:00", "admin",
                                  "cancel-key", path=path)
    assert comms.cancel_message(message, "admin", path)
    assert not comms.cancel_message(message, "admin", path)
    summary = comms.communication_summary("2026-12-08", path)
    assert summary["by_status"]["cancelled"] == 1
    assert summary["due_to_send"] == 0
    assert any(row["action"] == "communication.cancel" for row in live.recent_audit(path=path))


def test_validation_blocks_bad_channels_dates_and_recipients(store):
    path, child = store
    with pytest.raises(ValueError, match="unsupported"):
        comms.queue_message(child, "fax", "123", "body", "update",
                            "2026-12-06T08:00:00", "admin", "bad-channel", path=path)
    with pytest.raises(ValueError, match="ISO datetime"):
        comms.queue_message(child, "sms", "123", "body", "update",
                            "tomorrow", "admin", "bad-date", path=path)
    with pytest.raises(ValueError, match="does not exist"):
        comms.set_preference("unknown", "Parent", "sms", "123", "admin", path=path)
    with pytest.raises(ValueError, match="max_attempts"):
        comms.queue_message(child, "sms", "123", "body", "update",
                            "2026-12-06T08:00:00", "admin", "bad-attempts",
                            max_attempts=20, path=path)
