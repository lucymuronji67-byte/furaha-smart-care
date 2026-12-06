"""Care coordination action workflow tests."""
import pytest

from app import care_coordination as coordination
from app import live


@pytest.fixture()
def store(tmp_path):
    path = tmp_path / "coordination.sqlite3"
    live.init_db(path)
    coordination.init_db(path)
    child = live.register_child(display_ref="COORD-1", path=path)
    other = live.register_child(display_ref="COORD-2", path=path)
    return path, child, other


def make_action(path, child, **overrides):
    values = {
        "child_id": child,
        "title": "Arrange caregiver training",
        "category": "caregiver_support",
        "assigned_to": "therapist-a",
        "created_by": "admin",
        "due_on": "2026-12-10",
        "path": path,
    }
    values.update(overrides)
    return coordination.create_action(**values)


def test_create_action_persists_metadata_and_audit_history(store):
    path, child, _ = store
    action_id = make_action(path, child, description="Agree a suitable time")
    item = coordination.get_action(action_id, path=path)
    assert item["child_id"] == child
    assert item["status"] == "open"
    assert item["priority"] == "routine"
    assert item["assigned_to"] == "therapist-a"
    assert item["description"] == "Agree a suitable time"
    assert [event["event_type"] for event in item["events"]] == ["created"]
    assert coordination.action_history(action_id, path=path)[0]["actor"] == "admin"


def test_creation_validates_child_text_category_priority_and_date(store):
    path, child, _ = store
    with pytest.raises(ValueError, match="does not exist"):
        make_action(path, "missing")
    with pytest.raises(ValueError, match="title is required"):
        make_action(path, child, title=" ")
    with pytest.raises(ValueError, match="category"):
        make_action(path, child, category="diagnosis")
    with pytest.raises(ValueError, match="priority"):
        make_action(path, child, priority="critical")
    with pytest.raises(ValueError, match="ISO date"):
        make_action(path, child, due_on="next week")


def test_dependencies_must_exist_and_belong_to_same_child(store):
    path, child, other = store
    first = make_action(path, child)
    other_action = make_action(path, other, title="Other child action")
    with pytest.raises(ValueError, match="does not exist"):
        make_action(path, child, depends_on=[99999])
    with pytest.raises(ValueError, match="same child"):
        make_action(path, child, depends_on=[other_action])
    second = make_action(path, child, title="Follow-up action", depends_on=[first])
    assert coordination.get_action(second, path=path)["dependencies"] == [first]
    assert coordination.dependency_graph(child, path=path) == {second: [first]}


def test_dependencies_block_completion_until_prerequisite_is_complete(store):
    path, child, _ = store
    first = make_action(path, child, title="Confirm equipment availability")
    second = make_action(path, child, title="Train caregiver", depends_on=[first])
    with pytest.raises(ValueError, match="dependencies"):
        coordination.update_action(second, "completed", "therapist", path=path)
    assert coordination.update_action(first, "completed", "therapist", path=path)
    assert coordination.update_action(second, "completed", "therapist", path=path)
    assert coordination.get_action(second, path=path)["status"] == "completed"


def test_terminal_actions_cannot_be_reopened_or_reassigned(store):
    path, child, _ = store
    action_id = make_action(path, child)
    assert coordination.update_action(action_id, "cancelled", "admin", path=path)
    with pytest.raises(ValueError, match="terminal"):
        coordination.update_action(action_id, "open", "admin", assigned_to="other", path=path)


def test_update_records_owner_due_date_and_event_details(store):
    path, child, _ = store
    action_id = make_action(path, child)
    assert coordination.update_action(
        action_id, "in_progress", "therapist-b",
        assigned_to="therapist-b", due_on="2026-12-12", path=path,
    )
    item = coordination.get_action(action_id, path=path)
    assert item["assigned_to"] == "therapist-b"
    assert item["due_on"] == "2026-12-12"
    assert len(item["events"]) == 2
    assert "therapist-b" in item["events"][-1]["detail"]


def test_filters_and_overdue_worklist_exclude_terminal_actions(store):
    path, child, _ = store
    overdue = make_action(path, child, due_on="2026-12-01", priority="urgent")
    completed = make_action(path, child, title="Completed action", due_on="2026-12-01")
    cancelled = make_action(path, child, title="Cancelled action", due_on="2026-12-01")
    coordination.update_action(completed, "completed", "admin", path=path)
    coordination.update_action(cancelled, "cancelled", "admin", path=path)
    assert [row["id"] for row in coordination.overdue_actions("2026-12-06", path=path)] == [overdue]
    assert len(coordination.list_actions(child_id=child, status="open", path=path)) == 1
    assert coordination.list_actions(assigned_to="nobody", path=path) == []


def test_summary_is_aggregate_and_uses_explicit_cutoff(store):
    path, child, _ = store
    make_action(path, child, due_on="2026-12-01", priority="urgent")
    completed = make_action(path, child, title="Done", due_on="2026-12-20")
    coordination.update_action(completed, "completed", "admin", path=path)
    result = coordination.action_summary("2026-12-06", path=path)
    assert result["total"] == 2
    assert result["overdue"] == 1
    assert result["by_status"]["completed"] == 1
    assert result["by_priority"]["urgent"] == 1
    assert result["completion_percent"] == 50.0
    assert "child_id" not in result
    with pytest.raises(ValueError, match="ISO date"):
        coordination.action_summary("today", path=path)


def test_missing_action_returns_false_or_empty_history(store):
    path, _, _ = store
    assert coordination.get_action(1234, path=path) is None
    assert coordination.update_action(1234, "open", "admin", path=path) is False
    assert coordination.action_history(1234, path=path) == []


def test_invalid_status_and_completion_note_are_rejected(store):
    path, child, _ = store
    action_id = make_action(path, child)
    with pytest.raises(ValueError, match="status"):
        coordination.update_action(action_id, "waiting", "admin", path=path)
    with pytest.raises(ValueError, match="completion_note"):
        coordination.update_action(
            action_id, "completed", "admin", completion_note=" ", path=path
        )
