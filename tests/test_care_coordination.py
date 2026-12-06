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


def test_template_lifecycle_and_published_template_immutability(store):
    path, child, _ = store
    template_id = coordination.create_template(
        "Caregiver onboarding",
        "A reusable sequence for caregiver support",
        [
            {"title": "Confirm caregiver availability",
             "category": "caregiver_support", "due_after_days": 2},
            {"title": "Deliver training",
             "category": "caregiver_support", "priority": "soon",
             "due_after_days": 7},
        ],
        "admin", path=path,
    )
    draft = coordination.get_template(template_id, path=path)
    assert draft["status"] == "draft"
    assert len(draft["steps"]) == 2
    assert coordination.update_template(
        template_id, "Updated onboarding", "Updated description",
        [{"title": "Confirm schedule", "category": "review"}],
        "admin", path=path,
    )
    assert coordination.publish_template(template_id, "admin", path=path)
    assert coordination.list_templates(path=path)[0]["id"] == template_id
    with pytest.raises(ValueError, match="only draft"):
        coordination.update_template(
            template_id, "Invalid edit", "",
            [{"title": "Changed", "category": "other"}],
            "admin", path=path,
        )
    assert coordination.archive_template(template_id, "admin", path=path)
    assert coordination.list_templates(path=path) == []


def test_template_creation_rejects_empty_or_invalid_steps(store):
    path, _, _ = store
    with pytest.raises(ValueError, match="at least one"):
        coordination.create_template("Empty", "", [], "admin", path=path)
    with pytest.raises(ValueError, match="category or priority"):
        coordination.create_template(
            "Invalid", "", [{"title": "Step", "category": "unknown"}],
            "admin", path=path,
        )
    with pytest.raises(ValueError, match="due_after_days"):
        coordination.create_template(
            "Invalid offset", "",
            [{"title": "Step", "category": "other", "due_after_days": 400}],
            "admin", path=path,
        )


def test_published_template_instantiates_atomic_sequential_actions(store):
    path, child, _ = store
    template_id = coordination.create_template(
        "Equipment handoff", "",
        [
            {"title": "Confirm equipment", "category": "equipment",
             "due_after_days": 1},
            {"title": "Arrange delivery", "category": "equipment",
             "due_after_days": 4},
            {"title": "Confirm receipt", "category": "review"},
        ],
        "admin", path=path,
    )
    with pytest.raises(ValueError, match="published"):
        coordination.instantiate_template(template_id, child, "therapist",
                                           "admin", path=path)
    coordination.publish_template(template_id, "admin", path=path)
    ids = coordination.instantiate_template(
        template_id, child, "therapist-a", "admin",
        start_on="2026-12-06", path=path,
    )
    assert len(ids) == 3
    first, second, third = [coordination.get_action(i, path=path) for i in ids]
    assert first["due_on"] == "2026-12-07"
    assert second["due_on"] == "2026-12-10"
    assert first["dependencies"] == []
    assert second["dependencies"] == [ids[0]]
    assert third["dependencies"] == [ids[1]]
    assert first["source_type"] == "template"
    assert first["source_id"] == f"{template_id}:v1"


def test_template_instantiation_rejects_missing_child_and_archived_template(store):
    path, child, _ = store
    template_id = coordination.create_template(
        "Simple", "", [{"title": "Step", "category": "other"}],
        "admin", path=path,
    )
    coordination.publish_template(template_id, "admin", path=path)
    with pytest.raises(ValueError, match="child record"):
        coordination.instantiate_template(template_id, "missing", "therapist",
                                           "admin", path=path)
    coordination.archive_template(template_id, "admin", path=path)
    with pytest.raises(ValueError, match="published"):
        coordination.instantiate_template(template_id, child, "therapist",
                                           "admin", path=path)


def test_assignee_workload_and_calendar_are_bounded_and_filtered(store):
    path, child, _ = store
    first = make_action(path, child, due_on="2026-12-05", priority="urgent")
    second = make_action(path, child, title="Second task", due_on="2026-12-12",
                         assigned_to="therapist-b", priority="soon")
    done = make_action(path, child, title="Done", due_on="2026-12-06")
    coordination.update_action(done, "completed", "admin", path=path)
    workload = coordination.assignee_workload("2026-12-06", path=path)
    a = next(item for item in workload if item["assigned_to"] == "therapist-a")
    b = next(item for item in workload if item["assigned_to"] == "therapist-b")
    assert a["overdue"] == 1
    assert a["urgent"] == 1
    assert b["open"] == 1
    calendar = coordination.action_calendar(
        "2026-12-01", "2026-12-31", assigned_to="therapist-b", path=path
    )
    assert [item["id"] for item in calendar] == [second]
    with pytest.raises(ValueError, match="earlier"):
        coordination.action_calendar("2026-12-31", "2026-12-01", path=path)
    with pytest.raises(ValueError, match="exceed"):
        coordination.action_calendar("2026-01-01", "2027-01-03", path=path)


def test_dependency_readiness_explains_pending_prerequisites(store):
    path, child, _ = store
    first = make_action(path, child, title="Prerequisite")
    second = make_action(path, child, title="Dependent", depends_on=[first])
    readiness = coordination.dependency_readiness(second, path=path)
    assert readiness["exists"] is True
    assert readiness["ready"] is False
    assert readiness["pending"][0]["id"] == first
    coordination.update_action(first, "completed", "admin", path=path)
    assert coordination.dependency_readiness(second, path=path)["ready"] is True
    assert coordination.dependency_readiness(98765, path=path) == {
        "exists": False, "ready": False, "pending": []
    }
