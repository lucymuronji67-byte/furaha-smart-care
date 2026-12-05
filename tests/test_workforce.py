"""Workforce planning and caseload workflow tests."""
import pytest

from app import live
from app import workforce


@pytest.fixture()
def store(tmp_path):
    path = tmp_path / "workforce.sqlite3"
    live.init_db(path)
    workforce.init_db(path)
    child = live.register_child(display_ref="WORKFORCE-1", path=path)
    workforce.register_staff("therapist-a", "Therapist A", "occupational therapy",
                             "main", "admin", weekly_capacity=24, path=path)
    workforce.register_staff("therapist-b", "Therapist B", "physiotherapy",
                             "main", "admin", weekly_capacity=18, path=path)
    return path, child


def test_staff_registration_and_capacity_updates(store):
    path, _ = store
    assert workforce.update_staff("therapist-a", "admin", weekly_capacity=30, path=path)
    summary = workforce.workforce_summary("2026-12-06", path=path)
    assert summary["active_staff"] == 2
    assert summary["weekly_capacity"] == 48
    assert workforce.list_staff(site="main", path=path)[0]["weekly_capacity"] == 30


def test_leave_overlap_is_rejected_and_summary_marks_absence(store):
    path, _ = store
    workforce.record_leave("therapist-a", "2026-12-08", "2026-12-10",
                           "annual", "admin", path=path)
    with pytest.raises(ValueError, match="overlaps"):
        workforce.record_leave("therapist-a", "2026-12-09", "2026-12-11",
                               "sick", "admin", path=path)
    summary = workforce.workforce_summary("2026-12-09", path=path)
    assert summary["staff_on_leave"] == 1
    assert next(x for x in summary["staff"] if x["username"] == "therapist-a")["on_leave"]


def test_caseload_assignment_requires_existing_child_and_active_staff(store):
    path, child = store
    assignment = workforce.assign_caseload(child, "therapist-a", "OT", "2026-12-01",
                                           "admin", expected_sessions=12, path=path)
    assert assignment > 0
    assert workforce.caseload_for_staff("therapist-a", path=path)[0]["child_id"] == child
    with pytest.raises(ValueError, match="already exists"):
        workforce.assign_caseload(child, "therapist-a", "OT", "2026-12-02", "admin", path=path)
    with pytest.raises(ValueError, match="does not exist"):
        workforce.assign_caseload("missing", "therapist-a", "OT", "2026-12-02", "admin", path=path)
    assert workforce.update_caseload(assignment, "completed", "admin",
                                     ended_on="2026-12-06", path=path)
    assert workforce.caseload_for_staff("therapist-a", path=path) == []


def test_inactive_staff_cannot_receive_new_caseload(store):
    path, child = store
    workforce.update_staff("therapist-a", "admin", active=False, path=path)
    with pytest.raises(ValueError, match="active staff"):
        workforce.assign_caseload(child, "therapist-a", "OT", "2026-12-01", "admin", path=path)


def test_coverage_validates_staff_and_is_counted(store):
    path, _ = store
    coverage = workforce.record_coverage("therapist-a", "therapist-b",
                                         "2026-12-07", "2026-12-09",
                                         "planned leave cover", "admin", path=path)
    assert coverage > 0
    summary = workforce.workforce_summary("2026-12-08", site="main", path=path)
    assert summary["planned_coverage"] == 1
    with pytest.raises(ValueError, match="must differ"):
        workforce.record_coverage("therapist-a", "therapist-a",
                                   "2026-12-07", "2026-12-09", "cover", "admin", path=path)


def test_invalid_capacity_dates_and_statuses_are_rejected(store):
    path, _ = store
    with pytest.raises(ValueError, match="weekly_capacity"):
        workforce.register_staff("bad", "Bad", "OT", "main", "admin",
                                 weekly_capacity=100, path=path)
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        workforce.record_leave("therapist-a", "tomorrow", "2026-12-10",
                               "annual", "admin", path=path)
    with pytest.raises(ValueError, match="status"):
        workforce.update_caseload(1, "unknown", "admin", path=path)
