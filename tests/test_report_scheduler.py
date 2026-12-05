"""Tests for scheduled aggregate reports and quality monitoring."""
from datetime import datetime, timedelta

import pytest

from app import analytics, clinical_ops, live, quality_assurance, report_scheduler, safeguarding


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "scheduled.sqlite3"
    live.init_db(path)
    clinical_ops.init_db(path)
    quality_assurance.init_db(path)
    safeguarding.init_db(path)
    analytics.init_db(path)
    report_scheduler.init_db(path)
    return path


def test_schedule_creation_is_admin_only_and_allowlisted(store):
    with pytest.raises(PermissionError):
        report_scheduler.create_schedule(
            "clinical_activity", "weekly", "therapist", "therapist", path=store)
    with pytest.raises(ValueError, match="unsupported"):
        report_scheduler.create_schedule(
            "raw_children", "weekly", "admin", "admin", path=store)
    with pytest.raises(ValueError, match="cadence"):
        report_scheduler.create_schedule(
            "clinical_activity", "daily", "admin", "admin", path=store)


def test_due_schedule_generates_aggregate_artifact_and_quality_snapshot(store):
    now = datetime.now().replace(microsecond=0)
    first_run = now + timedelta(days=1)
    created = report_scheduler.create_schedule(
        "clinical_activity", "weekly", "admin", "admin",
        first_run_at=first_run.isoformat(), path=store)
    result = report_scheduler.run_due_schedules(
        now=first_run + timedelta(hours=1), path=store)
    assert result["generated"][0]["schedule_id"] == created["id"]
    assert result["quality_issue_count"] == 0
    history = report_scheduler.quality_history(path=store)
    assert len(history) == 1
    assert history[0]["metrics"]["privacy"] == "aggregate_counts_only"
    assert report_scheduler.list_schedules("admin", "admin", path=store)[0]["next_run_at"] > first_run.isoformat()


def test_pdf_export_is_audited_and_contains_pdf_signature(store):
    pytest.importorskip("reportlab")
    result = analytics.export_aggregate_report_pdf(
        "clinical_activity", "2026-12-01", "2026-12-31",
        "admin", "admin", path=store)
    assert result["content"].startswith(b"%PDF")
    assert result["content_type"] == "application/pdf"
    audit = analytics.list_export_audit("admin", "admin", path=store)
    assert len(audit) == 1
    assert audit[0]["sha256"] == result["sha256"]
