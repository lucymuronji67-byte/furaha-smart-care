import csv
import io
import pytest
from app import live, clinical_ops, quality_assurance, safeguarding, reporting, analytics


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "analytics.sqlite3"
    live.init_db(path)
    clinical_ops.init_db(path)
    quality_assurance.init_db(path)
    safeguarding.init_db(path)
    analytics.init_db(path)
    return path


def test_data_quality_summary_is_aggregate_and_counts_missing_metadata(store):
    child = live.register_child(display_ref="", path=store)
    summary = analytics.data_quality_summary(path=store)
    assert summary["active_children"] == 1
    assert summary["children_missing_display_reference"] == 1
    assert summary["privacy"] == "aggregate_counts_only"
    assert child not in str(summary)


def test_export_requires_role_and_writes_audit(store):
    with pytest.raises(PermissionError):
        analytics.export_aggregate_report("clinical_activity", "2026-12-01",
                                          "2026-12-31", "viewer", "viewer", path=store)
    result = analytics.export_aggregate_report(
        "clinical_activity", "2026-12-01", "2026-12-31",
        "therapist-1", "therapist", path=store)
    assert result["content_type"].startswith("text/csv")
    rows = list(csv.reader(io.StringIO(result["content"].decode("utf-8"))))
    assert rows[0] == ["metric", "value"]
    assert result["sha256"]
    audit = analytics.list_export_audit("therapist-1", "therapist", path=store)
    assert len(audit) == 1
    assert audit[0]["sha256"] == result["sha256"]


def test_therapist_only_sees_own_exports_admin_sees_all(store):
    for actor in ("therapist-1", "therapist-2"):
        analytics.export_aggregate_report("clinical_activity", "2026-12-01",
            "2026-12-31", actor, "therapist", path=store)
    assert len(analytics.list_export_audit("therapist-1", "therapist", path=store)) == 1
    assert len(analytics.list_export_audit("admin", "admin", path=store)) == 2


def test_export_validation_and_audit_limit(store):
    with pytest.raises(ValueError, match="unsupported report_key"):
        analytics.export_aggregate_report("raw_children", "2026-12-01",
            "2026-12-31", "admin", "admin", path=store)
    with pytest.raises(ValueError, match="limit"):
        analytics.list_export_audit("admin", "admin", limit=0, path=store)
