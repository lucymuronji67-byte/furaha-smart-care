import pytest
from app import live, clinical_ops, quality_assurance, safeguarding, reporting


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "reporting.sqlite3"
    live.init_db(path)
    clinical_ops.init_db(path)
    quality_assurance.init_db(path)
    safeguarding.init_db(path)
    return path


def test_clinical_report_returns_aggregate_counts_only(store):
    path = store
    child = live.register_child(display_ref="REPORT-1", path=path)
    live.record_visit(child, "2026-12-05", attended=True, path=path)
    live.record_visit(child, "2026-12-06", attended=False, path=path)
    result = reporting.clinical_activity_report("2026-12-01", "2026-12-31", path=path)
    assert result["visits"] == {"total": 2, "attended": 1, "not_attended": 1}
    assert result["privacy"] == "aggregate_only_no_identifiers"
    assert "child_id" not in result
    assert "REPORT-1" not in str(result)
    assert result["active_child_records_current"] == 1


def test_quality_safeguarding_report_and_period_validation(store):
    path = store
    result = reporting.quality_safeguarding_report("2026-12-01", "2026-12-31", path=path)
    assert result["quality_audits_by_status"] == {}
    assert result["safeguarding_cases_by_status"] == {}
    with pytest.raises(ValueError, match="cannot be earlier"):
        reporting.clinical_activity_report("2026-12-31", "2026-12-01", path=path)
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        reporting.clinical_activity_report("bad", "2026-12-31", path=path)
