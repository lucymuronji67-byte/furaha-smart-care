import pytest
from app import live, data_governance as gov


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "governance.sqlite3"
    live.init_db(path)
    gov.init_db(path)
    return path


def test_retention_policy_and_access_review_are_audited(store):
    path = store
    policy = gov.upsert_retention_policy("therapy_notes", 2555, "approved schedule",
                                         "records lead", "admin", path=path)
    assert policy > 0
    assert gov.list_retention_policies(path=path)[0]["retention_days"] == 2555
    review = gov.record_access_review("reviewer", "staff permissions",
                                      "2026-12-06", "Two accounts reviewed",
                                      True, path=path)
    assert review > 0
    assert any(x["action"] == "governance.access_review.record"
               for x in live.recent_audit(path=path))


def test_request_lifecycle_and_terminal_protection(store):
    path = store
    request_id = gov.create_data_request("access", "subject-token-1",
        "2026-12-01", "privacy-lead", "admin", "2026-12-20", path=path)
    assert gov.update_data_request(request_id, "in_review", "privacy-lead", path=path)
    assert gov.update_data_request(request_id, "fulfilled", "privacy-lead",
                                   "Response recorded", path=path)
    with pytest.raises(ValueError, match="cannot be reopened"):
        gov.update_data_request(request_id, "in_review", "admin", path=path)


def test_disposition_requires_explicit_approval_and_never_deletes(store):
    path = store
    item = gov.propose_disposition("assessment", "record-42", "review_for_deletion",
                                   "Retention review due", "records-lead", path=path)
    assert gov.governance_summary(path=path)["proposed_dispositions"] == 1
    assert gov.decide_disposition(item, "approved", "privacy-officer", path=path)
    assert gov.governance_summary(path=path)["approved_dispositions"] == 1
    with pytest.raises(ValueError, match="only proposed"):
        gov.decide_disposition(item, "rejected", "admin", path=path)


def test_governance_validation(store):
    with pytest.raises(ValueError, match="retention_days"):
        gov.upsert_retention_policy("notes", 0, "basis", "owner", "admin", path=store)
    with pytest.raises(ValueError, match="unsupported request_type"):
        gov.create_data_request("erase_all", "subject", "2026-12-01",
                                 "owner", "admin", path=store)



def test_overdue_requests_excludes_future_and_terminal_requests(store):
    path = store
    overdue = gov.create_data_request(
        "access", "subject-overdue", "2026-11-01", "privacy-lead", "admin",
        "2026-11-10", path=path)
    future = gov.create_data_request(
        "export", "subject-future", "2026-12-01", "privacy-lead", "admin",
        "2026-12-20", path=path)
    terminal = gov.create_data_request(
        "correction", "subject-closed", "2026-11-01", "privacy-lead", "admin",
        "2026-11-10", path=path)
    assert gov.update_data_request(terminal, "fulfilled", "privacy-lead", path=path)

    rows = gov.overdue_data_requests("2026-12-06", path=path)
    assert [row["id"] for row in rows] == [overdue]
    assert rows[0]["status"] == "received"
    assert rows[0]["due_on"] == "2026-11-10"
    assert future not in [row["id"] for row in rows]


def test_overdue_requests_validates_cutoff_date(store):
    with pytest.raises(ValueError, match="as_of"):
        gov.overdue_data_requests("not-a-date", path=store)
