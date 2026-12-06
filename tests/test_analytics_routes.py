"""Authenticated HTTP tests for aggregate analytics endpoints."""
from __future__ import annotations

import csv
import io

from app import auth, live


def test_analytics_report_requires_signed_in_user(anonymous_client, test_admin):
    response = anonymous_client.get(
        "/api/analytics/reports/clinical_activity",
        params={"start_on": "2026-12-01", "end_on": "2026-12-31"},
    )
    assert response.status_code == 401


def test_signed_in_admin_can_read_aggregate_quality_report(client):
    response = client.get("/api/analytics/quality")
    assert response.status_code == 200
    assert response.json()["privacy"] == "aggregate_counts_only"
    assert "child_id" not in response.text


def test_signed_in_admin_can_download_audited_csv(client):
    response = client.get(
        "/api/analytics/exports/clinical_activity",
        params={"start_on": "2026-12-01", "end_on": "2026-12-31"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert "attachment;" in response.headers["content-disposition"]
    assert response.headers["x-content-sha256"]
    rows = list(csv.reader(io.StringIO(response.text)))
    assert rows[0] == ["metric", "value"]


def test_export_history_endpoint_is_authenticated(client):
    response = client.get("/api/analytics/exports", params={"limit": 10})
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == len(payload["items"])
    assert all("sha256" in item for item in payload["items"])


def test_report_endpoint_rejects_invalid_period(client):
    response = client.get(
        "/api/analytics/reports/clinical_activity",
        params={"start_on": "2026-12-31", "end_on": "2026-12-01"},
    )
    assert response.status_code == 422


def test_admin_can_download_pdf_report(client):
    response = client.get(
        "/api/analytics/exports/clinical_activity/pdf",
        params={"start_on": "2026-12-01", "end_on": "2026-12-31"},
    )
    assert response.status_code == 200
    assert response.content.startswith(b"%PDF")
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["x-content-sha256"]


def test_admin_can_create_and_run_scheduled_report(client):
    created = client.post(
        "/api/analytics/schedules",
        json={"report_key": "clinical_activity", "cadence": "weekly"},
    )
    assert created.status_code == 200
    assert created.json()["cadence"] == "weekly"
    listed = client.get("/api/analytics/schedules")
    assert listed.status_code == 200
    assert any(item["id"] == created.json()["id"] for item in listed.json()["items"])


def test_cron_endpoint_rejects_requests_without_configured_secret(client, monkeypatch):
    monkeypatch.delenv("CRON_SECRET", raising=False)
    response = client.get("/api/cron/analytics")
    assert response.status_code == 503


def test_cron_endpoint_rejects_invalid_bearer_secret(client, monkeypatch):
    monkeypatch.setenv("CRON_SECRET", "test-secret")
    response = client.get(
        "/api/cron/analytics",
        headers={"Authorization": "Bearer wrong-secret"},
    )
    assert response.status_code == 401
