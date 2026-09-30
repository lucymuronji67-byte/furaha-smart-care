"""Tests for the documentation tab, the data/training tab, and tuning."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import jobs  # noqa: E402
from otsupport import schema  # noqa: E402


# The signed-in `client` fixture lives in conftest.py - once an account
# exists every page requires a session.


# ---------------------------------------------------------------------------
# Documentation
# ---------------------------------------------------------------------------

def test_docs_index_is_not_shadowed_by_swagger(client):
    """FastAPI serves Swagger at /docs by default; ours must win."""
    response = client.get("/docs")
    assert response.status_code == 200
    assert "swagger-ui" not in response.text.lower()
    assert "Data dictionary" in response.text


def test_openapi_ui_still_reachable(client):
    assert client.get("/api-docs").status_code == 200


@pytest.mark.parametrize("slug", [
    "01-how-predictions-work", "02-methodology", "03-new-dataset", "04-glossary",
])
def test_doc_pages_render(client, slug):
    response = client.get(f"/docs/{slug}")
    assert response.status_code == 200
    assert "<h2>" in response.text or "<p>" in response.text


def test_unknown_doc_page_404(client):
    assert client.get("/docs/does-not-exist").status_code == 404


def test_doc_path_traversal_is_refused(client):
    assert client.get("/docs/..%2f..%2fREADME").status_code in {404, 400}


def test_data_dictionary_covers_every_canonical_column(client):
    from app.main import data_dictionary
    documented = {row["column"] for row in data_dictionary()}
    for column in schema.all_performance_columns() + schema.all_adl_columns():
        assert column in documented


def test_data_dictionary_reports_milestone_norms(client):
    from app.main import data_dictionary
    rows = {r["column"]: r["note"] for r in data_dictionary()}
    assert "typical by 8 months" in rows[schema.perf_col("gross_motor", "sitting")]
    # Sensory channels are not milestones and must not claim an age.
    assert rows[schema.perf_col("sensory", "tactile")] == "age-independent"


# ---------------------------------------------------------------------------
# Data & training tab
# ---------------------------------------------------------------------------

def test_data_tab_renders(client):
    response = client.get("/data")
    assert response.status_code == 200
    assert "Upload a dataset" in response.text


def test_mapping_suggestions_for_unknown_file_404(client):
    response = client.post("/data/suggest", data={"filename": "nope.csv"})
    assert response.status_code == 404


def test_unknown_job_returns_error(client):
    assert "error" in client.get("/jobs/deadbeef").json()


# ---------------------------------------------------------------------------
# Job registry
# ---------------------------------------------------------------------------

def test_job_runs_and_records_result():
    registry = jobs.JobRegistry()
    job = registry.create("test", "unit test job")
    registry.run(job, lambda j: (j.log("working"), {"ok": True})[1])
    for _ in range(50):
        if not job.is_active:
            break
        time.sleep(0.05)
    assert job.status == "done"
    assert job.result == {"ok": True}
    assert any("working" in line for line in job.lines)


def test_job_captures_failure():
    registry = jobs.JobRegistry()
    job = registry.create("test", "failing job")

    def _boom(_):
        raise ValueError("deliberate")

    registry.run(job, _boom)
    for _ in range(50):
        if not job.is_active:
            break
        time.sleep(0.05)
    assert job.status == "failed"
    assert "deliberate" in job.error


def test_registry_is_bounded():
    registry = jobs.JobRegistry()
    for i in range(jobs.MAX_JOBS + 10):
        registry.create("test", f"job {i}")
    assert len(registry._jobs) <= jobs.MAX_JOBS


# ---------------------------------------------------------------------------
# Milestone features and tuning
# ---------------------------------------------------------------------------

def test_milestone_features_scale_with_age():
    """The whole point: the same severity must count for more in an older child."""
    from otsupport import features

    frame = pd.DataFrame({
        "child.age_months": [4.0, 48.0],
        schema.perf_col("gross_motor", "walking"): [1.0, 1.0],
    })
    out = features.add_milestone_features(frame)
    assert out["delay.walking"].iloc[1] > out["delay.walking"].iloc[0]


def test_milestone_features_absent_without_age():
    from otsupport import features

    frame = pd.DataFrame({schema.perf_col("gross_motor", "walking"): [1.0]})
    out = features.add_milestone_features(frame)
    assert "delay.walking" not in out.columns


def test_sensory_items_get_no_delay_feature():
    """Sensory processing is not a milestone; an age-referenced version is meaningless."""
    from otsupport import features

    frame = pd.DataFrame({
        "child.age_months": [24.0],
        schema.perf_col("sensory", "tactile"): [1.0],
    })
    out = features.add_milestone_features(frame)
    assert "delay.tactile" not in out.columns


def test_tuning_spaces_are_well_formed():
    from otsupport import tuning

    for name, (estimator, grid) in tuning.classifier_spaces().items():
        assert grid, f"{name} has an empty grid"
        for key in grid:
            assert key.startswith("model__"), f"{name}: {key} must target the pipeline step"
