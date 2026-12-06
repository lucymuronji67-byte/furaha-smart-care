"""Tests for classification metrics, chart rendering, and chart drafts."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import charts, db, main  # noqa: E402
from otsupport import models  # noqa: E402


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------

def test_metrics_on_a_perfect_classifier():
    y = [0, 0, 1, 1]
    proba = [0.01, 0.02, 0.98, 0.99]
    m = models.classification_metrics(y, proba, 0.5)
    assert m["precision"] == 1.0 and m["recall"] == 1.0 and m["f1"] == 1.0
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 0, 0, 2)


def test_metrics_on_a_useless_classifier():
    y = [0, 0, 1, 1]
    proba = [0.9, 0.9, 0.1, 0.1]        # exactly backwards
    m = models.classification_metrics(y, proba, 0.5)
    assert m["recall"] == 0.0
    assert m["f1"] == 0.0
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (0, 2, 2, 0)


def test_f1_is_the_harmonic_mean():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    proba = rng.random(200)
    m = models.classification_metrics(y, proba, 0.5)
    p, r = m["precision"], m["recall"]
    expected = 2 * p * r / (p + r) if (p + r) else 0.0
    assert m["f1"] == pytest.approx(expected, abs=1e-3)


def test_confusion_counts_sum_to_n():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 150)
    proba = rng.random(150)
    m = models.classification_metrics(y, proba, 0.4)
    assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == 150 == m["n"]


def test_threshold_moves_precision_and_recall_in_opposite_directions():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    proba = np.clip(y * 0.4 + rng.random(400) * 0.6, 0, 1)
    low = models.classification_metrics(y, proba, 0.2)
    high = models.classification_metrics(y, proba, 0.8)
    assert low["recall"] >= high["recall"]
    assert high["precision"] >= low["precision"]


def test_curve_data_shape_and_sweep_counts():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    proba = np.clip(y * 0.5 + rng.random(300) * 0.5, 0, 1)
    curves = models.curve_data(y, proba)
    assert curves["roc"] and curves["pr"]
    assert all({"x", "y"} <= set(p) for p in curves["roc"])
    for row in curves["sweep"]:
        # The UI moves the operating point using these counts.
        assert {"tp", "fp", "fn", "tn", "precision", "recall", "f1"} <= set(row)
        assert row["tp"] + row["fp"] + row["fn"] + row["tn"] == 300
    assert 0.05 <= curves["best_f1_threshold"] <= 0.95
    assert curves["prevalence"] == pytest.approx(float(np.mean(y)), abs=1e-3)


def test_curves_are_thinned_for_plotting():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 2000)
    proba = rng.random(2000)
    curves = models.curve_data(y, proba)
    assert len(curves["roc"]) <= 130


# ---------------------------------------------------------------------------
# Chart rendering
# ---------------------------------------------------------------------------

def test_bar_chart_renders_valid_svg():
    svg = charts.bar_chart(["a", "b", "c"], [3.0, 7.0, 1.0], y_title="count")
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert svg.count("<rect") == 3
    assert charts.SERIES[0] in svg


def test_every_bar_has_a_hover_title():
    svg = charts.bar_chart(["a", "b"], [1.0, 2.0])
    assert svg.count("<title>") == 2


def test_histogram_bin_labels_are_distinguishable():
    """Adjacent edges printing as the same number makes the tooltip useless."""
    svg = charts.histogram([i / 100 for i in range(101)], bins=14)
    titles = re.findall(r"<title>([^<]*)</title>", svg)
    for title in titles:
        lo, rest = title.split(" to ")
        hi = rest.split(":")[0]
        assert lo != hi, f"bin edges collapsed: {title}"


def test_histogram_handles_empty_and_constant_input():
    assert "No numeric values" in charts.histogram([])
    svg = charts.histogram([5.0] * 20, bins=6)
    assert svg.startswith("<svg")


def test_line_chart_draws_reference_lines():
    series = [{"label": "Model", "points": [{"x": 0, "y": 0}, {"x": 1, "y": 1}]}]
    assert "stroke-dasharray" in charts.line_chart(series, reference="diagonal")
    assert "stroke-dasharray" in charts.line_chart(series, reference="y=0.5")


def test_multi_series_line_is_direct_labelled():
    """Identity must never be colour-alone."""
    series = [
        {"label": "Precision", "points": [{"x": 0, "y": 0.5}, {"x": 1, "y": 0.9}]},
        {"label": "Recall", "points": [{"x": 0, "y": 0.9}, {"x": 1, "y": 0.4}]},
    ]
    svg = charts.line_chart(series)
    assert "Precision" in svg and "Recall" in svg
    assert charts.SERIES[0] in svg and charts.SERIES[1] in svg


def test_confusion_matrix_labels_every_count():
    svg = charts.confusion_matrix(tp=10, fp=3, fn=4, tn=20)
    for count in ("10", "3", "4", "20"):
        assert f">{count}</text>" in svg


def test_scatter_caps_colour_at_three_groups():
    points = [{"x": float(i), "y": float(i), "group": f"g{i % 5}"} for i in range(50)]
    svg = charts.scatter_chart(points, groups=["g0", "g1", "g2"])
    used = {c for c in charts.SERIES if c in svg}
    assert len(used) <= 3


def test_svg_escapes_hostile_labels():
    svg = charts.bar_chart(['<script>alert(1)</script>'], [1.0])
    assert "<script>" not in svg
    assert "&lt;script&gt;" in svg


def test_legend_renders_every_series():
    html = charts.legend([("Precision", "#2a78d6"), ("Recall", "#eb6834")])
    assert html.count("legend-item") == 2


# ---------------------------------------------------------------------------
# Chart drafts
# ---------------------------------------------------------------------------

@pytest.fixture()
def store(tmp_path) -> Path:
    path = tmp_path / "monitoring.sqlite3"
    db.init_db(path)
    return path


def test_draft_roundtrip_preserves_spec(store):
    spec = {"form": "scatter", "x": "child.age_months",
            "y": "summary.overall_severity", "bins": 14}
    draft_id = db.save_draft("Severity by age", spec, "for review", path=store)
    drafts = db.list_drafts(path=store)
    assert len(drafts) == 1
    assert drafts[0]["id"] == draft_id
    assert drafts[0]["spec"] == spec
    assert drafts[0]["note"] == "for review"


def test_drafts_store_definitions_not_images(store):
    """A saved draft must re-render against current data, not freeze a picture."""
    db.save_draft("t", {"form": "bar", "x": "dx.adhd"}, path=store)
    row = db.list_drafts(path=store)[0]
    assert "svg" not in row
    assert row["spec"]["form"] == "bar"


def test_delete_draft(store):
    draft_id = db.save_draft("t", {"form": "bar", "x": "a"}, path=store)
    db.delete_draft(draft_id, path=store)
    assert db.list_drafts(path=store) == []


def test_corrupt_draft_spec_does_not_crash_listing(store):
    with db.connect(store) as conn:
        conn.execute(
            "INSERT INTO chart_draft (title, spec, note, created_at) VALUES (?,?,?,?)",
            ("bad", "{not json", "", "2026-01-01T00:00:00"))
    assert db.list_drafts(path=store)[0]["spec"] == {}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

# The signed-in `client` fixture lives in conftest.py - once an account
# exists every page requires a session.


def test_performance_page_for_binary_target(client):
    response = client.get("/models/referral/performance")
    assert response.status_code == 200
    for probe in ("F1 score", "ROC curve", "Confusion matrix", "out-of-fold"):
        assert probe in response.text


def test_performance_page_refuses_to_fake_f1_for_non_binary(client):
    """A survival model has no confusion matrix; inventing one would be worse."""
    response = client.get("/models/disengagement/performance")
    assert response.status_code == 200
    assert "Not a binary classifier" in response.text
    assert "Confusion matrix" not in response.text


def test_threshold_parameter_changes_the_operating_point(client):
    low = client.get("/models/referral/performance?threshold=0.2").text
    high = client.get("/models/referral/performance?threshold=0.8").text
    assert low != high


def test_performance_page_unknown_model(client):
    assert client.get("/models/nope/performance").status_code == 404


@pytest.mark.parametrize("query", [
    "form=bar&x=dx.cerebral_palsy&agg=count",
    "form=histogram&x=summary.overall_severity",
    "form=scatter&x=child.age_months&y=summary.overall_severity",
    "form=line&x=dx.adhd&agg=count",
])
def test_explore_renders_each_form(client, query, monkeypatch):
    # The test client starts without the private clinic dataset. Supply a small,
    # synthetic frame so this test exercises chart rendering, not empty-state UI.
    monkeypatch.setattr(main.state, "analysis", pd.DataFrame([
        {"child.age_months": 12, "dx.cerebral_palsy": True, "dx.adhd": False,
         "perf.gross_motor.sitting": 0.2, "perf.fine_motor.grasp": 0.4,
         "perf.sensory.auditory": 0.6},
        {"child.age_months": 24, "dx.cerebral_palsy": False, "dx.adhd": True,
         "perf.gross_motor.sitting": 0.5, "perf.fine_motor.grasp": 0.7,
         "perf.sensory.auditory": 0.3},
        {"child.age_months": 36, "dx.cerebral_palsy": True, "dx.adhd": False,
         "perf.gross_motor.sitting": 0.8, "perf.fine_motor.grasp": 0.2,
         "perf.sensory.auditory": 0.9},
    ]))
    response = client.get(f"/explore?{query}")
    assert response.status_code == 200
    assert "<svg" in response.text


def test_explore_handles_a_bad_field_without_500(client):
    response = client.get("/explore?form=scatter&x=not.a.column&y=also.missing")
    assert response.status_code == 200


def test_drafts_page_renders(client):
    assert client.get("/drafts").status_code == 200
