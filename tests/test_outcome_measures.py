"""Tests for versioned outcome measure definitions and scored snapshots."""
import pytest

from app import live
from app import outcome_measures as measures


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "outcomes.sqlite3"
    live.init_db(path)
    measures.init_db(path)
    child = live.register_child(display_ref="OM-1", path=path)
    return path, child


def definition(path, method="sum", missing="complete"):
    return measures.create_definition(
        "functional_grasp", 1, "Functional grasp checklist", "fine_motor",
        [
            {"code": "pick_up", "label": "Picks up object", "minimum": 0, "maximum": 2},
            {"code": "release", "label": "Releases object", "minimum": 0, "maximum": 2,
             "reverse": True},
        ],
        "therapist-a", scoring_method=method, missing_policy=missing, path=path,
    )


def test_definition_is_versioned_and_audited(store):
    path, _ = store
    definition_id = definition(path)
    saved = measures.get_definition(definition_id, path=path)
    assert saved["measure_key"] == "functional_grasp"
    assert saved["version"] == 1
    assert saved["maximum_score"] == 4
    assert any(row["action"] == "outcome_measure.definition.create"
               for row in live.recent_audit(path=path))


def test_definition_rejects_duplicate_items_invalid_ranges_and_versions(store):
    path, _ = store
    with pytest.raises(ValueError, match="duplicate"):
        measures.create_definition(
            "bad", 1, "Bad", "motor",
            [{"code": "x", "label": "X"}, {"code": "x", "label": "X"}],
            "therapist", path=path,
        )
    with pytest.raises(ValueError, match="greater"):
        measures.create_definition(
            "bad", 1, "Bad", "motor",
            [{"code": "x", "label": "X", "minimum": 2, "maximum": 2}],
            "therapist", path=path,
        )
    with pytest.raises(ValueError, match="positive"):
        measures.create_definition(
            "bad", 0, "Bad", "motor", [{"code": "x", "label": "X"}],
            "therapist", path=path,
        )


def test_administration_applies_reverse_scoring_and_preserves_raw_responses(store):
    path, child = store
    definition_id = definition(path)
    admin_id = measures.administer(
        definition_id, child, "2026-12-06", "therapist-a",
        {"pick_up": 2, "release": 0}, "Observed during play", path=path,
    )
    result = measures.get_administration(admin_id, path=path)
    assert result["score"] == 4
    assert result["responses"] == {"pick_up": 2, "release": 0}
    assert result["measure_version"] == 1
    assert result["completion"] == 1


def test_mean_scoring_and_available_missing_policy(store):
    path, child = store
    definition_id = definition(path, method="mean", missing="available")
    admin_id = measures.administer(
        definition_id, child, "2026-12-06", "therapist-a",
        {"pick_up": 2}, path=path,
    )
    result = measures.get_administration(admin_id, path=path)
    assert result["score"] == 2
    assert result["completion"] == 0.5
    assert result["answered_count"] == 1


def test_complete_policy_rejects_missing_and_invalid_responses(store):
    path, child = store
    definition_id = definition(path)
    with pytest.raises(ValueError, match="all items"):
        measures.administer(definition_id, child, "2026-12-06", "therapist",
                            {"pick_up": 1}, path=path)
    with pytest.raises(ValueError, match="between"):
        measures.administer(definition_id, child, "2026-12-06", "therapist",
                            {"pick_up": 3, "release": 1}, path=path)
    with pytest.raises(ValueError, match="unknown"):
        measures.administer(definition_id, child, "2026-12-06", "therapist",
                            {"pick_up": 1, "release": 1, "other": 1}, path=path)


def test_history_is_append_only_and_filters_by_measure(store):
    path, child = store
    definition_id = definition(path)
    measures.administer(definition_id, child, "2026-10-01", "therapist",
                        {"pick_up": 0, "release": 2}, path=path)
    measures.administer(definition_id, child, "2026-11-01", "therapist",
                        {"pick_up": 2, "release": 0}, path=path)
    history = measures.administration_history(child, "functional_grasp", path=path)
    assert [item["score"] for item in history] == [0, 4]
    assert len(measures.administration_history(child, "missing", path=path)) == 0


def test_unknown_child_and_non_finite_responses_are_rejected(store):
    path, _ = store
    definition_id = definition(path)
    with pytest.raises(ValueError, match="does not exist"):
        measures.administer(definition_id, "missing", "2026-12-06",
                            "therapist", {"pick_up": 1, "release": 1}, path=path)
    with pytest.raises(ValueError, match="finite"):
        measures.administer(definition_id, live.register_child(display_ref="OM-2", path=path),
                            "2026-12-06", "therapist",
                            {"pick_up": float("nan"), "release": 1}, path=path)
