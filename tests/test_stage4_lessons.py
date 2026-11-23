"""Exercise the saved-artifact teaching flow with genuine small synthetic fits."""

import json
from pathlib import Path
import socket

import numpy as np
import pytest

from notebooks.lessons import stage4
from notebooks.teaching import TeachingSession
from stockrank import data


def _forbidden(*args, **kwargs):
    pytest.fail("Stage4 teaching must remain offline and must not secretly repeat fitting")


@pytest.fixture(scope="module")
def completed_lessons(tmp_path_factory):
    root = tmp_path_factory.mktemp("stage4-lessons") / "stage4_work"
    results = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", _forbidden)
        patch.setattr(socket, "create_connection", _forbidden)
        patch.setattr(data, "download_history", _forbidden)
        patch.setattr(data.yf, "download", _forbidden)
        for step in stage4.STEPS:
            result = stage4.run_step(step, work_dir=root)
            json.dumps(result, allow_nan=False)
            assert result["synthetic"] is True and result["holdout_accessed"] is False
            results[step] = result
    return root, results


def test_actual_validation_and_final_fitting_are_not_invented(completed_lessons):
    _, results = completed_lessons
    assert results["synthetic_inputs"]["total_rows"] == 1750
    assert results["synthetic_inputs"]["weeks"] == 35
    assert results["development_search"]["fits_executed"] == 192
    assert results["development_search"]["trial_status_counts"]["completed"] == 192
    assert results["final_refit"]["fits_executed"] == 6
    assert results["final_refit"]["recorded_fits"] == 6
    for row in results["final_refit"]["rows"]:
        assert row["n_train"] == 1648
        if row["model"] == "ridge":
            assert row["alpha"] == pytest.approx(1648 * row["lambda_normalized"])


def test_repeated_training_cells_verify_saved_artifacts_without_refitting(completed_lessons, monkeypatch):
    root, _ = completed_lessons
    monkeypatch.setattr(stage4, "run_validation", _forbidden)
    monkeypatch.setattr(stage4, "fit_final_models", _forbidden)
    monkeypatch.setattr(stage4, "prepare_folds", _forbidden)
    monkeypatch.setattr(stage4, "predict_panel", _forbidden)
    for step in ("synthetic_inputs", "development_search", "final_refit", "frozen_predictions"):
        result = stage4.run_step(step, work_dir=root)
        assert result["reused"] is True
        assert result["fits_executed"] == 0


def test_membership_and_baselines_keep_decision_information_separate(completed_lessons):
    _, results = completed_lessons
    membership = {row["row_id"]: row for row in results["final_membership"]["rows"]}
    assert membership["SYN000|2019-12-27"]["split"] == "train"
    assert membership["SYN000|2019-12-27"]["V1_split"] == "excluded"
    assert membership["SYN000|2023-12-22"]["split"] == "excluded"
    assert membership["SYN000|2020-01-03"]["label_available"] is False
    baseline = results["baselines"]
    assert baseline["changed_labels_preserve_scores"] is True
    assert baseline["small_scores_finite"] is True
    assert baseline["small_cross_section"]["rank_status"] == "below_minimum_stocks"
    metrics = {row["method"]: row for row in baseline["metrics"]}
    assert metrics["B0"]["rank_ic"] is None
    assert metrics["B0"]["rank_status"] == "constant_prediction"
    assert metrics["B1"]["rank_ic"] == pytest.approx(metrics["10 * B1 (counterexample)"]["rank_ic"])
    assert metrics["B1"]["mse"] != metrics["10 * B1 (counterexample)"]["mse"]


def test_restore_uses_genuine_pre_save_reference_and_rejects_invalid_inputs(completed_lessons):
    root, results = completed_lessons
    assert len(results["prediction_contract"]["rejected"]) == 4
    fresh = results["fresh_process"]
    assert fresh["fit_methods_forbidden_in_child"] is True
    assert {row["specification"] for row in fresh["rows"]} == set(stage4.SPECIFICATIONS)
    assert len(fresh["points"]) == 6 * 8
    for point in fresh["points"]:
        np.testing.assert_allclose(point["before_save"], point["fresh_process"], atol=1e-12, rtol=1e-10)
    assert results["tamper_detection"]["original_unchanged"] is True
    assert "SHA-256" in results["tamper_detection"]["rejection"]["message"]
    assert "version" in results["version_boundary"]["rejection"]["message"].lower()
    assert not list(root.glob("tamper-example-*"))
    assert not list(root.glob("version-example-*"))
    for relative in results["provenance"]["artifact_paths"]:
        path = (root.parent / relative).resolve()
        assert path.is_dir() and path.is_relative_to(root)
    # Exercise the notebook's actual export-registration contract, not just paths.
    lab = TeachingSession(Path(__file__).resolve().parents[1], "stage4")
    lab.run_dir, lab.ready = root.parent, True
    for relative in results["provenance"]["artifact_paths"]:
        lab.include_artifact_tree(lab.run_dir / relative)
    assert root / "prediction_probe/manifest.json" in lab.files
    assert root / "prediction_probe/comparison.json" in lab.files


def test_frozen_prediction_package_keeps_eight_specifications_and_missing_labels(completed_lessons):
    _, results = completed_lessons
    record = results["frozen_predictions"]
    assert record["panel_rows"] == 1750 and record["prediction_rows"] == 14000
    assert record["models_fitted"] is record["metrics_computed"] is False
    assert len(record["rows"]) == 8
    for row in record["rows"]:
        assert row["rows"] == 1750 and row["finite_predictions"] == 1749
        assert row["ineligible_rows"] == 1
        assert row["unlabeled_rows_with_prediction"] == 51
        assert row["identical_row_order"] is True


def test_unknown_and_out_of_order_steps_fail_before_fitting(tmp_path, monkeypatch):
    monkeypatch.setattr(stage4, "run_validation", _forbidden)
    monkeypatch.setattr(stage4, "fit_final_models", _forbidden)
    with pytest.raises(ValueError, match="Unknown"):
        stage4.run_step("read_holdout", work_dir=tmp_path)
    with pytest.raises(ValueError, match="synthetic_inputs"):
        stage4.run_step("development_search", work_dir=tmp_path)
    with pytest.raises(ValueError, match="development_search"):
        stage4.run_step("final_refit", work_dir=tmp_path)


def test_notebook_is_clean_and_exposes_each_ordered_step_once():
    repository = Path(__file__).resolve().parents[1]
    notebook = json.loads((repository / "notebooks/04_final_fit_persistence.ipynb").read_text(encoding="utf-8"))
    codes = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, "stage4-notebook-cell", "exec")
            assert cell["outputs"] == [] and cell["execution_count"] is None
            codes.append(source)
    combined = "\n".join(codes)
    locations = []
    for step in stage4.STEPS:
        call = f'lab.run("stage4", "{step}")'
        assert combined.count(call) == 1
        locations.append(combined.index(call))
    assert locations == sorted(locations)
    assert "lab.include_artifact_tree(lab.run_dir / relative)" in combined
