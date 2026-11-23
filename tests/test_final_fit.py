"""Final fitting from genuine synthetic development searches, with portable replay."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from stockrank import final_fit, validation
from stockrank.calendar import weekly_windows
from stockrank.cli import main
from stockrank.data import _json, sha256_file
from stockrank.features import FEATURES, FEATURE_GROUPS
from stockrank.folds import prepare_folds
from stockrank.panel import SOURCE_MANIFEST_NAME
from stockrank.preprocessing import FoldPreprocessor
from stockrank.prediction import predict_panel, verify_predictions
from stockrank.splits import load_panel
from test_validation import folded_inputs


@pytest.fixture(scope="module")
def completed_validation(folded_inputs, tmp_path_factory):
    """Run the full registered search; one losing candidate genuinely fails."""
    root = tmp_path_factory.mktemp("final-fit-real-synthetic-search")
    source = root / "panel"
    source.mkdir()
    panel = load_panel(folded_inputs / "panel.csv").drop(columns="row_id")
    template = panel.loc[panel.signal_session.eq(panel.signal_session.iloc[0])].copy()
    boundaries = weekly_windows("2019-12-27", "2023-12-23")
    boundaries = boundaries.loc[boundaries.signal_session.isin(pd.to_datetime(["2019-12-27", "2023-12-22"]))]
    pieces = [panel]
    for window in boundaries.to_dict("records"):
        rows = template.copy()
        for name, value in window.items():
            rows[name] = value
        rows["feature_time_max"] = rows.signal_time
        rows["label_maturity_time"] = rows.exit_time
        rows["label_available_time"] = rows.exit_time
        if window["exit_session"].year == 2024:
            rows["label"] = np.nan
            rows["label_available"] = rows["supervised_eligible"] = False
            rows["label_available_time"] = pd.NaT
            rows["label_reason"] = "exit_outside_development"
        pieces.append(rows)
    panel = pd.concat(pieces, ignore_index=True)
    panel.to_csv(source / "panel.csv", index=False, float_format="%.17g")
    # A bound, portable source record travels through folds, final fit and prediction.
    _json(source / SOURCE_MANIFEST_NAME, {
        "schema_version": 1, "purpose": "development", "run_id": "synthetic-boundary-fixture",
        "request": {"start": "2015-01-01", "end": "2024-01-01"},
        "synthetic": True, "generator": "test_final_fit.completed_validation",
    })
    digest = sha256_file(source / SOURCE_MANIFEST_NAME)
    _json(source / "manifest.json", {
        "schema_version": 1, "purpose": "development_panel", "synthetic": True,
        "source_snapshot": "synthetic-boundary-fixture", "source_manifest_sha256": digest,
        "feature_groups": FEATURE_GROUPS, "audit": {"status": "checks_passed", "rows": len(panel)},
        "files": {"panel.csv": sha256_file(source / "panel.csv"), SOURCE_MANIFEST_NAME: digest},
    })
    folds = prepare_folds(source, root / "folds")
    real_fit = validation.fit_model

    def fit_with_one_failed_candidate(model, parameters, x, y):
        if model == "ridge" and parameters["lambda_normalized"] == 1e-6:
            raise RuntimeError("Synthetic resource failure for the first registered candidate")
        return real_fit(model, parameters, x, y)

    with patch.object(validation, "fit_model", fit_with_one_failed_candidate):
        output = validation.run_validation(folds, root / "validation")
    assert validation.verify_selection(output)["status"] == "completed"
    manifest = validation.verify_validation(output)
    assert manifest["trial_status_counts"]["failed"] == 12
    assert manifest["trial_status_counts"]["completed"] == 180
    return output


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr("stockrank.data.yf.download", lambda *a, **k: pytest.fail("Final fitting must stay offline"))


@pytest.fixture(scope="module")
def fitted_artifact(completed_validation, tmp_path_factory):
    return final_fit.fit_final_models(completed_validation, tmp_path_factory.mktemp("portable-final-models"))


@pytest.fixture
def final_package(fitted_artifact, tmp_path):
    target = tmp_path / "final-package"
    shutil.copytree(fitted_artifact, target)
    return target


def _rewrite_top_hashes(root):
    path = root / "manifest.json"
    path.chmod(0o644)
    manifest = json.loads(path.read_text())
    manifest["files"] = {p.relative_to(root).as_posix(): sha256_file(p)
                         for p in root.rglob("*") if p.is_file() and p != path}
    _json(path, manifest)


def test_unique_mature_rows_and_three_shared_processors(completed_validation, tmp_path, monkeypatch):
    actual_fits, processor_rows = [], []
    real_fit, real_processor = final_fit.fit_model, FoldPreprocessor.fit

    def model_spy(model, parameters, x, y):
        actual_fits.append((model, parameters.copy(), len(x), list(x.columns)))
        return real_fit(model, parameters, x, y)

    def processor_spy(cls, frame, names):
        processor_rows.append((names, frame.row_id.tolist()))
        return real_processor(frame, names)

    monkeypatch.setattr(final_fit, "fit_model", model_spy)
    monkeypatch.setattr(FoldPreprocessor, "fit", classmethod(processor_spy))
    monkeypatch.setattr(validation, "fit_model", lambda *a, **k: pytest.fail("Cannot rerun the search"))

    def callback(record):
        record["status"] = "tampered"
        record["parameters"].clear()

    output = final_fit.fit_final_models(completed_validation, tmp_path / "final", progress=callback)
    manifest = final_fit.verify_final_models(output)
    assert manifest["status"] == "completed" and manifest["final_models_fitted"] is True
    assert manifest["models_fitted"] == manifest["fit_status_counts"]["completed"] == 6
    assert manifest["synthetic"] is True and manifest["holdout_accessed"] is False
    assert len(actual_fits) == 6 and len(processor_rows) == 3
    assert processor_rows[0][1] == processor_rows[1][1] == processor_rows[2][1]
    panel = load_panel(output / "inputs/panel.csv")
    expected = panel.loc[panel.eligible & panel.label_available
                         & panel.entry_time.ge(pd.Timestamp("2016-01-01", tz="America/New_York"))
                         & panel.exit_time.lt(pd.Timestamp("2024-01-01", tz="America/New_York"))]
    assert processor_rows[0][1] == expected.row_id.tolist()
    assert expected.entry_session.eq(pd.Timestamp("2019-12-30")).sum() == 50
    assert not expected.entry_session.eq(pd.Timestamp("2023-12-26")).any()
    assert expected.row_id.is_unique and expected.entry_session.dt.year.eq(2023).any()
    for record in json.loads((output / "trials.json").read_text()):
        assert record["status"] == "completed"
        if record["model"] == "ridge":
            assert record["effective_params"]["alpha"] == pytest.approx(
                len(expected) * record["parameters"]["lambda_normalized"])
        saved = json.loads((output / "models" / record["specification"] / "preprocessor.json").read_text())
        shared = json.loads((output / "preprocessing" / f"{record['feature_group']}.json").read_text())
        assert saved == shared
    assert manifest["source_panel_csv_sha256"] == sha256_file(completed_validation / "inputs/folds/panel.csv")
    assert all(not p.stat().st_mode & 0o222 for p in output.rglob("*") if p.is_file())
    assert output.stat().st_mode & 0o111
    assert not (output / "inputs/fits").exists()


def test_moved_package_new_process_predicts_without_fit(final_package, tmp_path):
    moved = tmp_path / "moved-without-original-paths"
    shutil.move(final_package, moved)
    script = """
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor
from stockrank.preprocessing import FoldPreprocessor
from stockrank.splits import load_panel, split_final_fit
from stockrank.final_fit import load_final_model, verify_final_models, SPECIFICATIONS

def forbidden(*args, **kwargs):
    raise AssertionError('Restoration attempted to fit')
Ridge.fit = LGBMRegressor.fit = forbidden
FoldPreprocessor.fit = classmethod(forbidden)
root=Path(sys.argv[1])
assert verify_final_models(root)['status'] == 'completed'
train=split_final_fit(load_panel(root/'inputs/panel.csv')).train
for spec in SPECIFICATIONS:
    restored=load_final_model(root,spec)
    raw=train.loc[:,list(restored.feature_names)]
    prediction=restored.predict(raw)
    reference=pd.read_csv(root/'checks'/f'{spec}_roundtrip.csv',converters={'prediction_before':float,'prediction_after':float})
    assert reference.row_id.tolist() == train.row_id.tolist()
    tolerance=1e-12 if spec.startswith('R') else 1e-10
    np.testing.assert_allclose(prediction, reference.prediction_before,rtol=tolerance,atol=tolerance)
print(json.dumps({'models_checked':len(SPECIFICATIONS),'fit_called':False}))
"""
    result = subprocess.run([sys.executable, "-c", script, str(moved)], check=True, capture_output=True, text=True)
    assert json.loads(result.stdout) == {"models_checked": 6, "fit_called": False}


def test_raw_schema_and_predictions_for_missing_labels(final_package):
    model = final_fit.load_final_model(final_package, "R3")
    panel = load_panel(final_package / "inputs/panel.csv")
    raw = panel.loc[panel.eligible & ~panel.label_available, list(FEATURES)]
    assert len(raw) > 0 and np.isfinite(model.predict(raw)).all()
    with pytest.raises(ValueError, match="order"):
        model.predict(raw.loc[:, list(reversed(FEATURES))])
    with pytest.raises(ValueError):
        model.predict(raw.assign(label=0.))
    with pytest.raises(ValueError):
        final_fit.load_final_model(final_package, "B0")


def test_failed_fit_is_retained_but_cannot_load(completed_validation, tmp_path, monkeypatch):
    real, calls = final_fit.fit_model, []

    def fail_one(model, parameters, x, y):
        calls.append(model)
        if len(calls) == 2:
            raise RuntimeError("Deliberate final fit failure")
        return real(model, parameters, x, y)

    monkeypatch.setattr(final_fit, "fit_model", fail_one)
    output = final_fit.fit_final_models(completed_validation, tmp_path / "failed")
    manifest = final_fit.verify_final_models(output)
    assert manifest["status"] == "failed" and not manifest["final_models_fitted"]
    assert manifest["fit_status_counts"]["failed"] == 1 and manifest["fit_status_counts"]["completed"] == 5
    assert len(json.loads((output / "trials.json").read_text())) == 6
    with pytest.raises(ValueError, match="completed"):
        final_fit.load_final_model(output, "R1")


@pytest.mark.parametrize("failure", ["save", "roundtrip"])
def test_persistence_failure_is_not_final_success(completed_validation, tmp_path, monkeypatch, failure):
    if failure == "save":
        original = final_fit.save_model

        def broken(directory, *args, **kwargs):
            if Path(directory).name == "R1":
                raise OSError("Deliberate synthetic save failure")
            return original(directory, *args, **kwargs)
        monkeypatch.setattr(final_fit, "save_model", broken)
    else:
        original = final_fit.load_model

        def broken(directory):
            restored = original(directory)
            if Path(directory).name == "R1":
                return SimpleNamespace(predict=lambda raw: restored.predict(raw) + .001)
            return restored
        monkeypatch.setattr(final_fit, "load_model", broken)
    output = final_fit.fit_final_models(completed_validation, tmp_path / failure)
    manifest = final_fit.verify_final_models(output)
    assert manifest["status"] == "failed" and manifest["models_fitted"] == 6
    assert manifest["fit_status_counts"]["completed"] == 5 and not manifest["final_models_fitted"]


def test_interrupt_preserves_trial_states(completed_validation, tmp_path, monkeypatch):
    original, calls = final_fit.fit_model, []

    def interrupt(model, parameters, x, y):
        calls.append(model)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return original(model, parameters, x, y)
    monkeypatch.setattr(final_fit, "fit_model", interrupt)
    destination = tmp_path / "cancelled"
    with pytest.raises(KeyboardInterrupt):
        final_fit.fit_final_models(completed_validation, destination)
    manifest = final_fit.verify_final_models(next(destination.iterdir()))
    assert manifest["status"] == "cancelled" and manifest["models_fitted"] == 1
    assert manifest["fit_status_counts"] == dict(completed=1, failed=0, cancelled=1, not_run=4, pending=0, running=0)


def test_preprocessing_failure_is_auditable(completed_validation, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("Deliberate preprocessing failure")
    monkeypatch.setattr(FoldPreprocessor, "fit", classmethod(fail))
    destination = tmp_path / "bad-preprocessor"
    with pytest.raises(RuntimeError, match="preprocessing failure"):
        final_fit.fit_final_models(completed_validation, destination)
    manifest = final_fit.verify_final_models(next(destination.iterdir()))
    assert manifest["status"] == "failed" and manifest["models_fitted"] == 0
    assert manifest["fit_status_counts"]["not_run"] == 6


def test_selection_mutation_rejected_before_fit(completed_validation, tmp_path, monkeypatch):
    copied = tmp_path / "altered-selection"
    shutil.copytree(completed_validation, copied)
    path = copied / "selection.json"
    path.chmod(0o644)
    selection = json.loads(path.read_text())
    selection["selected"]["R1"]["mean_rank_ic"] += .1
    _json(path, selection)
    _rewrite_top_hashes(copied)
    monkeypatch.setattr(final_fit, "fit_model", lambda *a, **k: pytest.fail("Invalid selection cannot fit"))
    with pytest.raises(ValueError):
        final_fit.fit_final_models(copied, tmp_path / "should-not-exist")
    assert not (tmp_path / "should-not-exist").exists()


@pytest.mark.parametrize("target", ["membership", "status", "roundtrip", "weight_bytes"])
def test_malformed_artifacts_fail_despite_updated_top_hashes(final_package, target):
    root = final_package
    if target == "membership":
        path = root / "membership.csv"
        path.chmod(0o644)
        frame = pd.read_csv(path)
        frame.loc[0, "split"] = "excluded"
        frame.to_csv(path, index=False)
    elif target == "status":
        path = root / "trials.json"
        path.chmod(0o644)
        records = json.loads(path.read_text())
        records[0]["status"] = "pending"
        _json(path, records)
    elif target == "roundtrip":
        path = root / "checks/R1_roundtrip.csv"
        path.chmod(0o644)
        frame = pd.read_csv(path)
        frame.loc[0, "prediction_after"] += 1.
        frame.to_csv(path, index=False)
    else:
        path = root / "models/R1/ridge.json"
        path.chmod(0o644)
        path.write_text(path.read_text() + " \n")
    _rewrite_top_hashes(root)
    with pytest.raises(ValueError):
        final_fit.verify_final_models(root)
    with pytest.raises(ValueError):
        final_fit.load_final_model(root, "R1")


def test_output_cannot_modify_source(completed_validation):
    with pytest.raises(ValueError, match="outside"):
        final_fit.fit_final_models(completed_validation, completed_validation / "nested-output")


def _retained_panel(package, directory):
    directory.mkdir()
    shutil.copyfile(package / "inputs/panel.csv", directory / "panel.csv")
    shutil.copyfile(package / "inputs/source_panel_manifest.json", directory / "manifest.json")
    shutil.copyfile(package / "inputs" / SOURCE_MANIFEST_NAME, directory / SOURCE_MANIFEST_NAME)
    return directory


def test_eight_predictors_share_rows_without_fitting_or_filtering_missing_labels(final_package, tmp_path, monkeypatch):
    source = _retained_panel(final_package, tmp_path / "prediction-panel")
    monkeypatch.setattr(final_fit, "fit_model", lambda *a, **k: pytest.fail("Prediction attempted model fitting"))
    monkeypatch.setattr(FoldPreprocessor, "fit", classmethod(lambda *a, **k: pytest.fail("Prediction attempted preprocessing fit")))
    output = predict_panel(final_package, source, tmp_path / "predictions")
    manifest = verify_predictions(output)
    assert manifest["models_fitted"] is False and manifest["metrics_computed"] is False
    assert manifest["specifications"] == [*final_fit.SPECIFICATIONS, "B0", "B1"]
    panel = load_panel(source)
    result = pd.read_csv(output / "predictions.csv", converters={"prediction": lambda v: float(v or "nan")})
    assert list(result.columns) == ["row_id", "specification", "prediction", "eligible", "status"]
    for spec in manifest["specifications"]:
        rows = result.loc[result.specification.eq(spec)].reset_index(drop=True)
        assert rows.row_id.tolist() == panel.row_id.tolist()
        assert rows.loc[~panel.eligible, "prediction"].isna().all()
        assert np.isfinite(rows.loc[panel.eligible & ~panel.label_available, "prediction"]).all()
        if spec == "B0":
            assert rows.loc[panel.eligible, "prediction"].eq(0).all()
        if spec == "B1":
            np.testing.assert_array_equal(rows.loc[panel.eligible, "prediction"], panel.loc[panel.eligible, "ret_20"])
    policies = json.loads((output / "policies.json").read_text())
    assert policies["B0"]["allowed_metrics"] == ["mse"]
    assert policies["B1"]["allowed_metrics"] == ["rank_ic"]
    # A fresh top-level hash cannot disguise a changed zero-return baseline.
    path = output / "predictions.csv"
    path.chmod(0o644)
    changed = result.index[result.specification.eq("B0") & result.eligible][0]
    result.loc[changed, "prediction"] = 1.
    result.to_csv(path, index=False, float_format="%.17g")
    _rewrite_top_hashes(output)
    with pytest.raises(ValueError):
        verify_predictions(output)


@pytest.mark.parametrize("problem", ["holdout_label", "unhashed_panel", "groups", "audit_count"])
def test_predict_checks_input_before_loading_models(final_package, tmp_path, monkeypatch, problem):
    from stockrank import prediction
    source = _retained_panel(final_package, tmp_path / "rejected-panel")
    manifest = json.loads((source / "manifest.json").read_text())
    if problem == "holdout_label":
        panel = load_panel(source)
        changed = panel.exit_session.ge(pd.Timestamp("2024-01-01"))
        assert changed.any()
        panel.loc[changed, "label"] = .123
        panel.loc[changed, "label_available"] = True
        panel.loc[changed, "label_available_time"] = panel.loc[changed, "exit_time"]
        panel.loc[changed, "supervised_eligible"] = panel.loc[changed, "eligible"]
        panel.to_csv(source / "panel.csv", index=False, float_format="%.17g")
        manifest["files"]["panel.csv"] = sha256_file(source / "panel.csv")
    elif problem == "unhashed_panel":
        (source / "unrelated.txt").write_text("Covered unrelated file is insufficient")
        manifest["files"] = {"unrelated.txt": sha256_file(source / "unrelated.txt")}
    elif problem == "groups":
        manifest["feature_groups"]["F1"] = ["ret_1"]
    else:
        manifest["audit"]["rows"] += 1
    _json(source / "manifest.json", manifest)
    monkeypatch.setattr(prediction, "verify_final_models", lambda *a, **k: pytest.fail("Guard should reject before models"))
    with pytest.raises(ValueError):
        prediction.predict_panel(final_package, source, tmp_path / "no-predictions")
    assert not (tmp_path / "no-predictions").exists()


def test_final_fit_and_prediction_cli_end_to_end(completed_validation, tmp_path, capsys):
    destination = tmp_path / "cli-models"
    assert main(["fit-final", "--validation", str(completed_validation), "--output-dir", str(destination)]) == 0
    output = next(destination.iterdir())
    assert main(["verify-final-models", "--models", str(output)]) == 0
    source = _retained_panel(output, tmp_path / "cli-panel")
    predictions = tmp_path / "cli-predictions"
    assert main(["predict", "--models", str(output), "--panel", str(source),
                 "--output-dir", str(predictions)]) == 0
    report = verify_predictions(next(predictions.iterdir()))
    assert len(report["specifications"]) == 8 and not report["metrics_computed"]
    assert str(output) in capsys.readouterr().out


def test_evaluation_cli_replays_real_synthetic_predictions_and_validation(
        fitted_artifact, completed_validation, tmp_path, monkeypatch):
    """Exercise both mainline sources with the existing 192-fit fixture, then relocate."""
    panel = _retained_panel(fitted_artifact, tmp_path / "panel")
    predictions = predict_panel(fitted_artifact, panel, tmp_path / "predictions")

    def forbidden(*args, **kwargs):
        pytest.fail("A read-only evaluation attempted fitting")

    monkeypatch.setattr(validation, "fit_model", forbidden)
    monkeypatch.setattr(final_fit, "fit_model", forbidden)
    monkeypatch.setattr(FoldPreprocessor, "fit", classmethod(forbidden))
    for kind, source, role in (("predictions", predictions, "in_sample"),
                               ("validation", completed_validation, "development_validation")):
        parent = tmp_path / f"evaluated-{kind}"
        assert main(["evaluate-mainline", f"--{kind}", str(source), "--output", str(parent)]) == 0
        report = next(parent.iterdir()).rename(tmp_path / role)
        assert main(["verify-evaluation-mainline", "--evaluation", str(report)]) == 0
        meta = json.loads((report / "manifest.json").read_text())
        assert meta["purpose"] == role and meta["origin"] == "synthetic"
        assert meta["source_provenance"]["source_origin"]["evidence"] == "bound_snapshot_manifest"
        assert meta["source_manifest_sha256"] == sha256_file(source / "manifest.json")
        assert meta["models_fitted"] is False and meta["holdout_accessed"] is False
        assert meta["selected_on_reported_validation_folds"] is (kind == "validation")
        assert not (report / "seed_breakdown.json").exists()
        assert all(not path.stat().st_mode & 0o222 for path in report.rglob("*") if path.is_file())
    report = tmp_path / "in_sample"
    summary = report / "summary.json"
    summary.chmod(0o644)
    summary.write_text('{"edited": true}\n')
    _rewrite_top_hashes(report)
    assert main(["verify-evaluation-mainline", "--evaluation", str(report)]) == 1
    assert main(["verify-evaluation-posttraining", "--evaluation", str(report)]) == 1
    assert main(["evaluate-mainline", "--predictions", str(predictions),
                 "--output", str(predictions / "nested")]) == 1
