"""The notebook fixture exercises the production pipeline with networking denied."""

import json
from pathlib import Path
import socket

import pandas as pd
import pytest

from notebooks.support import create_synthetic_inputs
from stockrank import data
from stockrank.config import load_config
from stockrank.data import sha256_file, verify_snapshot
from stockrank.folds import load_fold, prepare_folds, verify_folds
from stockrank.panel import SOURCE_MANIFEST_NAME, build_panel, verify_panel
from stockrank.universe import read_history


@pytest.fixture(scope="module")
def synthetic_run(tmp_path_factory):
    destination = tmp_path_factory.mktemp("notebook-synthetic")
    sentinel = destination / "existing-input.txt"
    sentinel.write_text("preserve me")

    def forbidden(*args, **kwargs):
        pytest.fail("Synthetic notebook mode attempted network access or a request pause")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(data, "download_history", forbidden)
        patch.setattr(data.yf, "download", forbidden)
        patch.setattr(data.requests.Session, "request", forbidden)
        patch.setattr(data.time, "sleep", forbidden)
        patch.setattr(socket, "create_connection", forbidden)
        patch.setattr(socket.socket, "connect", forbidden)
        paths = create_synthetic_inputs(destination)
        panel = build_panel(paths["snapshot"], paths["universe"], paths["metadata"], destination / "panels")
        folds = prepare_folds(panel, destination / "folds")
    assert sentinel.read_text() == "preserve me"
    return paths, panel, folds, destination


def test_new_run_preserves_existing_files_and_selects_fifty_by_liquidity(synthetic_run):
    paths, _, _, destination = synthetic_run
    root = Path(paths["run_dir"])
    assert root.parent == destination and root.name.startswith("synthetic-")
    assert all(isinstance(value, str) and Path(value).is_relative_to(root) for value in paths.values())
    candidates = pd.read_csv(paths["candidates"])
    universe = pd.read_csv(paths["universe"])
    selection = pd.read_csv(paths["selection"])
    assert len(candidates) == 55 and len(universe) == 50 and len(selection) == 55
    assert candidates.ticker.str.fullmatch(r"SYN\d{3}").all()
    assert candidates.issuer_id.is_unique and universe.issuer_id.is_unique
    assert selection.reason.value_counts().to_dict() == {"selected": 50, "below_top_50_liquidity": 5}
    expected = selection.sort_values(["median_dollar_volume_2015", "ticker"], ascending=[False, True]).head(50)
    assert list(universe.ticker) == list(expected.ticker)


def test_snapshot_provenance_and_audit_are_explicitly_synthetic(synthetic_run):
    paths, _, _, _ = synthetic_run
    for key in ("selection_snapshot", "snapshot"):
        root = Path(paths[key])
        manifest = verify_snapshot(root)
        assert manifest["synthetic"] is True
        assert manifest["provider"].startswith("SYNTHETIC")
        assert manifest["status"] == "checks_passed"
        assert manifest["generator"]["source_sha256"] == sha256_file(Path(__file__).parents[1] / "notebooks/support.py")
        assert "Generated OHLCV" in manifest["field_dictionary"]["raw/yfinance.csv"]
        assert "SYNTHETIC" in (root / "audit.md").read_text()
        assert manifest["files"]["audit.md"] == sha256_file(root / "audit.md")
        assert all(item["provider_metadata"]["synthetic"] for item in manifest["tickers"].values())
        assert not (root / "audit.md").stat().st_mode & 0o222
        assert not (root / "manifest.json").stat().st_mode & 0o222
        for ticker in manifest["tickers"]:
            fixture = json.loads((root / "raw" / ticker / "chart-000.json").read_text())
            assert fixture["synthetic"] is True


def test_selection_hash_records_finalized_synthetic_provenance(synthetic_run):
    paths, _, _, _ = synthetic_run
    metadata = json.loads(Path(paths["metadata"]).read_text())
    source = json.loads(Path(paths["source"]).read_text())
    assert metadata["synthetic"] and source["synthetic"]
    assert metadata["candidate_source"] == source
    assert metadata["selection_manifest_sha256"] == sha256_file(Path(paths["selection_snapshot"]) / "manifest.json")
    assert metadata["candidate_source_sha256"] == sha256_file(Path(paths["source"]))
    assert metadata["universe_sha256"] == sha256_file(Path(paths["universe"]))
    assert any("SYNTHETIC" in value for value in metadata["limitations"])
    assert load_config(paths["selection_config"]).request_pause_seconds == 0
    assert load_config(paths["development_config"]).request_pause_seconds == 0


def test_selection_history_matches_development_prefix(synthetic_run):
    paths, _, _, _ = synthetic_run
    selection = verify_snapshot(paths["selection_snapshot"])
    development = verify_snapshot(paths["snapshot"])
    assert (selection["request"]["start"], selection["request"]["end"]) == ("2015-01-01", "2016-01-01")
    assert (development["request"]["start"], development["request"]["end"]) == ("2015-01-01", "2024-01-01")
    ticker = next(iter(development["tickers"]))
    initial = read_history(Path(paths["selection_snapshot"]), ticker)
    full = read_history(Path(paths["snapshot"]), ticker)
    pd.testing.assert_frame_equal(initial, full.loc["2015"])
    assert full.close.nunique() > 100 and full.volume.nunique() > 100
    assert full.index.max() < pd.Timestamp("2024-01-01")


def test_synthetic_inputs_reach_normal_panel_and_four_folds(synthetic_run):
    paths, panel, folds, _ = synthetic_run
    panel_manifest = verify_panel(panel)
    assert panel_manifest["audit"]["status"] == "checks_passed"
    assert panel_manifest["audit"]["stocks"] == 50
    assert panel_manifest["audit"]["rows"] == 20850
    assert panel_manifest["audit"]["label_available_rows"] == 20800
    assert panel_manifest["source_manifest_sha256"] == sha256_file(Path(paths["snapshot"]) / "manifest.json")
    assert panel_manifest["synthetic"] is True
    assert panel_manifest["files"][SOURCE_MANIFEST_NAME] == panel_manifest["source_manifest_sha256"]
    assert json.loads((panel / "universe_metadata.json").read_text())["synthetic"]
    manifest = verify_folds(folds)
    assert manifest["validation_years"] == [2020, 2021, 2022, 2023]
    assert manifest["models_trained"] is False and manifest["holdout_accessed"] is False
    for year in manifest["validation_years"]:
        fold = load_fold(folds, year)
        assert len(fold.train) > 0 and len(fold.validation) > 0
        assert fold.x_train.shape[1] == fold.x_validation.shape[1] == 15


def test_normal_workbench_panel_reaches_posttraining_with_verified_origin(synthetic_run, tmp_path, monkeypatch):
    from stockrank.posttraining.artifacts import copy_panel_inputs, panel_input, panel_copy_provenance
    from stockrank.posttraining import runner
    paths, panel, _, _ = synthetic_run
    before = sha256_file(panel / "manifest.json")
    rows, source = panel_input(panel)
    assert len(rows) == 20850 and source["synthetic"] is True
    assert source["data_origin"]["evidence"] == "bound_snapshot_manifest"
    run = tmp_path / "exported"
    copy_panel_inputs(panel, run / "inputs")
    assert panel_copy_provenance(run)["synthetic"] is True
    assert sha256_file(run / "inputs" / SOURCE_MANIFEST_NAME) == sha256_file(Path(paths["snapshot"]) / "manifest.json")
    assert sha256_file(panel / "manifest.json") == before
    def accepted_boundary(**kwargs):
        raise RuntimeError("accepted-panel-before-search")
    # Full search is tested separately. Stop at its registration point, proving
    # the normal OHLCV workbench panel passes the production source gate.
    monkeypatch.setattr(runner, "posttraining_plan", accepted_boundary)
    with pytest.raises(RuntimeError, match="accepted-panel-before-search"):
        runner.run_posttraining(panel, tmp_path / "no-training", teaching=True)
    assert not (tmp_path / "no-training").exists()


def test_panel_refuses_conflicting_universe_origin_before_writing_output(synthetic_run, tmp_path):
    paths, _, _, _ = synthetic_run
    metadata = json.loads(Path(paths["metadata"]).read_text())
    metadata["synthetic"] = False
    copied = tmp_path / "contradictory-universe.json"
    copied.write_text(json.dumps(metadata))
    output = tmp_path / "should-not-exist"
    with pytest.raises(ValueError, match="conflicting synthetic"):
        build_panel(paths["snapshot"], paths["universe"], copied, output)
    assert not output.exists()


def test_eda_uses_frozen_training_membership_and_reads_all_development_labels(
        synthetic_run, tmp_path, monkeypatch):
    import ast
    import sys

    import numpy as np
    from lightgbm import LGBMRegressor
    from sklearn.linear_model import Ridge

    from stockrank import models
    from stockrank.preprocessing import FoldPreprocessor
    from stockrank.splits import load_panel

    paths, panel, folds, _ = synthetic_run
    repository = Path(__file__).resolve().parents[1]
    notebook = repository / "notebooks" / "colab_workflow.ipynb"
    document = json.loads(notebook.read_text(encoding="utf-8"))
    cell, = [cell for cell in document["cells"] if cell.get("id") == "eda-data"]
    parsed = ast.parse("".join(cell["source"]))
    call, = [node for node in ast.walk(parsed) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "run_project"]
    script = ast.literal_eval(call.args[0])

    def forbidden(*args, **kwargs):
        pytest.fail("EDA must not refit preprocessing, train models or access the network")

    monkeypatch.setattr(FoldPreprocessor, "fit", forbidden)
    monkeypatch.setattr(models, "fit_model", forbidden)
    monkeypatch.setattr(Ridge, "fit", forbidden)
    monkeypatch.setattr(LGBMRegressor, "fit", forbidden)
    monkeypatch.setattr(data, "download_history", forbidden)
    monkeypatch.setattr(data.yf, "download", forbidden)
    monkeypatch.setattr(data.requests.Session, "request", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)

    source_files = {path for root in (Path(paths["snapshot"]), panel, folds)
                    for path in root.rglob("*") if path.is_file()}
    before = {path: sha256_file(path) for path in source_files | {notebook}}
    run, output = tmp_path / "run", tmp_path / "eda"
    run.mkdir()
    output.mkdir()
    (run / "inputs.json").write_text(json.dumps({"snapshot": paths["snapshot"]}), encoding="utf-8")
    (run / "settings.json").write_text(json.dumps({
        "git_commit": "fixture-commit", "git_worktree_dirty": False,
    }), encoding="utf-8")
    (run / "folds_path.txt").write_text(str(folds), encoding="utf-8")
    monkeypatch.chdir(repository)
    monkeypatch.setattr(sys, "argv", ["notebook-eda", str(run), str(output)])
    exec(compile(script, str(notebook) + ":eda-data", "exec"), {})
    payload = json.loads((output / "plot_data.json").read_text(encoding="utf-8"))

    frozen = load_fold(folds, 2020, "F3", model="ridge")
    names = list(frozen.preprocessor.feature_names)
    assert payload["feature_names"] == names
    assert payload["train_rows"] == len(frozen.train)
    assert payload["train_row_ids"] == frozen.train.row_id.tolist()
    expected_correlation = frozen.train[names].corr(method="spearman").to_numpy()
    np.testing.assert_allclose(payload["spearman"], expected_correlation, atol=1e-10, rtol=1e-9)
    clipped = frozen.preprocessor.transform(frozen.train, model="lightgbm")
    for name, values in payload["transforms"].items():
        index = names.index(name)
        np.testing.assert_array_equal(values["raw"], frozen.train[name].to_numpy())
        np.testing.assert_array_equal(values["clipped"], clipped[name].to_numpy())
        np.testing.assert_array_equal(values["standardized"], frozen.x_train[name].to_numpy())
        assert (values["lower"], values["upper"]) == (
            frozen.preprocessor.lower[index], frozen.preprocessor.upper[index])

    complete_panel = load_panel(folds / "panel.csv")
    annual = pd.DataFrame(payload["annual"]).set_index("entry_year")
    assert annual.index.tolist() == list(range(2016, 2024))
    assert annual.stock_weeks.sum() == len(complete_panel) == 20850
    assert annual.available.sum() == int(complete_panel.label_available.sum()) == 20800
    assert annual.missing.sum() == 50
    for year in annual.index:
        rows = complete_panel.loc[complete_panel.entry_session.dt.year.eq(year)]
        assert annual.loc[year, "stock_weeks"] == len(rows)
        assert annual.loc[year, "missing_reasons"] == (
            rows.loc[~rows.label_available, "label_reason"].value_counts().to_dict())
        np.testing.assert_array_equal(payload["labels_pct"][str(year)],
                                      100 * rows.loc[rows.label_available, "label"].to_numpy())
    assert payload["synthetic"] is True and payload["holdout_accessed"] is False
    assert payload["git_commit"] == "fixture-commit" and payload["git_worktree_dirty"] is False
    assert payload["folds_manifest_sha256"] == before[folds / "manifest.json"]
    assert payload["panel_sha256"] == before[folds / "panel.csv"]
    assert payload["snapshot_manifest_sha256"] == before[Path(paths["snapshot"]) / "manifest.json"]
    assert payload["notebook_sha256"] == before[notebook]
    assert {path: sha256_file(path) for path in before} == before
