"""Native OHLCV-derived searches exercise all four backtest CLI source paths.

One fitted synthetic fixture is shared across this module. For a local repeat,
STOCKRANK_STAGE6_TEST_INPUTS may point to the same fully verified factory cache;
CI builds its own isolated inputs. No completed model record is manufactured.
"""

from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import shutil
import socket
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from notebooks.lessons import stage6_inputs
from stockrank.backtest.runner import verify_backtest
from stockrank.cli import main
from stockrank.data import sha256_file
from stockrank.posttraining.artifacts import read_json, write_json


CASES = [(family, kind) for family in ("mainline", "posttraining") for kind in ("predictions", "validation")]


def _forbidden(*args, **kwargs):
    raise AssertionError("Synthetic integration or replay attempted network/model fitting")


@pytest.fixture(scope="module", autouse=True)
def offline():
    with patch("stockrank.data.yf.download", _forbidden), \
            patch.object(socket.socket, "connect", _forbidden), \
            patch.object(socket, "create_connection", _forbidden):
        yield


@pytest.fixture(scope="module")
def mainline_inputs(tmp_path_factory):
    supplied = os.environ.get("STOCKRANK_STAGE6_TEST_INPUTS")
    root = Path(supplied).resolve() if supplied else tmp_path_factory.mktemp("native-backtest-inputs")
    return stage6_inputs.create_backtest_inputs(root, include_posttraining=False)


@pytest.fixture(scope="module")
def posttraining_inputs(mainline_inputs):
    return stage6_inputs.create_backtest_inputs(mainline_inputs["factory_dir"])


@pytest.fixture(scope="module", params=CASES, ids=["-".join(c) for c in CASES])
def genuine_report(request, mainline_inputs, tmp_path_factory):
    family, kind = request.param
    inputs = mainline_inputs if family == "mainline" else request.getfixturevalue("posttraining_inputs")
    parent = tmp_path_factory.mktemp("backtest-" + family + "-" + kind)
    captured = StringIO()
    with redirect_stdout(captured):
        assert main(["backtest-" + family, "--" + kind, inputs[family + "_" + kind + "_dir"],
                     "--snapshot", inputs["snapshot_dir"], "--output", str(parent)]) == 0
    children = list(parent.iterdir())
    assert len(children) == 1 and children[0].is_dir()
    assert str(children[0]) in captured.getvalue()
    return family, kind, children[0], inputs


def test_four_native_cli_sources_account_for_prices_seeds_costs_and_boundaries(genuine_report):
    family, kind, folder, inputs = genuine_report
    with patch("sklearn.linear_model.Ridge.fit", _forbidden), \
            patch("lightgbm.LGBMRegressor.fit", _forbidden), \
            patch("stockrank.preprocessing.FoldPreprocessor.fit", _forbidden):
        captured = StringIO()
        with redirect_stdout(captured):
            assert main(["verify-backtest-" + family, "--backtest", str(folder)]) == 0
        assert "Verified " + family in captured.getvalue()
    header = read_json(folder / "manifest.json")
    summary = read_json(folder / "summary.json")
    expected = 8 if family == "mainline" else 17 if kind == "predictions" else 11
    assert header["status"] == "completed" and header["origin"] == "synthetic"
    assert header["account_count"] == expected * 3
    assert header["models_fitted"] is False and header["holdout_accessed"] is False
    assert header["purpose"] == ("in_sample" if kind == "predictions" else "development_validation")
    assert header["snapshot_manifest_sha256"] == sha256_file(Path(inputs["snapshot_dir"]) / "manifest.json")
    assert all(row["status"] == "completed" for row in summary["accounts"])
    assert all(row["specification"] != "B0" for row in summary["accounts"])
    assert {row["cost_bps"] for row in summary["accounts"]} == {0, 10, 25}
    domain = header["calendar_and_prices"]
    assert domain["teaching_window"] == stage6_inputs.TEACHING_WINDOW
    assert domain["checked_available_labels"] == 8 * 50
    active = "in_sample" if kind == "predictions" else "V4"
    assert domain["segments"][active]["complete_holding_weeks"] == 8
    assert domain["segments"][active]["missing_prediction_weeks"] == []
    if kind == "validation":
        assert all(domain["segments"][name]["status"] == "outside_declared_teaching_window"
                   for name in ("V1", "V2", "V3"))
    nav = pd.read_csv(folder / "daily_nav.csv")
    assert set(nav.segment) == {active}
    assert np.allclose(nav.loc[nav.event.eq("initial_open"), "nav"], 1.)
    terminal = nav.loc[nav.event.eq("final_open")]
    assert len(terminal) == expected * 3
    assert terminal.session.eq("2023-02-27").all()
    assert terminal.holdings_value.eq(0.).all()
    np.testing.assert_allclose(terminal.nav, terminal.cash, atol=1e-12, rtol=1e-12)
    rebalances = pd.read_csv(folder / "rebalances.csv")
    assert len(rebalances) == expected * 3 * 9  # Eight entries/rebalances plus the final sale.
    assert rebalances.loc[rebalances.cost_bps.eq(0), "cost"].eq(0).all()
    for path in folder.rglob("*"):
        if path.is_file():
            assert not path.stat().st_mode & 0o222
    if family == "mainline":
        table = pd.read_csv(folder / "t5.csv")
        figure = pd.read_csv(folder / "f3.csv")
        assert len(table) == 12 and set(table.specification) == {"R3", "L3", "B1", "B2"}
        assert set(figure.cost_bps) == {10}
    else:
        assert not (folder / "t5.csv").exists() and not (folder / "f3.csv").exists()
        count = 5 if kind == "predictions" else 3
        assert len(summary["seed_summary"]) == 3 * 3
        assert all(row["n_completed"] == count for row in summary["seed_summary"])


def _mainline_report(inputs, destination):
    captured = StringIO()
    with redirect_stdout(captured):
        assert main(["backtest-mainline", "--predictions", inputs["mainline_predictions_dir"],
                     "--snapshot", inputs["snapshot_dir"], "--output", str(destination)]) == 0
    return next(destination.iterdir())


@pytest.fixture(scope="module")
def mainline_report(mainline_inputs, tmp_path_factory):
    return _mainline_report(mainline_inputs, tmp_path_factory.mktemp("backtest-portability-source"))


def test_mainline_package_relocates_and_replays_without_original_paths(mainline_report, tmp_path, monkeypatch):
    renamed = tmp_path / "new-machine" / "relocated"
    shutil.copytree(mainline_report, renamed)
    source = renamed / "inputs/source"
    snapshot = renamed / "inputs/snapshot"
    assert source.is_dir() and snapshot.is_dir()
    monkeypatch.setattr("sklearn.linear_model.Ridge.fit", _forbidden)
    monkeypatch.setattr("stockrank.preprocessing.FoldPreprocessor.fit", _forbidden)
    old_cwd = Path.cwd()
    try:
        os.chdir(tmp_path)
        assert verify_backtest("mainline", renamed)["status"] == "completed"
    finally:
        os.chdir(old_cwd)
    with pytest.raises(ValueError, match="family"):
        verify_backtest("posttraining", renamed)


def test_rehashed_report_edit_still_fails_independent_replay(mainline_report, tmp_path):
    modified = tmp_path / "altered-report"
    shutil.copytree(mainline_report, modified)
    summary = read_json(modified / "summary.json")
    summary["accounts"][0]["final_nav"] += .01
    write_json(modified / "summary.json", summary)
    manifest = read_json(modified / "manifest.json")
    manifest["files"]["summary.json"] = sha256_file(modified / "summary.json")
    write_json(modified / "manifest.json", manifest)
    with pytest.raises(ValueError, match="replay"):
        verify_backtest("mainline", modified)


def test_wrong_daily_snapshot_binding_is_refused_before_publication(mainline_inputs, tmp_path):
    wrong = tmp_path / "different-snapshot"
    shutil.copytree(mainline_inputs["snapshot_dir"], wrong)
    manifest = read_json(wrong / "manifest.json")
    manifest["run_id"] += "-different-source"
    write_json(wrong / "manifest.json", manifest)
    parent = tmp_path / "must-not-publish"
    captured = StringIO()
    with redirect_stdout(captured):
        assert main(["backtest-mainline", "--predictions", mainline_inputs["mainline_predictions_dir"],
                     "--snapshot", str(wrong), "--output", str(parent)]) == 1
    assert not parent.exists() or list(parent.iterdir()) == []


def test_upstream_predictions_tamper_and_mutually_exclusive_sources_are_rejected(mainline_inputs, tmp_path):
    corrupted = tmp_path / "corrupted-predictions"
    shutil.copytree(mainline_inputs["mainline_predictions_dir"], corrupted)
    path = corrupted / "predictions.csv"
    path.chmod(0o644)
    path.write_text(path.read_text() + "tampered\n")
    parent = tmp_path / "no-upstream-shortcut"
    assert main(["backtest-mainline", "--predictions", str(corrupted),
                 "--snapshot", mainline_inputs["snapshot_dir"], "--output", str(parent)]) == 1
    assert not parent.exists() or list(parent.iterdir()) == []
    with pytest.raises(SystemExit):
        main(["backtest-mainline", "--predictions", mainline_inputs["mainline_predictions_dir"],
              "--validation", mainline_inputs["mainline_validation_dir"],
              "--snapshot", mainline_inputs["snapshot_dir"]])


def test_mainline_factory_cache_verifies_instead_of_refitting(mainline_inputs, monkeypatch):
    for name in ("run_validation", "fit_final_models", "predict_panel", "run_posttraining", "fit_final_posttraining"):
        monkeypatch.setattr(stage6_inputs, name, _forbidden)
    paths = stage6_inputs.create_backtest_inputs(mainline_inputs["factory_dir"], include_posttraining=False)
    state = read_json(Path(paths["summary_path"]))
    assert state["data_checks"]["panel_rows"] == 3200
    assert state["data_checks"]["max_label_price_error"] <= 1e-12
    assert state["actual_runs"]["mainline_validation_dir"]["planned_fits"] == 192
    assert state["actual_runs"]["mainline_models_dir"]["models_fitted"] == 6
