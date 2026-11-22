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
from stockrank.panel import build_panel, verify_panel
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
    assert json.loads((panel / "universe_metadata.json").read_text())["synthetic"]
    manifest = verify_folds(folds)
    assert manifest["validation_years"] == [2020, 2021, 2022, 2023]
    assert manifest["models_trained"] is False and manifest["holdout_accessed"] is False
    for year in manifest["validation_years"]:
        fold = load_fold(folds, year)
        assert len(fold.train) > 0 and len(fold.validation) > 0
        assert fold.x_train.shape[1] == fold.x_validation.shape[1] == 15
