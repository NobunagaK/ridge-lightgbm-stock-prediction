"""Synthetic end-to-end preparation, persistence and provenance checks."""

import json
from pathlib import PureWindowsPath

import numpy as np
import pandas as pd
import pytest

from stockrank.audit import normalize_history
from stockrank.calendar import trading_schedule
from stockrank.cli import main
from stockrank.data import _json, sha256_file
from stockrank.features import FEATURE_GROUPS
from stockrank.folds import VALIDATION_YEARS, load_fold, prepare_folds, verify_folds
from stockrank.panel import weekly_panel
from stockrank.preprocessing import FoldPreprocessor


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    monkeypatch.setattr("stockrank.data.yf.download",
                        lambda *a, **k: pytest.fail("Fold preparation must stay offline"))


@pytest.fixture
def panel_artifact(tmp_path):
    sessions = trading_schedule("2015-01-01", "2024-01-01").index
    histories = {}
    for ticker, offset in [("AAA", 100.), ("BBB", 200.)]:
        close = offset + np.arange(len(sessions)) * .01
        raw = pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1,
                            "Close": close, "Adj Close": close, "Volume": 1000.,
                            "Dividends": 0., "Stock Splits": 0.}, index=sessions)
        histories[ticker] = normalize_history(raw)
    # An observable 2020 signal retains a missing future outcome.
    histories["BBB"].loc[pd.Timestamp("2020-09-08"), "open_adj"] = np.nan
    panel, _ = weekly_panel(histories, min_stocks=2)
    source = tmp_path / "panel"
    source.mkdir()
    panel.to_csv(source / "panel.csv", index=False, float_format="%.17g")
    manifest = {
        "schema_version": 1, "purpose": "development_panel",
        "feature_groups": FEATURE_GROUPS,
        "audit": {"status": "checks_passed", "rows": len(panel)},
        "universe_sha256": "synthetic-fixture",
        "files": {"panel.csv": sha256_file(source / "panel.csv")},
    }
    _json(source / "manifest.json", manifest)
    return source


def test_prepare_load_all_folds_without_model_training(panel_artifact, tmp_path, monkeypatch):
    source_digest = sha256_file(panel_artifact / "panel.csv")
    output = prepare_folds(panel_artifact, tmp_path / "folds")
    manifest = verify_folds(output)
    assert manifest["validation_years"] == list(VALIDATION_YEARS)
    assert not manifest["models_trained"] and not manifest["holdout_accessed"]
    assert sha256_file(panel_artifact / "panel.csv") == source_digest
    assert manifest["source_panel_csv_sha256"] == source_digest
    assert main(["verify-folds", "--folds", str(output)]) == 0

    def no_fit(*args, **kwargs):
        pytest.fail("Reload must use stored preprocessing, not fit it again")
    monkeypatch.setattr(FoldPreprocessor, "fit", classmethod(no_fit))
    for year in VALIDATION_YEARS:
        keys = None
        for group, features in FEATURE_GROUPS.items():
            ridge = load_fold(output, year, group)
            tree = load_fold(output, year, group, model="lightgbm")
            current = (ridge.train.row_id.tolist(), ridge.validation.row_id.tolist())
            assert keys is None or current == keys
            keys = current
            assert current == (tree.train.row_id.tolist(), tree.validation.row_id.tolist())
            assert ridge.x_train.columns.tolist() == list(features)
            assert np.isfinite(ridge.x_train).all().all()
            assert np.isfinite(ridge.x_validation).all().all()
            np.testing.assert_allclose(ridge.x_train.mean(), 0, atol=1e-10)
            assert (ridge.train.label_available_time < pd.Timestamp(f"{year}-01-01", tz="America/New_York")).all()
            pd.testing.assert_series_equal(ridge.train.label, tree.train.label)
        membership = pd.read_csv(output / f"V{year - 2019}" / "membership.csv")
        assert len(membership) == len(pd.read_csv(panel_artifact / "panel.csv"))
    validation = load_fold(output, 2020).validation
    missing = validation.loc[(validation.ticker == "BBB")
                             & (validation.signal_session == pd.Timestamp("2020-09-04"))]
    assert len(missing) == 1 and missing.label.isna().all()
    membership = pd.read_csv(output / "V4" / "membership.csv")
    final = membership.loc[membership.row_id.str.endswith("2023-12-22")]
    assert len(final) == 2 and final.split.eq("excluded").all()


def test_cli_prepare_and_inputs_must_be_audited(panel_artifact, tmp_path, capsys):
    assert main(["prepare-folds", "--panel", str(panel_artifact),
                 "--output-dir", str(tmp_path / "prepared")]) == 0
    assert "no models trained" in capsys.readouterr().out
    metadata = panel_artifact / "manifest.json"
    manifest = json.loads(metadata.read_text())
    manifest["audit"]["status"] = "review_required"
    _json(metadata, manifest)
    assert main(["prepare-folds", "--panel", str(panel_artifact),
                 "--output-dir", str(tmp_path / "blocked")]) == 1
    assert not (tmp_path / "blocked").exists()


def test_source_and_output_integrity_are_checked(panel_artifact, tmp_path):
    with pytest.raises(ValueError, match="outside"):
        prepare_folds(panel_artifact, panel_artifact / "folds")
    output = prepare_folds(panel_artifact, tmp_path / "folds")
    processor = output / "V1" / "F3_preprocessor.json"
    processor.chmod(0o644)
    processor.write_text(processor.read_text() + " ")
    with pytest.raises(ValueError, match="SHA-256"):
        load_fold(output, 2020)
    with (panel_artifact / "panel.csv").open("a") as stream:
        stream.write("tamper")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_folds(panel_artifact, tmp_path / "other")


def test_outputs_repeat_without_overwriting_and_are_portable(panel_artifact, tmp_path, monkeypatch):
    first = prepare_folds(panel_artifact, tmp_path / "folds")
    second = prepare_folds(panel_artifact, tmp_path / "folds")
    assert first != second
    for relative in verify_folds(first)["files"]:
        assert (first / relative).read_bytes() == (second / relative).read_bytes()
    panel_artifact.rename(tmp_path / "moved-source")
    # A Windows newline default must not look like a changed split definition.
    monkeypatch.setattr("os.linesep", "\r\n")
    pd.testing.assert_frame_equal(load_fold(first, 2020).x_train, load_fold(second, 2020).x_train)
    with pytest.raises(ValueError, match="2020"):
        load_fold(first, 2024)
    with pytest.raises(ValueError, match="F1"):
        load_fold(first, 2020, "unknown")


def test_windows_relative_paths_produce_a_loadable_bundle(panel_artifact, tmp_path, monkeypatch):
    class WindowsRelativePath(type(tmp_path)):
        def relative_to(self, *args, **kwargs):
            return PureWindowsPath(*super().relative_to(*args, **kwargs).parts)

    # Keep real filesystem I/O, but emulate Windows relative-path serialization.
    monkeypatch.setattr("stockrank.folds.Path", WindowsRelativePath)
    output = prepare_folds(panel_artifact, tmp_path / "folds")
    manifest = verify_folds(output)
    assert "V1/membership.csv" in manifest["files"]
    assert all("\\" not in name for name in manifest["files"])
    assert not load_fold(output, 2020).x_train.empty


def test_bound_source_bytes_survive_fold_handoff_and_legacy_absence_is_unknown(panel_artifact, tmp_path):
    from stockrank.panel import SOURCE_MANIFEST_NAME, retained_panel_provenance

    source = {"run_id": "synthetic-source", "purpose": "development", "synthetic": True,
              "provider": "SYNTHETIC fold provenance fixture",
              "request": {"start": "2015-01-01", "end": "2024-01-01"}}
    _json(panel_artifact / SOURCE_MANIFEST_NAME, source)
    digest = sha256_file(panel_artifact / SOURCE_MANIFEST_NAME)
    original = json.loads((panel_artifact / "manifest.json").read_text())
    original.update(synthetic=True, source_snapshot=source["run_id"], source_manifest_sha256=digest)
    original["files"][SOURCE_MANIFEST_NAME] = digest
    _json(panel_artifact / "manifest.json", original)
    output = prepare_folds(panel_artifact, tmp_path / "folds")
    manifest = verify_folds(output)
    assert manifest["files"][SOURCE_MANIFEST_NAME] == digest
    assert (output / SOURCE_MANIFEST_NAME).read_bytes() == (panel_artifact / SOURCE_MANIFEST_NAME).read_bytes()
    assert retained_panel_provenance(output, manifest, original)["data_origin"]["kind"] == "synthetic"
    # Historical producers omitted these bytes. Their files remain loadable;
    # a hash without the bound source cannot support a market/synthetic claim.
    (output / SOURCE_MANIFEST_NAME).unlink()
    manifest["files"].pop(SOURCE_MANIFEST_NAME)
    (output / "manifest.json").chmod(0o644)
    _json(output / "manifest.json", manifest)
    legacy = verify_folds(output)
    assert retained_panel_provenance(output, legacy, original)["data_origin"]["kind"] == "unknown"
