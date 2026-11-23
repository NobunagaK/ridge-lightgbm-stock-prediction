"""Legacy panel evidence and exported inputs; all fixtures are synthetic metadata tests."""

import json
from pathlib import Path
import shutil

import pytest

from notebooks.lessons.stage4 import _make_panel
from stockrank.data import sha256_file
from stockrank.features import FEATURE_GROUPS
from stockrank.panel import SOURCE_MANIFEST_NAME, panel_provenance, snapshot_provenance, verify_panel
from stockrank.posttraining.artifacts import (
    copy_panel_inputs, copy_retained_panel_inputs, panel_copy_provenance,
    panel_input, read_panel_copy,
)


def _write(path, value):
    path.write_text(json.dumps(value) + "\n")


def _source(root, *, synthetic):
    """A tiny source-contract fixture, never passed to model fitting."""
    root.mkdir()
    (root / "source_fixture.txt").write_text("synthetic metadata-only unit test\n")
    manifest = {"schema_version": 1, "purpose": "development", "run_id": root.name,
                "request": {"start": "2015-01-01", "end": "2024-01-01"},
                "provider": "SYNTHETIC source fixture" if synthetic else "Yahoo Finance via yfinance",
                "files": {"source_fixture.txt": sha256_file(root / "source_fixture.txt")}}
    if synthetic:
        manifest["synthetic"] = True
    _write(root / "manifest.json", manifest)
    return root


def _panel(root, source=None, *, embedded=False, declared=None):
    root.mkdir()
    frame = _make_panel()
    frame.to_csv(root / "panel.csv", index=False, float_format="%.17g", lineterminator="\n")
    manifest = {"schema_version": 1, "purpose": "development_panel",
                "feature_groups": FEATURE_GROUPS,
                "audit": {"rows": len(frame), "status": "checks_passed"},
                "files": {"panel.csv": sha256_file(root / "panel.csv")}}
    if source:
        manifest.update(source_snapshot=source.name,
                        source_manifest_sha256=sha256_file(source / "manifest.json"))
    if declared is not None:
        manifest["synthetic"] = declared
    if embedded:
        shutil.copyfile(source / "manifest.json", root / SOURCE_MANIFEST_NAME)
        manifest["files"][SOURCE_MANIFEST_NAME] = sha256_file(root / SOURCE_MANIFEST_NAME)
    _write(root / "manifest.json", manifest)
    return root


@pytest.mark.parametrize("synthetic", [False, True])
def test_legacy_source_can_be_resolved_without_mutating_any_input(tmp_path, synthetic):
    source = _source(tmp_path / "source", synthetic=synthetic)
    panel = _panel(tmp_path / "legacy", source)
    before = {p: sha256_file(p) for directory in (panel, source) for p in directory.iterdir()}
    assert verify_panel(panel)["source_snapshot"] == source.name
    unknown = panel_input(panel)[1]
    assert unknown["data_origin"]["kind"] == "unknown" and "synthetic" not in unknown
    rows, manifest = panel_input(panel, source_snapshot=source)
    assert len(rows) == 1750
    assert manifest["synthetic"] is synthetic
    assert manifest["data_origin"]["evidence"] == "bound_snapshot_manifest"
    assert {p: sha256_file(p) for p in before} == before


def test_wrong_snapshot_is_not_a_way_to_relabel_a_legacy_panel(tmp_path):
    original = _source(tmp_path / "original", synthetic=True)
    other = _source(tmp_path / "different", synthetic=False)
    panel = _panel(tmp_path / "legacy", original)
    with pytest.raises(ValueError, match="binding"):
        panel_input(panel, source_snapshot=other)


def test_embedded_evidence_roundtrips_through_export_and_final_input_copy(tmp_path):
    source = _source(tmp_path / "source", synthetic=True)
    panel = _panel(tmp_path / "panel", source, embedded=True, declared=True)
    before = sha256_file(panel / "manifest.json")
    run = tmp_path / "development"
    copy_panel_inputs(panel, run / "inputs")
    assert panel_copy_provenance(run)["synthetic"] is True
    assert len(read_panel_copy(run)) == 1750
    final = tmp_path / "final"
    copy_retained_panel_inputs(run, final / "inputs")
    assert panel_copy_provenance(final) == panel_copy_provenance(run)
    assert sha256_file(final / "inputs/source_panel_manifest.json") == before
    # Original daily snapshot is no longer needed to identify the retained source.
    shutil.rmtree(source)
    assert panel_input(panel)[1]["synthetic"] is True
    assert panel_copy_provenance(final)["synthetic"] is True


def test_legacy_snapshot_evidence_is_retained_for_later_read_only_verification(tmp_path):
    source = _source(tmp_path / "source", synthetic=True)
    panel = _panel(tmp_path / "legacy", source)
    run = tmp_path / "development"
    copy_panel_inputs(panel, run / "inputs", source_snapshot=source)
    assert "synthetic" not in json.loads((run / "inputs/source_panel_manifest.json").read_text())
    assert panel_copy_provenance(run)["synthetic"] is True
    final = tmp_path / "final"
    copy_retained_panel_inputs(run, final / "inputs")
    assert panel_copy_provenance(final)["synthetic"] is True


def test_new_panel_cannot_drop_evidence_or_disagree_with_bound_source(tmp_path):
    source = _source(tmp_path / "source", synthetic=True)
    panel = _panel(tmp_path / "panel", source, embedded=True, declared=False)
    with pytest.raises(ValueError, match="disagree"):
        panel_input(panel)
    valid = _panel(tmp_path / "valid", source, embedded=True, declared=True)
    run = tmp_path / "run"
    copy_panel_inputs(valid, run / "inputs")
    (run / "inputs" / SOURCE_MANIFEST_NAME).unlink()
    with pytest.raises(ValueError, match="missing or has changed"):
        read_panel_copy(run)


def test_unregistered_evidence_and_non_boolean_flags_are_not_trusted(tmp_path):
    source = _source(tmp_path / "source", synthetic=True)
    panel = _panel(tmp_path / "legacy", source)
    shutil.copyfile(source / "manifest.json", panel / SOURCE_MANIFEST_NAME)
    with pytest.raises(ValueError, match="registered"):
        panel_provenance(panel)
    invalid = _panel(tmp_path / "invalid", declared="True")
    with pytest.raises(ValueError, match="boolean"):
        panel_provenance(invalid)


def test_explicit_legacy_teaching_fixture_remains_readable_without_snapshot(tmp_path):
    panel = _panel(tmp_path / "legacy-teaching", declared=True)
    assert panel_input(panel)[1]["data_origin"] == {
        "kind": "synthetic", "evidence": "legacy_explicit_synthetic_fixture",
        "source_manifest_sha256": None,
    }
    run = tmp_path / "retained"
    copy_panel_inputs(panel, run / "inputs")
    assert panel_copy_provenance(run)["synthetic"] is True


def test_nested_synthetic_provenance_cannot_be_mistaken_for_market_data(tmp_path):
    source = _source(tmp_path / "source", synthetic=False)
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["tickers"] = {"SYN000": {"provider_metadata": {"synthetic": True}}}
    _write(source / "manifest.json", manifest)
    panel = _panel(tmp_path / "legacy-reused", source)
    assert snapshot_provenance(source)["synthetic"] is True
    assert panel_input(panel, source_snapshot=source)[1]["synthetic"] is True


def test_mixed_ticker_origins_are_rejected_instead_of_marking_all_rows_synthetic(tmp_path):
    source = _source(tmp_path / "mixed", synthetic=False)
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["tickers"] = {"SYN000": {"provider_metadata": {"synthetic": True}},
                           "MARKET": {"provider_metadata": {"currency": "USD"}}}
    _write(source / "manifest.json", manifest)
    with pytest.raises(ValueError, match="mixes synthetic"):
        snapshot_provenance(source)


def test_unknown_snapshot_provider_is_not_assumed_to_be_market(tmp_path):
    source = _source(tmp_path / "source", synthetic=False)
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["provider"] = "unknown imported data"
    _write(source / "manifest.json", manifest)
    result = snapshot_provenance(source)
    assert result["data_origin"]["kind"] == "unknown" and "synthetic" not in result


def test_input_copy_preserves_verified_bytes_without_reparsing_the_panel(tmp_path, monkeypatch):
    from stockrank.posttraining import artifacts
    source = _source(tmp_path / "source", synthetic=True)
    panel = _panel(tmp_path / "panel", source, embedded=True, declared=True)
    run, final = tmp_path / "run", tmp_path / "final"
    monkeypatch.setattr(artifacts, "load_panel", lambda *a: pytest.fail("Copy reparsed the full panel"))
    copy_panel_inputs(panel, run / "inputs")
    copy_retained_panel_inputs(run, final / "inputs")
    assert sha256_file(panel / "panel.csv") == sha256_file(final / "inputs/panel.csv")


def test_bound_path_can_reuse_a_verified_inventory_without_json_reload(tmp_path, monkeypatch):
    from stockrank.posttraining import artifacts
    (tmp_path / "registered.txt").write_text("retained artifact")
    manifest = {"files": {"registered.txt": sha256_file(tmp_path / "registered.txt")}}
    _write(tmp_path / "manifest.json", manifest)
    expected = artifacts.bound_path(tmp_path, "registered.txt")
    monkeypatch.setattr(artifacts, "read_json", lambda *a: pytest.fail("Repeated inventory decode"))
    assert artifacts.bound_path(tmp_path, "registered.txt", manifest=manifest) == expected
    with pytest.raises(ValueError, match="covered"):
        artifacts.bound_path(tmp_path, "unregistered.txt", manifest=manifest)


@pytest.mark.parametrize("origin,teaching", [("synthetic", False), ("market", True), ("unknown", False)])
def test_new_training_rejects_unknown_or_mixed_modes_before_fitting(tmp_path, monkeypatch, origin, teaching):
    from stockrank.posttraining import runner
    source = None if origin == "unknown" else _source(tmp_path / "source", synthetic=origin == "synthetic")
    panel = _panel(tmp_path / "panel", source, embedded=source is not None)
    monkeypatch.setattr(runner, "fit_reference", lambda *a: pytest.fail("Source gate must precede training"))
    output = tmp_path / "never-created"
    with pytest.raises(ValueError, match="provenance"):
        runner.run_posttraining(panel, output, teaching=teaching)
    assert not output.exists()
