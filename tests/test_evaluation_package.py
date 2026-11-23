"""Packaging/replay fault tests with a verified-input stub and actual statistics.

Upstream model fitting is deliberately absent here; adapter integration tests
separately establish how genuine frozen packages become EvaluationInput.
"""

from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

from stockrank.cli import main
from stockrank.evaluation import runner
from stockrank.evaluation.adapters import EvaluationInput
from stockrank.evaluation.statistics import MAIN_SPECIFICATIONS
from stockrank.posttraining.protocol import CONTROLS, METHODS, DEVELOPMENT_SEEDS, FINAL_SEEDS


def _write(path, value):
    if path.exists():
        path.chmod(0o644)
    path.write_text(json.dumps(value, allow_nan=False, sort_keys=True) + "\n")


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _snapshot(path):
    return {p.relative_to(path).as_posix(): _digest(p) for p in path.rglob("*") if p.is_file()}


@pytest.fixture
def input_factory(tmp_path, monkeypatch):
    """Stub only upstream verification; exercise the real calculation and exporter."""
    def source(family="mainline", kind="predictions"):
        root = tmp_path / (family + "-" + kind)
        root.mkdir()
        _write(root / "fixture.json", {"weeks": 6, "stocks": 40})
        _write(root / "manifest.json", {
            "purpose": runner._SOURCE_TYPES[(family, kind)], "status": "completed",
            "holdout_accessed": False, "files": {"fixture.json": _digest(root / "fixture.json")},
        })
        return root

    def read_verified(family, kind, path):
        path = Path(path)
        manifest = json.loads((path / "manifest.json").read_text())
        for name, expected in manifest["files"].items():
            if _digest(path / name) != expected:
                raise ValueError("Synthetic upstream payload SHA-256 mismatch")
        fixture = json.loads((path / "fixture.json").read_text())
        dates = pd.date_range("2020-01-03", periods=fixture["weeks"], freq="7D")
        pieces = []
        for date in dates:
            count = fixture["stocks"]
            pieces.append(pd.DataFrame({
                "row_id": [f"SYN{i:02}|{date.date()}" for i in range(count)],
                "ticker": [f"SYN{i:02}" for i in range(count)], "signal_session": date,
                "eligible": True, "ranking_eligible": True, "eligible_count": count,
                "label": np.arange(count, dtype=float) / count,
                "label_available": True, "supervised_eligible": True, "label_reason": "",
            }))
        panel = pd.concat(pieces, ignore_index=True)
        purpose = "in_sample" if kind == "predictions" else "development_validation"
        seeds = FINAL_SEEDS if kind == "predictions" else DEVELOPMENT_SEEDS
        roster = ([(name, None) for name in MAIN_SPECIFICATIONS] if family == "mainline" else
                  [(name, None) for name in CONTROLS] + [(name, seed) for name in METHODS for seed in seeds])
        frames = []
        for spec, seed in roster:
            scores = np.zeros(len(panel)) if spec == "B0" else panel.label.to_numpy()
            frames.append(pd.DataFrame({
                "row_id": panel.row_id, "specification": spec, "seed": seed,
                "score_norm": scores, "y_pred_return": np.nan if spec == "B1" else scores,
                "eligible": True, "status": "ok",
            }))
        return EvaluationInput(panel, pd.concat(frames, ignore_index=True),
                               pd.DataFrame({"signal_session": dates, "entry_year": 2020}),
                               purpose, "synthetic", {"fixture": "verified_input_without_fitting"})

    monkeypatch.setattr(runner, "load_evaluation_input", read_verified)
    return source


@pytest.mark.parametrize("family,kind", [("mainline", "predictions"), ("mainline", "validation"),
                                         ("posttraining", "predictions"), ("posttraining", "validation")])
def test_package_moves_and_replays_without_original_source_or_any_fit(input_factory, tmp_path, monkeypatch, family, kind):
    from sklearn.linear_model import Ridge
    from lightgbm import LGBMRegressor
    from stockrank.preprocessing import FoldPreprocessor

    def forbidden(*args, **kwargs):
        pytest.fail("Evaluation must not fit any estimator or preprocessor")

    monkeypatch.setattr(Ridge, "fit", forbidden)
    monkeypatch.setattr(LGBMRegressor, "fit", forbidden)
    monkeypatch.setattr(FoldPreprocessor, "fit", forbidden)
    source = input_factory(family, kind)
    before = _snapshot(source)
    package = runner.run_evaluation(family, kind, source, tmp_path / "output")
    assert _snapshot(source) == before
    saved = runner.verify_evaluation(family, package)
    assert saved["purpose"] == ("in_sample" if kind == "predictions" else "development_validation")
    assert saved["origin"] == "synthetic" and saved["status"] == "completed"
    assert saved["holdout_accessed"] is saved["models_fitted"] is False
    assert saved["selected_on_reported_validation_folds"] is (kind == "validation")
    assert saved["evaluation_calendar_overlaps_selection_years"] is True
    assert (package / "seed_breakdown.json").exists() is (family == "posttraining")
    assert (package / "method_weekly_metrics.csv").exists() is (family == "posttraining")
    assert all(not p.stat().st_mode & 0o222 for p in package.rglob("*") if p.is_file())
    assert package.stat().st_mode & 0o111
    moved = tmp_path / "moved-report"
    shutil.move(package, moved)
    shutil.rmtree(source)
    before_replay = _snapshot(moved)
    assert runner.verify_evaluation(family, moved) == saved
    assert _snapshot(moved) == before_replay


@pytest.mark.parametrize("target", ["weekly_metrics.csv", "paired_differences.csv", "summary.json", "bootstrap_results.json"])
def test_modified_report_rejected_even_after_outer_digest_is_updated(input_factory, tmp_path, target):
    source = input_factory()
    package = runner.run_evaluation("mainline", "predictions", source, tmp_path / "output")
    path = package / target
    path.chmod(0o644)
    path.write_bytes(path.read_bytes() + b" \n")
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"][target] = _digest(path)
    _write(manifest_path, manifest)
    with pytest.raises(ValueError, match="replay disagrees"):
        runner.verify_evaluation("mainline", package)


def test_retained_source_changes_rejected_even_after_outer_digest_is_updated(input_factory, tmp_path):
    package = runner.run_evaluation("mainline", "predictions", input_factory(), tmp_path / "output")
    source = package / "inputs/source/fixture.json"
    _write(source, {"weeks": 7, "stocks": 40})
    manifest_path = package / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["inputs/source/fixture.json"] = _digest(source)
    _write(manifest_path, manifest)
    with pytest.raises(ValueError, match="SHA-256"):
        runner.verify_evaluation("mainline", package)


@pytest.mark.parametrize("failure", [ValueError("synthetic scoring error"), KeyboardInterrupt("synthetic interrupt")])
def test_calculation_failure_never_publishes_a_partial_package(input_factory, tmp_path, monkeypatch, failure):
    source = input_factory()
    before = _snapshot(source)
    output = tmp_path / "output"

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(runner, "analyze", fail)
    with pytest.raises(type(failure)):
        runner.run_evaluation("mainline", "predictions", source, output)
    assert list(output.iterdir()) == []
    assert _snapshot(source) == before


def test_rename_failure_cleans_readonly_staging_and_keeps_original_input(input_factory, tmp_path, monkeypatch):
    source = input_factory()
    before = _snapshot(source)
    original = Path.rename

    def failed_rename(self, destination):
        if self.name == "package":
            raise OSError("synthetic final publication failure")
        return original(self, destination)

    monkeypatch.setattr(Path, "rename", failed_rename)
    output = tmp_path / "output"
    with pytest.raises(OSError, match="publication failure"):
        runner.run_evaluation("mainline", "predictions", source, output)
    assert list(output.iterdir()) == []
    assert _snapshot(source) == before


def test_extra_files_and_symlinks_are_rejected_before_copying(input_factory, tmp_path):
    source = input_factory()
    (source / "unregistered.txt").write_text("must not enter evidence")
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="inventory"):
        runner.run_evaluation("mainline", "predictions", source, output)
    assert not output.exists()
    (source / "unregistered.txt").unlink()
    original = source / "fixture.json"
    external = tmp_path / "external.json"
    original.rename(external)
    original.symlink_to(external)
    with pytest.raises(ValueError, match="regular"):
        runner.run_evaluation("mainline", "predictions", source, output)
    assert not output.exists()


def test_output_inside_input_and_wrong_family_are_rejected(input_factory, tmp_path):
    source = input_factory()
    before = _snapshot(source)
    with pytest.raises(ValueError, match="outside"):
        runner.run_evaluation("mainline", "predictions", source, source / "nested")
    with pytest.raises(ValueError, match="specified kind"):
        runner.run_evaluation("posttraining", "predictions", source, tmp_path / "output")
    assert _snapshot(source) == before


def test_invalid_producer_source_provenance_is_not_accepted_as_verified(input_factory, tmp_path):
    package = runner.run_evaluation("mainline", "predictions", input_factory(), tmp_path / "output")
    path = package / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["producer"] = {"source_sha256": {"fake": "not-a-sha256"}, "dependencies": {"fake": "x"}}
    _write(path, manifest)
    with pytest.raises(ValueError, match="[Pp]roducer|[Pp]rovenance"):
        runner.verify_evaluation("mainline", package)


def test_cli_requires_exactly_one_verified_source_and_has_no_test_switch(input_factory, tmp_path, capsys):
    source = input_factory()
    for options in ([], ["--predictions", str(source), "--validation", str(source)], ["--test"]):
        with pytest.raises(SystemExit) as rejected:
            main(["evaluate-mainline", *options])
        assert rejected.value.code == 2
    output = tmp_path / "reports"
    assert main(["evaluate-mainline", "--predictions", str(source), "--output-dir", str(output)]) == 0
    package, = output.iterdir()
    assert main(["verify-evaluation-mainline", "--evaluation", str(package)]) == 0
    assert "Evaluation saved:" in capsys.readouterr().out
    assert main(["verify-evaluation-posttraining", "--evaluation", str(package)]) == 1


def test_changed_manifest_during_copy_aborts_before_scoring(input_factory, tmp_path, monkeypatch):
    source = input_factory()
    original = shutil.copytree
    before = _snapshot(source)

    def copy_different_snapshot(origin, retained, **kwargs):
        result = original(origin, retained, **kwargs)
        retained = Path(retained)
        _write(retained / "fixture.json", {"weeks": 8, "stocks": 40})
        header = json.loads((retained / "manifest.json").read_text())
        header["files"]["fixture.json"] = _digest(retained / "fixture.json")
        _write(retained / "manifest.json", header)
        return result

    monkeypatch.setattr(runner.shutil, "copytree", copy_different_snapshot)
    monkeypatch.setattr(runner, "_calculate", lambda *args: pytest.fail("Changed snapshot must not be scored"))
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="manifest changed"):
        runner.run_evaluation("mainline", "predictions", source, output)
    assert list(output.iterdir()) == []
    assert _snapshot(source) == before
