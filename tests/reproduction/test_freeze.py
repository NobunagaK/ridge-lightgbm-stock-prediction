"""Joint-freeze contracts, with the expensive upstream numerical replay isolated.

These fixtures are explicitly fabricated boundary inputs. The complete teaching
workflow exercises genuine 192-fit/144-curve upstream artifacts separately.
"""

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import socket

import pytest
import yaml

from stockrank.data import sha256_file
from stockrank.features import FEATURE_GROUPS
from stockrank.models import candidate_grid
from stockrank.panel import SOURCE_MANIFEST_NAME
from stockrank.posttraining.artifacts import read_json, write_json
from stockrank.posttraining.protocol import METHODS, configurations, posttraining_plan, steps
from stockrank.reproduction import freeze


def _write(path, value):
    path = Path(path)
    if path.exists():
        path.chmod(0o644)
    write_json(path, value)


def _header(root, values):
    values = deepcopy(values)
    values["files"] = {p.relative_to(root).as_posix(): sha256_file(p) for p in root.rglob("*")
                       if p.is_file() and p != root / "manifest.json"}
    _write(root / "manifest.json", values)
    return values


def _rehash(root):
    return _header(root, read_json(root / "manifest.json"))


@pytest.fixture
def source_pair(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Rule freezing and model binding must not fit or access the network")
    monkeypatch.setattr(socket, "create_connection", forbidden)
    from sklearn.linear_model import Ridge
    from lightgbm import LGBMRegressor
    monkeypatch.setattr(Ridge, "fit", forbidden)
    monkeypatch.setattr(LGBMRegressor, "fit", forbidden)
    producer = freeze._producer_record()
    monkeypatch.setattr(freeze, "_producer_record", lambda: deepcopy(producer))
    # Integrity/source/policy/chronology checks remain real; only pre-existing
    # fitting-artifact replay is substituted in this focused unit suite.
    monkeypatch.setattr(freeze, "verify_selection", lambda path: read_json(Path(path) / "selection.json"))
    monkeypatch.setattr(freeze, "verify_posttraining", lambda path: read_json(Path(path) / "manifest.json"))
    monkeypatch.setattr(freeze, "verify_final_models", lambda path: read_json(Path(path) / "manifest.json"))
    monkeypatch.setattr(freeze, "verify_final_posttraining", lambda path: read_json(Path(path) / "manifest.json"))

    def make(*, origin="synthetic", mode=None, name="source"):
        mode = mode or ("teaching" if origin == "synthetic" else "research")
        parent = tmp_path / name
        main, extension = parent / "mainline", parent / "extension"
        main_inputs, extension_inputs = main / "inputs/folds", extension / "inputs"
        main_inputs.mkdir(parents=True)
        extension_inputs.mkdir(parents=True)
        snapshot = {"purpose": "development", "run_id": "synthetic-unit-snapshot",
                    "request": {"start": "2015-01-01", "end": "2024-01-01"},
                    "provider": "SYNTHETIC boundary fixture" if origin == "synthetic" else "Yahoo Finance via yfinance",
                    "synthetic": origin == "synthetic", "calendar": "XNYS",
                    "tickers_file_sha256": "a" * 64,
                    "tickers": {f"SYN{i:03d}": {} for i in range(50)}}
        for directory in (main_inputs, extension_inputs):
            write_json(directory / SOURCE_MANIFEST_NAME, snapshot)
            (directory / "panel.csv").write_text("boundary_fixture,not_a_fitted_model\n1,1\n")
            write_json(directory / "source_panel_manifest.json", {
                "purpose": "development_panel", "synthetic": origin == "synthetic",
                "source_snapshot": snapshot["run_id"],
                "source_manifest_sha256": sha256_file(directory / SOURCE_MANIFEST_NAME),
                "universe_sha256": "a" * 64,
                "files": {"panel.csv": sha256_file(directory / "panel.csv"),
                          SOURCE_MANIFEST_NAME: sha256_file(directory / SOURCE_MANIFEST_NAME)}})
        main_selection = {"status": "completed", "selected": {
            ("R" if model == "ridge" else "L") + group[1:]: {
                "model": model, "feature_group": group, **candidate_grid(model)[0]}
            for model in ("ridge", "lightgbm") for group in FEATURE_GROUPS}}
        extension_selection = {"status": "completed", "purpose": mode,
                               "selected": {method: {**configurations(method)[0],
                                                     "step": steps(method, teaching=mode == "teaching")[0]}
                                            for method in METHODS}}
        write_json(main / "selection.json", main_selection)
        write_json(extension / "selection.json", extension_selection)
        write_json(extension / "plan.json", posttraining_plan(teaching=mode == "teaching"))
        main_producer = {"source_sha256": {name: value for name, value in producer["source_sha256"].items()
                                          if "/" not in name},
                         "dependencies": {name: producer["dependencies"][name]
                                          for name in ("numpy", "pandas", "scikit-learn", "lightgbm")}}
        _header(main, {"purpose": "development_validation", "schema_version": 1,
                       "status": "completed", "holdout_accessed": False, **main_producer})
        _header(extension, {"purpose": "posttraining_development", "schema_version": 1,
                            "status": "completed", "holdout_accessed": False,
                            "mode": mode, "synthetic": origin == "synthetic", "provenance": producer})
        return main, extension, producer
    return make


def _freeze(pair, destination, status="untouched"):
    return freeze.freeze_protocol(pair[0], pair[1], destination, holdout_access_status=status)


def _finals(pair, parent, *, started=None):
    started = started or datetime.now(timezone.utc).isoformat()
    results = []
    for name, source in zip(("mainline", "extension"), pair[:2]):
        target = parent / name
        inputs = target / "inputs"
        inputs.mkdir(parents=True)
        original = source / ("inputs/folds" if name == "mainline" else "inputs")
        for filename in ("panel.csv", "source_panel_manifest.json", SOURCE_MANIFEST_NAME):
            shutil.copyfile(original / filename, inputs / filename)
        shutil.copyfile(source / "manifest.json", inputs / "source_validation_manifest.json")
        shutil.copyfile(source / "selection.json", inputs / "selection.json")
        header = {"schema_version": 1, "status": "completed", "holdout_accessed": False,
                  "final_models_fitted": True,
                  "source_validation_manifest_sha256": sha256_file(source / "manifest.json")}
        if name == "mainline":
            source_header = read_json(source / "manifest.json")
            header.update(purpose="final_models", created_utc=started,
                          source_sha256=source_header["source_sha256"], dependencies=source_header["dependencies"])
        else:
            source_header = read_json(source / "manifest.json")
            header.update(purpose="posttraining_final", mode=source_header["mode"],
                          synthetic=source_header["synthetic"], provenance=pair[2])
            write_json(target / "runtime/attempt.json", {"started_utc": started})
        _header(target, header)
        results.append(target)
    return results


@pytest.mark.parametrize("status", freeze.ACCESS_STATUSES)
def test_complete_rules_and_declaration_do_not_claim_synthetic_confirmation(source_pair, tmp_path, status):
    pair = source_pair()
    artifact = _freeze(pair, tmp_path / "freezes", status)
    header = freeze.verify_freeze(artifact)
    protocol = yaml.safe_load((artifact / "frozen_protocol.yaml").read_text())
    assert header["origin"] == "synthetic" and header["mode"] == "teaching"
    assert header["holdout_access_status"] == status and header["confirmation_eligible"] is False
    assert protocol["holdout_access"]["external_history_independently_attested"] is False
    rules = protocol["rules"]
    assert len(rules["mainline"]["validation_plan"]) == 192
    assert rules["extension"]["plan"]["curve_count"] == 144
    assert rules["extension"]["plan"]["ablation_count"] == 18
    assert rules["extension"]["final_seeds"] == [11, 29, 47, 71, 101]
    assert rules["backtest"]["cost_bps"] == [0, 10, 25]
    assert rules["evaluation"]["extension"]["confidence"] == .975
    assert rules["evaluation"]["extension"]["sensitivity_blocks"] == [4, 13]
    assert set(protocol["selected"]["mainline"]) == set(freeze.SPECIFICATIONS)
    assert set(protocol["selected"]["extension"]) == set(METHODS)
    assert header["rules_sha256"] == freeze._digest(rules)
    assert {"platform", "machine", "cpu", "thread_environment", "blas"} <= set(header["producer"])
    json.dumps(header, allow_nan=False)


def test_invalid_access_status_is_rejected_before_copying(source_pair, tmp_path):
    pair = source_pair()
    with pytest.raises(ValueError, match="holdout_access_status"):
        _freeze(pair, tmp_path / "out", "probably_untouched")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("filename", ["panel.csv", "source_panel_manifest.json"])
def test_different_development_inputs_cannot_be_jointly_frozen(source_pair, tmp_path, filename):
    pair = source_pair()
    path = pair[1] / "inputs" / filename
    path.write_bytes(path.read_bytes() + b"\n")
    _rehash(pair[1])
    with pytest.raises(ValueError, match="same development panel"):
        _freeze(pair, tmp_path / "out")


def test_missing_snapshot_evidence_and_incomplete_selection_are_refused(source_pair, tmp_path):
    pair = source_pair()
    for folder in (pair[0] / "inputs/folds", pair[1] / "inputs"):
        (folder / SOURCE_MANIFEST_NAME).unlink()
    for folder in pair[:2]:
        _rehash(folder)
    with pytest.raises(ValueError, match="snapshot manifest"):
        _freeze(pair, tmp_path / "out")
    pair = source_pair(name="second")
    selection = read_json(pair[1] / "selection.json")
    selection["selected"].pop("E-PG")
    _write(pair[1] / "selection.json", selection)
    _rehash(pair[1])
    with pytest.raises(ValueError, match="complete real"):
        _freeze(pair, tmp_path / "out")


def test_market_teaching_or_producer_drift_cannot_be_hidden(source_pair, tmp_path):
    pair = source_pair(origin="market", mode="teaching")
    with pytest.raises(ValueError, match="full research budget"):
        _freeze(pair, tmp_path / "out")
    pair = source_pair(origin="market", name="research")
    header = read_json(pair[0] / "manifest.json")
    header["source_sha256"]["models.py"] = "f" * 64
    _write(pair[0] / "manifest.json", header)
    with pytest.raises(ValueError, match="drift"):
        _freeze(pair, tmp_path / "out")


@pytest.mark.parametrize("status,eligible", [("untouched", True), ("unknown", False), ("accessed_exploratory", False)])
def test_market_access_declaration_controls_evidence_scope(source_pair, tmp_path, status, eligible):
    artifact = _freeze(source_pair(origin="market"), tmp_path / "out", status)
    header = freeze.verify_freeze(artifact)
    assert header["confirmation_eligible"] is eligible
    assert header["holdout_accessed"] is False


@pytest.mark.parametrize("mutation", ["rules", "winner", "header"])
def test_rehashing_changed_rules_winners_or_headers_does_not_verify(source_pair, tmp_path, mutation):
    artifact = _freeze(source_pair(), tmp_path / "out")
    if mutation == "header":
        manifest = read_json(artifact / "manifest.json")
        manifest["confirmation_eligible"] = True
        _write(artifact / "manifest.json", manifest)
    else:
        path = artifact / "frozen_protocol.yaml"
        protocol = yaml.safe_load(path.read_text())
        if mutation == "rules":
            protocol["rules"]["backtest"]["cost_bps"] = [0]
        else:
            protocol["selected"]["extension"]["E-PG"]["step"] = 999
        path.chmod(0o644)
        path.write_text(freeze._yaml(protocol))
        _rehash(artifact)
    with pytest.raises(ValueError, match="protocol|metadata"):
        freeze.verify_freeze(artifact)


def test_bind_after_actual_freeze_and_relocate_without_mutating_parent(source_pair, tmp_path, monkeypatch):
    pair = source_pair()
    artifact = _freeze(pair, tmp_path / "freezes")
    frozen_before = sha256_file(artifact / "manifest.json")
    finals = _finals(pair, tmp_path / "finals")
    binding = freeze.bind_final_models(artifact, *finals, tmp_path / "bindings")
    assert sha256_file(artifact / "manifest.json") == frozen_before
    moved_freeze, moved_binding = tmp_path / "moved-freeze", tmp_path / "moved-binding"
    shutil.copytree(artifact, moved_freeze)
    shutil.copytree(binding, moved_binding)
    monkeypatch.setattr(freeze, "_producer_record", lambda: pytest.fail("Replay consulted the current producer"))
    result = freeze.verify_binding(moved_freeze, moved_binding)
    assert result["freeze_manifest_sha256"] == frozen_before
    assert result["mainline_models_manifest_sha256"] == sha256_file(finals[0] / "manifest.json")
    assert result["extension_models_manifest_sha256"] == sha256_file(finals[1] / "manifest.json")
    assert len(result["extension_predictors"]) == 17
    assert not (binding / "inputs/freeze").exists()


def test_preexisting_final_packages_cannot_be_adopted_after_rule_freeze(source_pair, tmp_path):
    pair = source_pair()
    finals = _finals(pair, tmp_path / "old-finals")
    artifact = _freeze(pair, tmp_path / "freezes")
    with pytest.raises(ValueError, match="start after"):
        freeze.bind_final_models(artifact, *finals, tmp_path / "bindings")


@pytest.mark.parametrize("failure", ["wrong_selection", "missing_time", "code_drift", "failed"])
def test_binding_requires_immutable_chronology_identity_and_complete_models(source_pair, tmp_path, failure):
    pair = source_pair()
    artifact = _freeze(pair, tmp_path / "freezes")
    finals = _finals(pair, tmp_path / "finals")
    header = read_json(finals[1] / "manifest.json")
    if failure == "wrong_selection":
        header["source_validation_manifest_sha256"] = "f" * 64
    elif failure == "missing_time":
        _write(finals[1] / "runtime/attempt.json", {})
    elif failure == "code_drift":
        header["provenance"]["source_sha256"]["models.py"] = "f" * 64
    else:
        header["status"] = "failed"
    _header(finals[1], header)
    with pytest.raises(ValueError, match="frozen|timestamp|complete"):
        freeze.bind_final_models(artifact, *finals, tmp_path / "bindings")


def test_binding_parent_is_exact_not_just_an_equal_rule_digest(source_pair, tmp_path):
    pair = source_pair()
    first, second = _freeze(pair, tmp_path / "freezes"), _freeze(pair, tmp_path / "freezes")
    assert read_json(first / "manifest.json")["rules_sha256"] == read_json(second / "manifest.json")["rules_sha256"]
    finals = _finals(pair, tmp_path / "finals")
    binding = freeze.bind_final_models(first, *finals, tmp_path / "bindings")
    with pytest.raises(ValueError, match="binding differs"):
        freeze.verify_binding(second, binding)


def test_semantic_cache_rehashes_payloads_and_invalidates_for_rules(source_pair, tmp_path, monkeypatch):
    pair = source_pair()
    freeze._SELECTION_REPLAY_CACHE.clear()
    calls = {"main": 0, "extension": 0}
    def verify_main(path):
        calls["main"] += 1
        return read_json(Path(path) / "selection.json")
    def verify_extension(path):
        calls["extension"] += 1
        return read_json(Path(path) / "manifest.json")
    monkeypatch.setattr(freeze, "verify_selection", verify_main)
    monkeypatch.setattr(freeze, "verify_posttraining", verify_extension)
    artifact = _freeze(pair, tmp_path / "out")
    freeze.verify_freeze(artifact)
    assert calls == {"main": 1, "extension": 1}
    # Changing a payload while keeping its parent manifest cannot hit the cache.
    changed = pair[0] / "selection.json"
    changed.write_text(changed.read_text() + "\n")
    with pytest.raises(ValueError, match="SHA-256"):
        freeze._development(*pair[:2])
    _rehash(pair[0])
    freeze._development(*pair[:2])
    assert calls == {"main": 2, "extension": 2}
    rules = freeze._rules
    monkeypatch.setattr(freeze, "_rules", lambda mode: {**rules(mode), "new_test_policy": True})
    freeze._development(*pair[:2])
    assert calls == {"main": 3, "extension": 3}


def _runtime_header(origin):
    return {"artifact_type": freeze.FREEZE_KIND, "schema_version": 1, "status": "completed",
            "holdout_accessed": False, "origin": origin, "producer": freeze._producer_record()}


@pytest.mark.parametrize("origin", ["synthetic", "market"])
@pytest.mark.parametrize("change", ["source_changed", "source_added", "git_commit", "lock_sha256", "python",
                                   "dependencies", "yfinance", "matplotlib"])
def test_execution_gate_rejects_exact_runtime_drift_for_both_origins(monkeypatch, origin, change):
    header = _runtime_header(origin)
    current = deepcopy(header["producer"])
    if change == "source_changed":
        current["source_sha256"]["models.py"] = "f" * 64
    elif change == "source_added":
        current["source_sha256"]["unexpected_new_module.py"] = "f" * 64
    elif change == "git_commit":
        current[change] = "f" * 40
    elif change == "lock_sha256":
        current[change] = "f" * 64
    elif change in {"dependencies", "yfinance", "matplotlib"}:
        key = "numpy" if change == "dependencies" else change
        assert key in current["dependencies"]
        current["dependencies"][key] = "different-version"
    else:
        current[change] = "different-python"
    monkeypatch.setattr(freeze, "_producer_record", lambda: current)
    with pytest.raises(ValueError, match="Execution runtime differs"):
        freeze.require_frozen_runtime(header)


def test_execution_gate_allows_machine_observations_to_change_but_requires_producer(monkeypatch):
    header = _runtime_header("synthetic")
    current = deepcopy(header["producer"])
    current.update(platform="other-platform", machine="other-machine", cpu="other-cpu",
                   logical_cpu_count=999, thread_environment={"OMP_NUM_THREADS": "7"},
                   blas=[{"internal_api": "other-blas", "num_threads": 7}])
    monkeypatch.setattr(freeze, "_producer_record", lambda: current)
    assert freeze.require_frozen_runtime(header) is None
    header.pop("producer")
    with pytest.raises(ValueError, match="producer provenance"):
        freeze.require_frozen_runtime(header)


def test_mainline_confirmation_rules_are_frozen_separately_from_extension():
    rule = freeze._rules("research")["evaluation"]["mainline_confirmation"]
    assert rule == {"mean_difference_strictly_positive": True,
                    "interval_lower_strictly_positive": True, "confidence": .95,
                    "positive_entry_years": [2024, 2025],
                    "maximum_shared_coverage_loss_fraction": .05,
                    "requires_independent_eligible_test": True}
