"""Execution identity gates and measured receiving-machine provenance, offline."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from stockrank.cli import main
from stockrank.posttraining.artifacts import read_json, write_json
from stockrank.reproduction import compare, evaluate, freeze, holdout

from test_freeze import _freeze, _header, _write, source_pair


@pytest.mark.parametrize("origin", ["synthetic", "market"])
@pytest.mark.parametrize("field", ["git_commit", "lock_sha256"])
def test_two_missing_execution_identities_never_count_as_same_version(monkeypatch, origin, field):
    producer = freeze._producer_record()
    producer[field] = None
    header = {"artifact_type": freeze.FREEZE_KIND, "schema_version": 1,
              "status": "completed", "origin": origin, "holdout_accessed": False,
              "producer": producer}
    monkeypatch.setattr(freeze, "_producer_record", lambda: deepcopy(producer))
    with pytest.raises(ValueError, match="Incomplete execution identity.*" + field):
        freeze.require_frozen_runtime(header)


@pytest.mark.parametrize("field", ["git_commit", "lock_sha256"])
def test_new_freeze_refuses_missing_identity_before_reading_sources(tmp_path, monkeypatch, field):
    producer = freeze._producer_record()
    producer[field] = None
    monkeypatch.setattr(freeze, "_producer_record", lambda: producer)
    with pytest.raises(ValueError, match="Incomplete execution identity"):
        freeze.freeze_protocol(tmp_path / "missing-main", tmp_path / "missing-extension",
                               tmp_path / "output", holdout_access_status="unknown")
    assert not (tmp_path / "output").exists()


def test_historical_missing_git_and_lock_remain_read_only_verifiable(source_pair, tmp_path, monkeypatch):
    artifact = _freeze(source_pair(), tmp_path / "freezes")
    record = read_json(artifact / "freeze_record.json")
    record["producer"].update(git_commit=None, lock_sha256=None)
    _write(artifact / "freeze_record.json", record)
    evidence, _, _ = freeze._development(artifact / "inputs/mainline_validation",
                                        artifact / "inputs/extension_validation")
    protocol = yaml.safe_load((artifact / "frozen_protocol.yaml").read_text())
    header = freeze._freeze_header(evidence, protocol, record)
    _header(artifact, {**header, "artifact_type": freeze.FREEZE_KIND, "schema_version": 1})
    monkeypatch.setattr(freeze, "_producer_record", lambda: pytest.fail("Historical verification queried host identity"))
    checked = freeze.verify_freeze(artifact)
    assert checked["producer"]["git_commit"] is checked["producer"]["lock_sha256"] is None


def _headers(producer):
    return {name: ({"producer": deepcopy(producer)} if name != "holdout" else {})
            for name in compare.PARTS}


def _change(producer, field):
    if field == "source_sha256":
        producer[field]["reproduction/compare.py"] = "f" * 64
    elif field == "source_added":
        producer["source_sha256"]["unregistered.py"] = "f" * 64
    elif field == "source_missing":
        del producer["source_sha256"]["reproduction/compare.py"]
    elif field == "dependencies":
        producer[field]["numpy"] = "diagnostic-version"
    elif field == "dependency_missing":
        del producer["dependencies"]["matplotlib"]
    elif field == "git_commit":
        producer[field] = "f" * 40
    elif field == "lock_sha256":
        producer[field] = "f" * 64
    else:
        producer[field] = "diagnostic-python"


@pytest.mark.parametrize("side", ["candidate", "receiving"])
@pytest.mark.parametrize("field", ["source_sha256", "source_added", "source_missing", "git_commit",
                                   "lock_sha256", "python", "dependencies", "dependency_missing"])
def test_archive_and_real_receiving_drift_require_explicit_diagnostic(side, field):
    producer = freeze._producer_record()
    left, right, receiving = _headers(producer), _headers(producer), deepcopy(producer)
    _change(right["freeze"]["producer"] if side == "candidate" else receiving, field)
    with pytest.raises(ValueError, match="Same-version reproduction.*allow-version-drift"):
        compare._environment_audit(left, right, receiving, allow_version_drift=False)
    audit = compare._environment_audit(left, right, receiving, allow_version_drift=True)
    assert not audit["same_version_identities"] and not audit["same_version_reproduction"]
    assert any(audit["differences"].values())
    assert audit["archived_producers"]["reference"]["freeze"] == producer


def test_same_missing_identity_cannot_make_formal_comparison_but_stays_explicit_diagnostic():
    producer = freeze._producer_record()
    producer.update(git_commit=None, lock_sha256=None)
    left, right = _headers(producer), _headers(producer)
    with pytest.raises(ValueError, match="Incomplete execution identity"):
        compare._environment_audit(left, right, producer, allow_version_drift=False)
    audit = compare._environment_audit(left, right, producer, allow_version_drift=True)
    assert set(audit["incomplete_identities"]) == {
        "reference", "candidate", "receiving", "reference_binding", "reference_test",
        "candidate_binding", "candidate_test"}
    assert not audit["same_version_reproduction"]


def test_expected_hardware_variation_is_recorded_without_changing_version_scope():
    producer = freeze._producer_record()
    receiving = deepcopy(producer)
    receiving.update(machine="other-architecture", blas=[{"internal_api": "other-blas"}],
                     thread_environment={"OMP_NUM_THREADS": "7"})
    audit = compare._environment_audit(_headers(producer), _headers(producer), receiving,
                                     allow_version_drift=False)
    assert audit["same_version_reproduction"] and not any(audit["differences"].values())
    diagnostic = compare._environment_audit(_headers(producer), _headers(producer), receiving,
                                           allow_version_drift=True)
    assert diagnostic["same_version_identities"] and not diagnostic["same_version_reproduction"]
    with pytest.raises(ValueError, match="boolean"):
        compare._environment_audit(_headers(producer), _headers(producer), receiving,
                                  allow_version_drift="false")


def test_actual_receiver_is_also_compared_to_binding_and_test_producers():
    producer = freeze._producer_record()
    left, right = _headers(producer), _headers(producer)
    left["binding"]["producer"] = deepcopy(producer)
    right["test"]["producer"] = deepcopy(producer)
    right["test"]["producer"]["dependencies"]["numpy"] = "other-version"
    with pytest.raises(ValueError, match="dependencies.numpy"):
        compare._environment_audit(left, right, producer, allow_version_drift=False)
    audit = compare._environment_audit(left, right, producer, allow_version_drift=True)
    assert audit["differences"]["candidate_test_receiving"] == [
        {"field": "dependencies.numpy", "recorded": "other-version",
         "compared": producer["dependencies"]["numpy"]}]


@pytest.mark.parametrize("kind", ["binding", "test"])
def test_absent_archived_producer_is_unknown_not_matching(kind):
    producer = freeze._producer_record()
    left, right = _headers(producer), _headers(producer)
    right[kind].pop("producer")
    with pytest.raises(ValueError, match="candidate_" + kind):
        compare._environment_audit(left, right, producer, allow_version_drift=False)
    audit = compare._environment_audit(left, right, producer, allow_version_drift=True)
    assert "candidate_" + kind in audit["incomplete_identities"]
    assert not audit["same_version_reproduction"]


@pytest.fixture
def comparison_inputs(tmp_path, monkeypatch):
    """Small output transaction fixture; upstream model verification is isolated."""
    producer = freeze._producer_record()
    paths = {name: tmp_path / "retained" / name for name in compare.PARTS}
    headers = {name: {"producer": deepcopy(producer)} for name in compare.PARTS}
    headers["freeze"].update({key: "synthetic-boundary-fixture" for key in (
        "rules_sha256", "development_panel_sha256", "development_snapshot_manifest_sha256", "universe_sha256")})
    headers["freeze"].update(origin="synthetic", holdout_access_status="unknown")
    headers["binding"].update({family + "_models_manifest_sha256": "same-weights" for family in compare.FAMILIES})
    headers["holdout"]["source_snapshot_manifest_sha256"] = "same-test-snapshot"
    for kind, path in paths.items():
        write_json(path / "manifest.json", headers[kind])
    for family in compare.FAMILIES:
        write_json(paths["freeze"] / "inputs" / (family + "_validation") / "manifest.json", {"elapsed_seconds": 1.})
        write_json(paths["binding"] / "models" / family / "manifest.json", {"elapsed_seconds": 2.})
    panel = pd.DataFrame({"row_id": range(50), "ticker": [f"SYN{i:02}" for i in range(50)],
                          "signal_session": "2024-01-05"})
    predictions = panel[["row_id"]].assign(specification="R3", seed=None, eligible=True,
                                           score_norm=np.arange(50) / 1000,
                                           y_pred_return=np.arange(50) / 1000)
    for family in compare.FAMILIES:
        folder = paths["test"] / family
        folder.mkdir()
        predictions.to_csv(folder / "predictions.csv", index=False)
    protocol = {"selected": {family: {"fixture": {"parameter": 1}} for family in compare.FAMILIES}}
    monkeypatch.setattr(compare, "_read_run", lambda run: (paths, deepcopy(headers), protocol))
    monkeypatch.setattr(compare, "_producer_record", lambda: deepcopy(producer))
    monkeypatch.setattr(holdout, "load_holdout_panel", lambda _: panel)
    calls = []
    def forward(*_):
        calls.append("local_forward")
        return {family: predictions.copy() for family in compare.FAMILIES}
    monkeypatch.setattr(evaluate, "predict_fixed", forward)
    return paths, headers, producer, calls


def test_compare_publishes_actual_receiving_identity_and_measured_forward(comparison_inputs, tmp_path):
    paths, _, producer, calls = comparison_inputs
    result = compare.compare_reproduction(paths, paths, tmp_path / "output", mode="reload")
    report = read_json(result / "reproduction_diff.json")
    assert calls == ["local_forward"]
    assert report["receiving_environment"] == producer
    assert report["environment_comparison"]["same_version_reproduction"]
    assert report["same_version_reproduction"]
    assert report["interpretation"] == "same_checkpoint_local_forward"
    assert all(row["returns_outside_tolerance"] == 0 for row in report["forward"].values())


def test_diagnostic_still_executes_loader_and_never_claims_same_version(comparison_inputs, tmp_path, monkeypatch):
    paths, _, producer, calls = comparison_inputs
    _change(producer, "source_sha256")
    with pytest.raises(ValueError, match="Same-version reproduction"):
        compare.compare_reproduction(paths, paths, tmp_path / "strict", mode="reload")
    assert not calls and not (tmp_path / "strict").exists()
    result = compare.compare_reproduction(paths, paths, tmp_path / "diagnostic", mode="reload",
                                         allow_version_drift=True)
    report = read_json(result / "reproduction_diff.json")
    assert calls == ["local_forward"]
    assert not report["same_version_reproduction"]
    assert report["interpretation"] == "cross_version_diagnostic_same_checkpoint_local_forward"
    assert report["environment_comparison"]["differences"]["reference_receiving"]
    monkeypatch.setattr(evaluate, "predict_fixed", lambda *_: (_ for _ in ()).throw(ValueError("exact versions required")))
    with pytest.raises(ValueError, match="no comparison was published.*verify_test_evidence"):
        compare.compare_reproduction(paths, paths, tmp_path / "incompatible", mode="reload",
                                     allow_version_drift=True)
    assert not (tmp_path / "incompatible").exists()


def test_mid_comparison_source_change_cannot_publish_old_identity(comparison_inputs, tmp_path, monkeypatch):
    paths, _, producer, _ = comparison_inputs
    calls = 0
    def identity():
        nonlocal calls
        calls += 1
        result = deepcopy(producer)
        if calls > 1:
            _change(result, "source_sha256")
        return result
    monkeypatch.setattr(compare, "_producer_record", identity)
    with pytest.raises(ValueError, match="identity changed during"):
        compare.compare_reproduction(paths, paths, tmp_path / "interrupted", mode="reload")
    assert not list((tmp_path / "interrupted").iterdir())


def test_cli_requires_explicit_version_diagnostic_flag(tmp_path, monkeypatch):
    descriptor = tmp_path / "run.json"
    write_json(descriptor, {name: name for name in compare.PARTS})
    received = []
    def capture(*args, **kwargs):
        received.append(kwargs)
        return Path(args[2]) / "comparison"
    monkeypatch.setattr(compare, "compare_reproduction", capture)
    arguments = ["compare-reproduction", "--reference", str(descriptor), "--candidate", str(descriptor),
                 "--mode", "reload", "--output", str(tmp_path / "results")]
    assert main(arguments) == main([*arguments, "--allow-version-drift"]) == 0
    assert [row["allow_version_drift"] for row in received] == [False, True]
