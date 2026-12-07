"""Persistent workbench state with offline storage-only stand-ins for native calls."""

from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest

from notebooks import workbench_inputs as workflow
from stockrank.config import load_config
from stockrank.data import sha256_file, verify_snapshot


def _bundle(root, payload, **header):
    root.mkdir(parents=True, exist_ok=False)
    for name, raw in payload.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    header.update(schema_version=1, files={name: sha256_file(root / name) for name in payload})
    (root / "manifest.json").write_text(json.dumps(header))
    return root


@pytest.fixture
def inputs_fixture(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    shutil.copytree(Path(__file__).parents[1] / "configs", repo / "configs")
    run = tmp_path / "persistent-experiment"
    calls = {"download": [], "panel": [], "folds": []}
    statuses = ["checks_passed"]
    failures = set()

    def download(config, *, reuse=None, progress=None):
        calls["download"].append(reuse)
        directory = config.data_dir / "snapshots" / f"attempt-{len(calls['download'])}"
        if "kill-download" in failures:
            failures.remove("kill-download")
            directory.mkdir(parents=True)
            (directory / "raw.partial").write_text("unfinished, no native manifest")
            raise KeyboardInterrupt()
        status = statuses.pop(0) if statuses else "checks_passed"
        tickers = {ticker: {"audit": {"status": "checks_passed", "issues": []}} for ticker in config.tickers}
        if status == "download_or_audit_failed":
            tickers[config.tickers[0]] = {"error": "offline fixture download failure"}
        return _bundle(directory, {"raw.csv": b"offline storage fixture; not real quotes"},
                       purpose="development", run_id=directory.name, provider="Yahoo Finance via yfinance",
                       acquisition_backend="yfinance", request=config.request_parameters(), calendar=config.calendar,
                       config_sha256=sha256_file(config.source), tickers_file_sha256=sha256_file(config.tickers_file),
                       tickers=tickers, status=status,
                       reused_snapshot={"manifest_sha256": sha256_file(Path(reuse) / "manifest.json")} if reuse else None)

    def panel(snapshot, universe, metadata, output):
        calls["panel"].append(str(snapshot))
        directory = Path(output) / f"panel-{len(calls['panel'])}"
        if "fail-panel" in failures:
            failures.remove("fail-panel")
            directory.mkdir(parents=True)
            (directory / "panel.csv").write_text("incomplete")
            raise RuntimeError("offline panel interruption")
        source = verify_snapshot(snapshot)
        return _bundle(directory, {"panel.csv": b"offline-panel"}, purpose="development_panel",
                       source_manifest_sha256=sha256_file(Path(snapshot) / "manifest.json"),
                       source_snapshot=source["run_id"], universe_sha256=sha256_file(Path(universe)),
                       audit={"status": "checks_passed"})

    def folds(panel, output):
        calls["folds"].append(str(panel))
        return _bundle(Path(output) / f"folds-{len(calls['folds'])}", {"panel.csv": b"offline-panel"},
                       purpose="development_folds", source_panel_manifest_sha256=sha256_file(Path(panel) / "manifest.json"))

    monkeypatch.setattr(workflow, "prepare_data", download)
    monkeypatch.setattr(workflow, "build_panel", panel)
    monkeypatch.setattr(workflow, "prepare_folds", folds)
    monkeypatch.setattr(workflow, "verify_panel", verify_snapshot)
    monkeypatch.setattr(workflow, "verify_folds", verify_snapshot)
    return repo, run, calls, statuses, failures


def test_completed_inputs_are_fixed_reused_and_compatible_with_workbench_files(inputs_fixture):
    repo, run, calls, _, _ = inputs_fixture
    result = workflow.prepare_inputs(run, repo, "download")
    assert all(Path(result[key]).is_relative_to(run) for key in ("snapshot", "panel", "folds", "universe", "metadata"))
    assert json.loads((run / "inputs.json").read_text()) == result
    assert (run / "panel_path.txt").read_text() == result["panel"]
    assert (run / "folds_path.txt").read_text() == result["folds"]
    original = deepcopy(calls)
    assert workflow.prepare_inputs(run, repo, "download") == result
    assert calls == original
    assert json.loads((run / "input_state.json").read_text())["status"] == "completed"


def test_native_failed_snapshot_is_reused_instead_of_repeating_successful_tickers(inputs_fixture):
    repo, run, calls, statuses, _ = inputs_fixture
    statuses[:] = ["download_or_audit_failed", "checks_passed"]
    with pytest.raises(ValueError, match="review or retry"):
        workflow.prepare_inputs(run, repo, "download")
    failed = next((run / "data/snapshots").iterdir())
    original = (failed / "manifest.json").read_bytes()
    result = workflow.prepare_inputs(run, repo, "download")
    assert calls["download"] == [None, failed]
    assert (failed / "manifest.json").read_bytes() == original
    assert Path(result["snapshot"]) != failed


def test_unverifiable_hard_stop_is_retained_and_new_acquisition_is_explicit(inputs_fixture):
    repo, run, calls, _, failures = inputs_fixture
    failures.add("kill-download")
    with pytest.raises(KeyboardInterrupt):
        workflow.prepare_inputs(run, repo, "download")
    partial = run / "data/snapshots/attempt-1/raw.partial"
    workflow.prepare_inputs(run, repo, "download")
    assert partial.read_text() == "unfinished, no native manifest"
    assert calls["download"] == [None, None]
    events = json.loads((run / "input_state.json").read_text())["events"]
    assert any(e["event"] == "unfinished_directory_retained" for e in events)
    assert "incomplete directories cannot prove" in [e for e in events if e["event"] == "acquisition_started"][-1]["detail"]


def test_panel_failure_resumes_from_fixed_snapshot_without_network(inputs_fixture):
    repo, run, calls, _, failures = inputs_fixture
    failures.add("fail-panel")
    with pytest.raises(RuntimeError, match="panel interruption"):
        workflow.prepare_inputs(run, repo, "download")
    state = json.loads((run / "input_state.json").read_text())
    assert "snapshot" in state["paths"] and "panel" not in state["paths"]
    result = workflow.prepare_inputs(run, repo, "download")
    assert len(calls["download"]) == 1 and len(calls["panel"]) == 2
    assert result["snapshot"] == state["paths"]["snapshot"]
    assert (run / "panels/panel-1/panel.csv").read_text() == "incomplete"


def test_audit_review_never_retries_automatically(inputs_fixture):
    repo, run, calls, statuses, _ = inputs_fixture
    statuses[:] = ["review_required"]
    with pytest.raises(ValueError, match="review"):
        workflow.prepare_inputs(run, repo, "download")
    with pytest.raises(ValueError, match="audit review"):
        workflow.prepare_inputs(run, repo, "download")
    assert len(calls["download"]) == 1


def test_changed_mode_configuration_or_fixed_snapshot_is_rejected(inputs_fixture):
    repo, run, calls, _, _ = inputs_fixture
    result = workflow.prepare_inputs(run, repo, "download")
    with pytest.raises(ValueError, match="mode or frozen configuration"):
        workflow.prepare_inputs(run, repo, "synthetic")
    config = repo / "configs/development.yaml"
    original = config.read_bytes()
    config.write_bytes(original + b"\n# another configuration version\n")
    with pytest.raises(ValueError, match="configuration"):
        workflow.prepare_inputs(run, repo, "download")
    config.write_bytes(original)
    (Path(result["snapshot"]) / "raw.csv").write_text("changed")
    with pytest.raises(ValueError, match="SHA-256"):
        workflow.prepare_inputs(run, repo, "download")
    assert len(calls["download"]) == 1


def test_missing_fixed_snapshot_is_not_replaced(inputs_fixture):
    repo, run, calls, _, _ = inputs_fixture
    result = workflow.prepare_inputs(run, repo, "download")
    shutil.rmtree(result["snapshot"])
    with pytest.raises(FileNotFoundError):
        workflow.prepare_inputs(run, repo, "download")
    assert len(calls["download"]) == 1


def test_existing_snapshot_is_copied_to_persistent_run_and_never_downloaded(inputs_fixture):
    repo, run, calls, _, _ = inputs_fixture
    first = workflow.prepare_inputs(run, repo, "download")
    local_snapshot = Path(first["snapshot"])
    new_run = run.parent / "existing-experiment"
    original = deepcopy(calls["download"])
    result = workflow.prepare_inputs(new_run, repo, "existing", str(local_snapshot))
    assert Path(result["snapshot"]).is_relative_to(new_run)
    assert result["snapshot"] != str(local_snapshot)
    shutil.rmtree(local_snapshot)
    assert workflow.prepare_inputs(new_run, repo, "existing") == result
    assert calls["download"] == original


def test_existing_without_snapshot_never_falls_back_to_download(inputs_fixture):
    repo, run, calls, _, _ = inputs_fixture
    with pytest.raises(ValueError, match="never downloads"):
        workflow.prepare_inputs(run, repo, "existing")
    assert calls["download"] == []


def test_native_synthetic_pipeline_reuses_verified_outputs_without_regeneration(tmp_path, monkeypatch):
    import socket
    from stockrank.folds import verify_folds
    from stockrank.panel import snapshot_provenance
    from notebooks import support

    def offline(*args, **kwargs):
        pytest.fail("Persistent synthetic workbench attempted a network request")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    repo = Path(__file__).parents[1]
    root = tmp_path / "persistent-synthetic"
    result = workflow.prepare_inputs(root, repo, "synthetic")
    assert result["synthetic"] is True
    assert result["data_origin"]["kind"] == "synthetic"
    assert snapshot_provenance(result["snapshot"])["status"] == "checks_passed"
    assert verify_folds(result["folds"])["source_panel_manifest_sha256"] == sha256_file(Path(result["panel"]) / "manifest.json")
    monkeypatch.setattr(support, "create_synthetic_inputs", offline)
    assert workflow.prepare_inputs(root, repo, "synthetic") == result


def test_completed_native_snapshot_is_adopted_after_stop_before_state_commit(inputs_fixture, monkeypatch):
    repo, run, calls, _, _ = inputs_fixture
    original = workflow.prepare_data

    def stopped_after_native_completion(*args, **kwargs):
        original(*args, **kwargs)
        raise KeyboardInterrupt()

    monkeypatch.setattr(workflow, "prepare_data", stopped_after_native_completion)
    with pytest.raises(KeyboardInterrupt):
        workflow.prepare_inputs(run, repo, "download")
    completed = next((run / "data/snapshots").iterdir())
    assert verify_snapshot(completed)["status"] == "checks_passed"
    monkeypatch.setattr(workflow, "prepare_data", original)
    result = workflow.prepare_inputs(run, repo, "download")
    assert result["snapshot"] == str(completed)
    assert len(calls["download"]) == 1
