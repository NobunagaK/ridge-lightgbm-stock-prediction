"""Offline orchestration tests; tiny byte fixtures are not fitted experiments."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from notebooks import development_validation as workflow
from stockrank.data import sha256_file
from stockrank.features import FEATURE_GROUPS


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def forbidden(*args, **kwargs):
    pytest.fail("This action must not fit models or access the network")


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    """Use real manifest hashes while replacing costly row/model verification."""
    snapshot, panel, folds = (tmp_path / name for name in ("snapshot", "panel", "folds"))
    for path in (snapshot, panel, folds):
        path.mkdir()
    (snapshot / "fixture.txt").write_text("offline identity test, not market observations\n")
    source = {
        "schema_version": 1, "run_id": "test-source", "purpose": "development",
        "provider": "Yahoo Finance via yfinance", "status": "checks_passed", "calendar": "XNYS",
        "request": {"start": "2015-01-01", "end": "2024-01-01"},
        "tickers_file_sha256": "1" * 64,
        "tickers": {f"TEST{i}": {} for i in range(50)},
        "files": {"fixture.txt": sha256_file(snapshot / "fixture.txt")},
    }
    write_json(snapshot / "manifest.json", source)
    (panel / "panel.csv").write_text("fixture\n1\n")
    write_json(panel / "manifest.json", {
        "schema_version": 1, "purpose": "development_panel", "created_utc": "original",
        "source_snapshot": source["run_id"], "source_manifest_sha256": sha256_file(snapshot / "manifest.json"),
        "universe_sha256": source["tickers_file_sha256"], "feature_groups": FEATURE_GROUPS,
        "audit": {"status": "checks_passed", "rows": 1},
        "files": {"panel.csv": sha256_file(panel / "panel.csv")},
    })
    shutil.copyfile(panel / "manifest.json", folds / "source_panel_manifest.json")
    shutil.copyfile(panel / "panel.csv", folds / "panel.csv")
    fold_manifest = {
        "purpose": "development_folds", "holdout_accessed": False,
        "source_panel_manifest_sha256": sha256_file(panel / "manifest.json"),
        "source_panel_csv_sha256": sha256_file(panel / "panel.csv"),
    }
    write_json(folds / "manifest.json", fold_manifest)
    calls = []

    def verify(name):
        def operation(path):
            calls.append((name, Path(path)))
            return json.loads((Path(path) / "manifest.json").read_text())
        return operation

    monkeypatch.setattr(workflow, "load_panel", lambda path: ["row parsing is stubbed"])
    monkeypatch.setattr(workflow, "verify_folds", verify("folds"))
    monkeypatch.setattr(workflow, "verify_validation", verify("mainline"))
    monkeypatch.setattr(workflow, "verify_posttraining", verify("posttraining"))
    monkeypatch.setattr(workflow, "verify_selection", lambda path: calls.append(("selection", Path(path))))
    monkeypatch.setattr(workflow, "run_validation", forbidden)
    monkeypatch.setattr(workflow, "run_posttraining", forbidden)
    monkeypatch.setattr("stockrank.data.yf.download", forbidden)
    monkeypatch.setattr("stockrank.data.requests.Session.request", forbidden)
    return SimpleNamespace(snapshot=snapshot, panel=panel, folds=folds,
                           run=tmp_path / "session", calls=calls)


def arguments(inputs):
    return {"run_dir": inputs.run, "snapshot_dir": inputs.snapshot,
            "panel_dir": inputs.panel, "folds_dir": inputs.folds}


def package(inputs, method, *, status="completed", root=None):
    """Make only orchestration test bytes; production validators are spies above."""
    root = root or inputs.run / (method + "_validation") / "one-run"
    retained = root / "inputs" / ("folds" if method == "mainline" else "")
    retained.mkdir(parents=True)
    shutil.copyfile(inputs.panel / "panel.csv", retained / "panel.csv")
    shutil.copyfile(inputs.panel / "manifest.json", retained / "source_panel_manifest.json")
    if method == "mainline":
        shutil.copyfile(inputs.folds / "manifest.json", retained / "manifest.json")
    else:
        write_json(root / "run.json", {"test": "upstream resume verifies this header"})
    write_json(root / "manifest.json", {
        "status": status, "holdout_accessed": False, "mode": "research", "synthetic": False,
    })
    return root


@pytest.mark.parametrize("method", ["mainline", "posttraining"])
@pytest.mark.parametrize("action", ["run", "reuse"])
def test_completed_result_is_verified_without_fitting(inputs, method, action):
    root = package(inputs, method)
    extra = {"existing": root} if action == "reuse" else {}
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert workflow.develop(method, action, **arguments(inputs), **extra) == root
    assert (method, root) in inputs.calls
    assert (("selection", root) in inputs.calls) == (method == "mainline")
    assert all(path.read_bytes() == content for path, content in before.items())


@pytest.mark.parametrize("method", ["mainline", "posttraining"])
def test_new_run_delegates_once_then_reuses_verified_result(inputs, monkeypatch, method):
    executed = []

    def run(source, destination, **kwargs):
        executed.append((source, destination, kwargs))
        return package(inputs, method)

    monkeypatch.setattr(workflow, "run_validation" if method == "mainline" else "run_posttraining", run)
    result = workflow.develop(method, "run", **arguments(inputs))
    assert workflow.develop(method, "run", **arguments(inputs)) == result
    assert len(executed) == 1
    assert executed[0][0] == (inputs.folds if method == "mainline" else inputs.panel)
    if method == "posttraining":
        assert executed[0][2] == {"source_snapshot": inputs.snapshot}


@pytest.mark.parametrize("status", ["interrupted", None])
def test_extension_partial_run_uses_original_upstream_resume(inputs, monkeypatch, status):
    root = package(inputs, "posttraining", status="interrupted")
    if status is None:
        (root / "manifest.json").unlink()
    calls = []

    def resume(panel, destination, **kwargs):
        calls.append(kwargs)
        assert panel == inputs.panel
        assert kwargs == {"source_snapshot": inputs.snapshot, "resume": root}
        write_json(root / "manifest.json", {
            "status": "completed", "holdout_accessed": False, "mode": "research", "synthetic": False,
        })
        return root

    monkeypatch.setattr(workflow, "run_posttraining", resume)
    assert workflow.develop("posttraining", "run", **arguments(inputs)) == root
    assert len(calls) == 1


@pytest.mark.parametrize("method,status", [
    ("mainline", "failed"), ("mainline", "cancelled"), ("posttraining", "failed"),
])
def test_failed_runs_are_not_silently_restarted(inputs, method, status):
    package(inputs, method, status=status)
    with pytest.raises(ValueError, match="未完成|不支持自动恢复"):
        workflow.develop(method, "run", **arguments(inputs))


def test_ambiguous_run_directory_requires_explicit_choice(inputs):
    package(inputs, "mainline")
    (inputs.run / "mainline_validation" / "second-run").mkdir()
    with pytest.raises(ValueError, match="多个"):
        workflow.develop("mainline", "run", **arguments(inputs))


def test_reuse_rejects_parent_directory_or_incomplete_package(inputs):
    root = package(inputs, "mainline", status="cancelled")
    with pytest.raises(ValueError, match="单个验证包"):
        workflow.develop("mainline", "reuse", existing=root.parent, **arguments(inputs))
    with pytest.raises(ValueError, match="已完成"):
        workflow.develop("mainline", "reuse", existing=root, **arguments(inputs))


@pytest.mark.parametrize("method", ["mainline", "posttraining"])
def test_recreated_panel_manifest_is_not_the_original_input(inputs, method):
    root = package(inputs, method)
    original = deepcopy(json.loads((inputs.panel / "manifest.json").read_text()))
    recreated = {**original, "created_utc": "recreated same numerical rows"}
    write_json(inputs.panel / "manifest.json", recreated)
    fold_manifest = json.loads((inputs.folds / "manifest.json").read_text())
    fold_manifest["source_panel_manifest_sha256"] = sha256_file(inputs.panel / "manifest.json")
    write_json(inputs.folds / "manifest.json", fold_manifest)
    with pytest.raises(ValueError, match="原始输入 SHA-256"):
        workflow.develop(method, "reuse", existing=root, **arguments(inputs))


def test_recreated_folds_cannot_replace_original_folds(inputs):
    root = package(inputs, "mainline")
    manifest = json.loads((inputs.folds / "manifest.json").read_text())
    write_json(inputs.folds / "manifest.json", {**manifest, "created_utc": "different"})
    with pytest.raises(ValueError, match="原始输入 SHA-256"):
        workflow.develop("mainline", "reuse", existing=root, **arguments(inputs))


def test_different_verified_snapshot_cannot_reuse_old_panel(inputs):
    root = package(inputs, "mainline")
    path = inputs.snapshot / "manifest.json"
    manifest = json.loads(path.read_text())
    write_json(path, {**manifest, "run_id": "new-acquisition-with-the-same-request"})
    with pytest.raises(ValueError, match="snapshot manifest does not match"):
        workflow.develop("mainline", "reuse", existing=root, **arguments(inputs))


def test_teaching_extension_is_not_relabelled_as_research(inputs):
    root = package(inputs, "posttraining")
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    write_json(path, {**manifest, "mode": "teaching", "synthetic": True})
    before = path.read_bytes()
    with pytest.raises(ValueError, match="research 预算"):
        workflow.develop("posttraining", "reuse", existing=root, **arguments(inputs))
    assert path.read_bytes() == before


@pytest.mark.parametrize("change", [
    {"provider": "SYNTHETIC NumPy"}, {"provider": "unclassified"},
    {"purpose": "final_test"}, {"request": {"start": "2015-01-01", "end": "2026-01-01"}},
    {"status": "review_required"},
])
def test_only_audited_market_development_inputs_can_run(inputs, change):
    path = inputs.snapshot / "manifest.json"
    manifest = json.loads(path.read_text())
    write_json(path, {**manifest, **change})
    with pytest.raises(ValueError, match="market 开发快照"):
        workflow.develop("mainline", "run", **arguments(inputs))
    assert not inputs.run.exists()


def test_tampered_snapshot_is_rejected_before_dispatch(inputs):
    (inputs.snapshot / "fixture.txt").write_text("changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        workflow.develop("mainline", "run", **arguments(inputs))


def test_resume_preserves_upstream_code_and_environment_rejection(inputs, monkeypatch):
    package(inputs, "posttraining", status="interrupted")

    def reject(*args, **kwargs):
        raise ValueError("Resume requires the same protocol, source, code and environment")

    monkeypatch.setattr(workflow, "run_posttraining", reject)
    with pytest.raises(ValueError, match="same protocol, source, code and environment"):
        workflow.develop("posttraining", "run", **arguments(inputs))


def test_run_with_existing_path_and_reuse_without_path_are_rejected(inputs):
    with pytest.raises(ValueError, match="run 不接收"):
        workflow.develop("mainline", "run", existing=inputs.panel, **arguments(inputs))
    with pytest.raises(ValueError, match="reuse 需要"):
        workflow.develop("mainline", "reuse", **arguments(inputs))


def test_result_verification_failure_is_not_converted_into_success(inputs, monkeypatch):
    root = package(inputs, "mainline")

    def reject(path):
        raise ValueError("retained winner differs from predictions")

    monkeypatch.setattr(workflow, "verify_selection", reject)
    with pytest.raises(ValueError, match="winner differs"):
        workflow.develop("mainline", "reuse", existing=root, **arguments(inputs))


def interrupted_mainline(inputs, *, status="cancelled"):
    root = package(inputs, "mainline", status=status)
    plan = workflow.validation_plan()
    write_json(root / "plan.json", plan)
    trials = [{**row, "status": "completed" if i < 5 else "not_run"} for i, row in enumerate(plan)]
    trials[5]["status"] = "cancelled" if status == "cancelled" else "running"
    write_json(root / "trials.json", trials)
    if status == "cancelled":
        write_json(root / "selection.json", {"status": "cancelled", "error": "KeyboardInterrupt: "})
    elif status == "missing_manifest":
        (root / "manifest.json").unlink()
    return root


@pytest.mark.parametrize("status", ["cancelled", "missing_manifest"])
def test_explicit_mainline_restart_preserves_original_and_reuses_completed_replacement(inputs, monkeypatch, status):
    original = interrupted_mainline(inputs, status=status)
    before = {p: p.read_bytes() for p in original.rglob("*") if p.is_file()}
    calls = []

    def restart(source, destination):
        calls.append((source, destination))
        return package(inputs, "mainline", root=destination / "replacement")

    monkeypatch.setattr(workflow, "run_validation", restart)
    replacement = workflow.develop("mainline", "run", **arguments(inputs), restart_incomplete=True)
    assert replacement.name == "replacement"
    assert all(path.read_bytes() == content for path, content in before.items())
    history = json.loads((inputs.run / "mainline_restart.json").read_text())
    assert history["attempts"][0]["original_id"] == original.name
    assert len(history["attempts"][0]["files"]) == len(before)
    for authorized in (False, True):
        assert workflow.develop("mainline", "run", **arguments(inputs), restart_incomplete=authorized) == replacement
    assert len(calls) == 1


def test_failed_no_winner_run_is_not_restartable_with_permission(inputs):
    root = interrupted_mainline(inputs, status="failed")
    write_json(root / "selection.json", {"status": "failed", "failed_specifications": {"R1": "no winner"}})
    with pytest.raises(ValueError, match="failed"):
        workflow.develop("mainline", "run", **arguments(inputs), restart_incomplete=True)
    assert not (inputs.run / "mainline_restart.json").exists()


@pytest.mark.parametrize("marker", ["formal", "development_evaluation", "backtest", "formal_result.json", "experiment-index"])
def test_restart_blocked_after_downstream_activity(inputs, marker):
    interrupted_mainline(inputs)
    if marker == "experiment-index":
        write_json(inputs.run / "experiment.json", {"stages": {"正式研究": {"状态": "运行中"}}})
    elif marker.endswith("json"):
        write_json(inputs.run / marker, {"status": "started"})
    else:
        (inputs.run / marker).mkdir()
    with pytest.raises(ValueError, match="下游"):
        workflow.develop("mainline", "run", **arguments(inputs), restart_incomplete=True)
    assert not (inputs.run / "mainline_restart.json").exists()


def test_restart_requires_the_original_fold_and_panel_bytes(inputs):
    root = interrupted_mainline(inputs)
    (root / "inputs/folds/panel.csv").write_text("a different original input")
    with pytest.raises(ValueError, match="原始输入 SHA-256"):
        workflow.develop("mainline", "run", **arguments(inputs), restart_incomplete=True)
    assert not (inputs.run / "mainline_restart.json").exists()


@pytest.mark.parametrize("defect", ["changed_plan", "all_finished", "failed_selection"])
def test_manifestless_restart_needs_a_registered_unfinished_run(inputs, defect):
    root = interrupted_mainline(inputs, status="missing_manifest")
    if defect == "changed_plan":
        write_json(root / "plan.json", workflow.validation_plan()[:-1])
    elif defect == "all_finished":
        write_json(root / "trials.json", [{**row, "status": "completed"} for row in workflow.validation_plan()])
    else:
        write_json(root / "selection.json", {"status": "failed", "selected": {}})
    with pytest.raises(ValueError, match="中断|未结束"):
        workflow.develop("mainline", "run", **arguments(inputs), restart_incomplete=True)


def test_interruption_before_replacement_creation_does_not_turn_into_implicit_restart(inputs, monkeypatch):
    original = interrupted_mainline(inputs)

    def stop(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(workflow, "run_validation", stop)
    with pytest.raises(KeyboardInterrupt):
        workflow.develop("mainline", "run", **arguments(inputs), restart_incomplete=True)
    monkeypatch.setattr(workflow, "run_validation", forbidden)
    with pytest.raises(ValueError, match="须显式"):
        workflow.develop("mainline", "run", **arguments(inputs))
    assert original.is_dir()


def test_completed_results_remain_reusable_after_downstream_work_even_with_restart_flag(inputs):
    root = package(inputs, "mainline")
    (inputs.run / "formal").mkdir()
    assert workflow.develop("mainline", "run", **arguments(inputs), restart_incomplete=True) == root


@pytest.mark.parametrize("method,action,value", [("mainline", "run", "True"), ("posttraining", "run", True),
                                                  ("mainline", "reuse", True)])
def test_restart_flag_is_explicit_boolean_and_mainline_run_only(inputs, method, action, value):
    with pytest.raises(ValueError, match="restart_incomplete"):
        workflow.develop(method, action, **arguments(inputs), restart_incomplete=value)
