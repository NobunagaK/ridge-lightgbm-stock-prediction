"""Execute managed workbench routes without market access or model fitting.

Notebook cells are real; archive/evaluation helpers are explicit boundary
doubles. Their artifact verification is covered by the helper integration tests.
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import textwrap
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest

from test_workbench_development_cells import NOTEBOOK, _cell, _defaults, _execute, _forbidden, _result_files


def _code_ids():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [cell["id"] for cell in notebook["cells"] if cell["cell_type"] == "code"]


@pytest.fixture(autouse=True)
def _offline_no_fitting(monkeypatch):
    from stockrank import data, models, validation
    from stockrank.posttraining import runner

    for module, name in ((data, "prepare_data"), (data.yf, "download"),
                         (models, "fit_model"), (validation, "run_validation"),
                         (runner, "run_posttraining")):
        monkeypatch.setattr(module, name, _forbidden)
    monkeypatch.setattr(socket, "create_connection", _forbidden)
    monkeypatch.setattr(socket.socket, "connect", _forbidden)
    monkeypatch.setattr(subprocess, "run", _forbidden)


def test_workflow_form_preserves_standard_default_and_explicit_archive_id():
    defaults = _defaults()
    annotations = dict(re.findall(r"^\s*(\w+)\s*=.*?#\s*@param\s+(.+)$",
                                  _cell("parameters"), flags=re.MULTILINE))
    assert defaults["WORKFLOW"] == "standard"
    assert json.loads(annotations["WORKFLOW"]) == ["standard", "restore_and_evaluate", "train_and_evaluate"]
    assert type(defaults["ARCHIVE_RUN_ID"]) is str and defaults["ARCHIVE_RUN_ID"] == ""
    assert re.search(r'\btype\s*:\s*[\"\']string[\"\']', annotations["ARCHIVE_RUN_ID"])
    assert defaults["EXPERIMENT_NAME"] == "stock-ranking-01"
    assert defaults["FINAL_ACTION"] == "off"
    assert json.loads(annotations["FINAL_ACTION"]) == ["off", "freeze_fit_test_report"]
    assert defaults["RESTART_INCOMPLETE_FIT"] is False
    assert re.search(r'\btype\s*:\s*[\"\']boolean[\"\']', annotations["RESTART_INCOMPLETE_FIT"])
    assert defaults["HOLDOUT_ACCESS_STATUS"] == "choose"
    assert json.loads(annotations["HOLDOUT_ACCESS_STATUS"]) == [
        "choose", "untouched", "unknown", "accessed_exploratory"]
    ids = _code_ids()
    assert ids.index("run-directory") < ids.index("restore-archives") < ids.index("inputs")
    assert ids.index("posttraining-development") < ids.index("development-evaluation")
    assert ids.index("development-evaluation") < ids.index("formal-research")


def test_standard_mode_does_not_restore_or_evaluate_without_user_action():
    namespace = {"WORKFLOW": "standard", "FINAL_ACTION": "off", "run_project": _forbidden,
                 "MAINLINE_VALIDATION_DIR": None, "POSTTRAINING_VALIDATION_DIR": None}
    _execute("restore-archives", namespace)
    _execute("development-evaluation", namespace)
    _execute("formal-research", namespace)


def test_restore_mode_skips_every_original_data_validation_and_eda_cell():
    ids = _code_ids()
    skipped = ids[ids.index("restore-archives") + 1:ids.index("development-setup")]
    assert {"inputs", "panel", "folds", "load", "validation", "export",
            "eda-data", "eda-timeline", "eda-correlation", "eda-transforms",
            "eda-labels", "eda-export"}.issubset(skipped)
    # No EDA arrays, paths, plotting modules or snapshot configuration exist.
    # Each real cell must take its guard before touching any of those objects.
    namespace = {"WORKFLOW": "restore_and_evaluate", "run_project": _forbidden,
                 "RUN_SYNTHETIC_VALIDATION": True, "ALLOW_DOWNLOAD": True,
                 "MODE": "download", "DOWNLOAD_ZIP": True}
    for identifier in skipped:
        _execute(identifier, namespace)


def _settings_namespace(tmp_path, **overrides):
    return {**_defaults(), "Path": Path, "json": json, "sys": sys, "datetime": datetime,
            "timezone": timezone, "uuid4": uuid4, "REPO": tmp_path,
            "IN_COLAB": False, "CODE_COMMIT": "offline-fixture", "CODE_BRANCH": "fixture",
            "WORKTREE_DIRTY": False, "run_project": _forbidden,
            "subprocess": SimpleNamespace(run=_forbidden, check_output=_forbidden), **overrides}


def test_fresh_managed_workflow_prepares_development_inputs_once(tmp_path, monkeypatch):
    from notebooks import workbench_inputs, workbench_session

    rejected = _settings_namespace(tmp_path / "invalid", WORKFLOW="train_and_evaluate", MODE="existing",
                                   EXISTING_SNAPSHOT="", DRIVE_BACKUP_DIR=str(tmp_path / "archives"))
    with pytest.raises(ValueError, match="existing|EXISTING_SNAPSHOT|快照"):
        _execute("run-directory", rejected)
    assert not (tmp_path / "invalid" / "data").exists()
    accepted = _settings_namespace(tmp_path / "valid", WORKFLOW="train_and_evaluate", MODE="synthetic",
                                   DRIVE_BACKUP_DIR=str(tmp_path / "archives"))
    _execute("run-directory", accepted)
    assert accepted["MODE"] == "download" and accepted["ALLOW_DOWNLOAD"] is True
    assert accepted["MAINLINE_ACTION"] == accepted["POSTTRAINING_ACTION"] == "run"
    assert accepted["FINAL_ACTION"] == "off"
    assert accepted["RUN_DIR"] == tmp_path / "archives" / "experiments" / "stock-ranking-01"
    assert accepted["RUN_DIR"].is_dir()
    called = []

    def prepare_inputs(run_dir, repo, mode, existing):
        called.append((run_dir, repo, mode, existing))
        (run_dir / "inputs.json").write_text(json.dumps({"snapshot": str(run_dir / "snapshot")}), encoding="utf-8")
        (run_dir / "panel_path.txt").write_text(str(run_dir / "panel"), encoding="utf-8")
        (run_dir / "folds_path.txt").write_text(str(run_dir / "folds"), encoding="utf-8")

    def run_project(source, *arguments):
        with monkeypatch.context() as context:
            context.setattr(sys, "argv", ["one-run-inputs", *map(str, arguments)])
            context.chdir(accepted["REPO"])
            exec(compile(textwrap.dedent(source), str(NOTEBOOK) + ":managed-input-script", "exec"), {})

    monkeypatch.setattr(workbench_inputs, "prepare_inputs", prepare_inputs)
    accepted["REPO"].mkdir(parents=True)
    accepted["run_project"] = run_project
    accepted["read_json"] = lambda path: json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        _execute("managed-inputs", accepted)
        assert called == [(accepted["RUN_DIR"], accepted["REPO"], "download", "")]
        index = json.loads((accepted["RUN_DIR"] / "experiment.json").read_text())
        assert set(index["stages"]["开发输入"]) == {"快照", "面板", "四折"}
    finally:
        workbench_session.release_experiment(accepted["RUN_DIR"])


def test_formal_action_requires_declared_holdout_contact_before_any_execution(tmp_path):
    namespace = _settings_namespace(tmp_path, FINAL_ACTION="freeze_fit_test_report",
                                    HOLDOUT_ACCESS_STATUS="choose")
    with pytest.raises(ValueError, match="choose|HOLDOUT_ACCESS_STATUS|声明|接触"):
        _execute("run-directory", namespace)
    assert not (tmp_path / "data").exists()
    # Repeat the declaration guard at the final cell: rerunning a later cell
    # must not bypass the parameter check performed earlier in the notebook.
    with pytest.raises(ValueError, match="choose|HOLDOUT_ACCESS_STATUS|声明|接触"):
        _execute("formal-research", namespace)


def test_restart_authorization_rejects_a_string_boolean_before_creating_run(tmp_path):
    namespace = _settings_namespace(tmp_path, RESTART_INCOMPLETE_FIT="False")
    with pytest.raises(ValueError, match="RESTART_INCOMPLETE_FIT|布尔"):
        _execute("run-directory", namespace)
    assert not (tmp_path / "data").exists()


def test_formal_action_requires_both_completed_development_routes(tmp_path):
    namespace = _settings_namespace(tmp_path, FINAL_ACTION="freeze_fit_test_report",
                                    HOLDOUT_ACCESS_STATUS="unknown",
                                    MAINLINE_VALIDATION_DIR=None, POSTTRAINING_VALIDATION_DIR=None)
    with pytest.raises((ValueError, RuntimeError), match="mainline|posttraining|两|验证|12|13"):
        _execute("formal-research", namespace)


@pytest.mark.parametrize("in_colab", [False, True], ids=["local-folder", "colab-auto-mount"])
@pytest.mark.parametrize("formal_enabled", [False, True], ids=["development-only", "explicit-formal-endpoint"])
def test_restore_run_all_dispatches_only_requested_work(tmp_path, monkeypatch, in_colab, formal_enabled):
    _run_managed_workflow(tmp_path, monkeypatch, "restore_and_evaluate", in_colab, formal_enabled)


def test_fresh_workflow_runs_both_routes_then_evaluation_backtests_and_formal_report(tmp_path, monkeypatch):
    _run_managed_workflow(tmp_path, monkeypatch, "train_and_evaluate", False, True)


def _run_managed_workflow(tmp_path, monkeypatch, workflow, in_colab, formal_enabled):
    from notebooks import (development_validation, validation_archive, workbench_evaluation,
                           workbench_inputs, workbench_restore, workbench_runtime)

    fresh = workflow == "train_and_evaluate"
    action = "run" if fresh else "reuse"
    restart = formal_enabled and not in_colab and not fresh
    archive_dir = tmp_path / "Drive archive folder"
    archive_dir.mkdir()
    experiment = archive_dir / "experiments" / "stock-ranking-01"
    existing_holdout = str(tmp_path / "existing holdout snapshot") if formal_enabled and not in_colab else ""
    events, projects, tables, mounts = [], [], [], []
    restored = {}

    def seed_inputs(destination):
        engineering = Path(destination) / "engineering"
        restored["engineering_root"] = str(engineering)
        for name in ("snapshot", "panel", "folds"):
            path = engineering / name
            path.mkdir(parents=True)
            restored[name] = str(path)
        for method in ("mainline", "posttraining"):
            result = Path(destination) / (method + " result")
            if not fresh:
                _result_files(result, method)
            restored[method] = str(result)
        return dict(restored)

    def restore_inputs(archives, destination, run_id=None):
        assert not fresh
        assert Path(archives) == archive_dir
        assert run_id == "chosen-archive-run"
        events.append("restore")
        return seed_inputs(destination)

    def prepare_inputs(run_dir, repo, mode, existing):
        assert fresh
        assert Path(run_dir) == experiment and Path(repo) == tmp_path / "checkout"
        assert mode == "download" and existing == ""
        events.append("prepare-inputs")
        seed_inputs(experiment / "prepared inputs")
        (run_dir / "inputs.json").write_text(json.dumps({"snapshot": restored["snapshot"]}), encoding="utf-8")
        (run_dir / "panel_path.txt").write_text(restored["panel"], encoding="utf-8")
        (run_dir / "folds_path.txt").write_text(restored["folds"], encoding="utf-8")

    def develop(method, requested_action, **kwargs):
        # Real notebook dispatch chooses the action; fitting remains an explicit
        # boundary double, independently covered by native helper tests.
        assert requested_action == action
        events.append(action + ":" + method)
        assert kwargs["existing"] == (None if fresh else restored[method])
        assert kwargs["restart_incomplete"] is (restart and method == "mainline" and fresh)
        for field, name in (("snapshot_dir", "snapshot"), ("panel_dir", "panel"), ("folds_dir", "folds")):
            assert kwargs[field] == Path(restored[name])
        if fresh:
            assert not Path(restored[method]).exists()
            _result_files(Path(restored[method]), method)
        return Path(restored[method])

    def backup_validation(method, result, destination):
        events.append("backup:" + method)
        assert Path(result) == Path(restored[method])
        assert Path(destination) == experiment
        archive = experiment / (method + "-checked-backup.zip")
        archive.write_bytes(b"explicit offline backup double")
        return archive

    def evaluate_development(mainline, posttraining, snapshot, panel, folds, output_dir):
        events.append("evaluate")
        for actual, name in ((mainline, "mainline"), (posttraining, "posttraining"),
                             (snapshot, "snapshot"), (panel, "panel"), (folds, "folds")):
            assert Path(actual) == Path(restored[name])
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        payload = {"inputs": {"origin": "synthetic", "stock_count": 4,
                              "panel": {"first_signal": "2020-01-03", "last_signal": "2023-12-22"}},
                   "runs": {name: {"trial_status_counts": {"completed": 1}}
                            for name in ("mainline", "posttraining")}, "by_entry_year": [],
                   "book_comparison": [{"案例": "explicit synthetic development fixture",
                                        "Ridge 平均 IC": .125, "LightGBM 平均 IC": .15}],
                   "comparisons": [{"family": "mainline", "comparison": "L3-R3", "point_estimate": .025,
                                    "reference_mean_rank_ic": .125, "method_mean_rank_ic": .15}]}
        (output / "summary.json").write_text(json.dumps(payload), encoding="utf-8")
        (output / "summary.md").write_text("Explicit synthetic evaluation double.\n", encoding="utf-8")
        return payload

    def run_development_backtests(mainline, posttraining, snapshot, output_dir):
        assert formal_enabled
        events.append("development-backtests")
        for actual, name in ((mainline, "mainline"), (posttraining, "posttraining"), (snapshot, "snapshot")):
            assert Path(actual) == Path(restored[name])
        output = Path(output_dir)
        assert output == experiment / "development_backtests"
        output.mkdir()
        (output / "index.json").write_text(json.dumps({
            "origin": "synthetic", "fixture": "explicit offline backtest double",
            "mainline": str(mainline), "posttraining": str(posttraining), "snapshot": str(snapshot),
        }), encoding="utf-8")

    def formal(repo, mainline, posttraining, snapshot, work_dir, *,
               holdout_access_status, download_holdout, holdout_snapshot, access_dir,
               restart_incomplete_fit=False):
        assert formal_enabled
        events.append("formal")
        assert Path(repo) == tmp_path / "checkout"
        for actual, name in ((mainline, "mainline"), (posttraining, "posttraining"), (snapshot, "snapshot")):
            assert Path(actual) == Path(restored[name])
        assert Path(work_dir) == experiment / "formal"
        assert holdout_access_status == "unknown"
        assert download_holdout is (not bool(existing_holdout))
        assert holdout_snapshot == (Path(existing_holdout) if existing_holdout else None)
        assert Path(access_dir) == archive_dir / "holdout-access"
        assert restart_incomplete_fit is restart
        # Only the presentation inputs are fabricated here; the real sidecar
        # writer still checks the retained summary's hash and period/family.
        test_dir = Path(work_dir) / "explicit-test-double"
        summary = test_dir / "mainline/evaluation/summary.json"
        summary.parent.mkdir(parents=True)
        summary.write_text(json.dumps({"purpose": "final_test", "family": "mainline",
            "specifications": [{"specification": "R3", "mean_rank_ic": .031},
                               {"specification": "L3", "mean_rank_ic": .052}]}), encoding="utf-8")
        (test_dir / "manifest.json").write_text(json.dumps({
            "artifact_type": "controlled_test", "status": "completed", "origin": "synthetic", "files": {
            "mainline/evaluation/summary.json": hashlib.sha256(summary.read_bytes()).hexdigest()}}), encoding="utf-8")
        return {"status": "completed", "state": str(Path(work_dir) / "formal_state.json"),
                "report": str(Path(work_dir) / "explicit-report-double"), "test": str(test_dir)}

    monkeypatch.setattr(workbench_restore, "restore_inputs", restore_inputs)
    monkeypatch.setattr(workbench_inputs, "prepare_inputs", prepare_inputs)
    monkeypatch.setattr(development_validation, "develop", develop)
    monkeypatch.setattr(validation_archive, "backup_validation", backup_validation)
    monkeypatch.setattr(workbench_evaluation, "evaluate_development", evaluate_development)
    monkeypatch.setattr(workbench_runtime, "run_formal_at_recorded_version", formal)
    backtest_module = ModuleType("notebooks.workbench_backtest")
    backtest_module.run_development_backtests = run_development_backtests
    monkeypatch.setitem(sys.modules, backtest_module.__name__, backtest_module)
    real_comparison = workbench_evaluation.report_book_comparison

    def report_book_comparison(*args):
        events.append("book-comparison")
        return real_comparison(*args)

    monkeypatch.setattr(workbench_evaluation, "report_book_comparison", report_book_comparison)
    google, colab = ModuleType("google"), ModuleType("google.colab")
    google.__path__ = []
    colab.drive = SimpleNamespace(mount=mounts.append)
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)

    def run_project(source, *arguments):
        projects.append(arguments)
        with monkeypatch.context() as context:
            context.setattr(sys, "argv", ["one-run-workbench", *map(str, arguments)])
            context.chdir(tmp_path / "checkout")
            exec(compile(textwrap.dedent(source), str(NOTEBOOK) + ":embedded-script", "exec"), {})

    namespace = {
        **_defaults(), "WORKFLOW": workflow, "ARCHIVE_RUN_ID": "chosen-archive-run",
        "MOUNT_DRIVE": False, "DRIVE_BACKUP_DIR": str(archive_dir), "IN_COLAB": in_colab,
        "MODE": "synthetic" if fresh else "download", "ALLOW_DOWNLOAD": not fresh,
        "RUN_SYNTHETIC_VALIDATION": not fresh,
        "MAINLINE_ACTION": "off" if fresh else "run", "POSTTRAINING_ACTION": "off" if fresh else "run",
        "FINAL_ACTION": "freeze_fit_test_report" if formal_enabled else "off",
        "RESTART_INCOMPLETE_FIT": restart,
        "HOLDOUT_ACCESS_STATUS": "unknown" if formal_enabled else "choose", "HOLDOUT_SNAPSHOT": existing_holdout,
        "Path": Path, "json": json, "sys": sys, "datetime": datetime, "timezone": timezone, "uuid4": uuid4,
        "REPO": tmp_path / "checkout", "CODE_COMMIT": "offline-example",
        "CODE_BRANCH": "fixture", "WORKTREE_DIRTY": False,
        "subprocess": SimpleNamespace(run=_forbidden, check_output=_forbidden),
        "run_project": run_project,
        "read_json": lambda path: json.loads(Path(path).read_text(encoding="utf-8")),
        "show_table": lambda rows, columns=None: tables.append({"rows": rows, "columns": columns}),
    }
    namespace["REPO"].mkdir()
    ids = _code_ids()
    if fresh:
        # Existing synthetic-workbench and native module tests exercise the
        # detailed §5–11 displays. This route checks actual orchestration cells
        # without replacing every EDA/plotting input with presentation doubles.
        executed = ["run-directory", "restore-archives", "managed-inputs"] + ids[ids.index("development-setup"):]
    else:
        executed = ids[ids.index("run-directory"):]
    for identifier in executed:
        _execute(identifier, namespace)

    assert mounts == (["/content/drive"] if in_colab else [])
    assert events == ["prepare-inputs" if fresh else "restore", action + ":mainline", "backup:mainline",
                      action + ":posttraining", "backup:posttraining", "evaluate"] + (
                          ["development-backtests", "formal", "book-comparison"] if formal_enabled else [])
    # The named-session index may use another harmless project callback; the
    # business events above must still occur exactly once and in this order.
    assert len(projects) >= 4
    assert namespace["MAINLINE_ACTION"] == namespace["POSTTRAINING_ACTION"] == action
    assert namespace["MAINLINE_VALIDATION_DIR"] == Path(restored["mainline"])
    assert namespace["POSTTRAINING_VALIDATION_DIR"] == Path(restored["posttraining"])
    run_dir = namespace["RUN_DIR"]
    assert run_dir == archive_dir / "experiments" / "stock-ranking-01"
    if fresh:
        assert not (run_dir / "restored-inputs.json").exists()
        assert json.loads((run_dir / "inputs.json").read_text())["snapshot"] == restored["snapshot"]
        assert namespace["MODE"] == "download" and namespace["ALLOW_DOWNLOAD"] is True
        index = json.loads((run_dir / "experiment.json").read_text())
        assert index["stages"]["开发输入"] == {
            "快照": restored["snapshot"], "面板": restored["panel"], "四折": restored["folds"]}
    else:
        assert json.loads((run_dir / "restored-inputs.json").read_text()) == restored
    for method in ("mainline", "posttraining"):
        assert json.loads((run_dir / (method + "_development.json")).read_text())["action"] == action
    index = json.loads((run_dir / "experiment.json").read_text())
    for method, stage in (("mainline", "主线开发验证"), ("posttraining", "阶段 E 开发验证")):
        assert index["stages"][stage]["结果目录"] == restored[method]
        assert index["stages"][stage]["验证 ZIP"] == str(run_dir / (method + "-checked-backup.zip"))
    assert index["stages"]["开发评价"]["结构化摘要"] == str(run_dir / "development_evaluation/summary.json")
    assert not (run_dir / "validation_path.txt").exists()
    assert not (run_dir / "download_config.yaml").exists()
    assert {row["rows"][0].get("comparison") for row in tables if row["rows"]} >= {"L3-R3"}
    assert (run_dir / "formal_result.json").exists() is formal_enabled
    assert (run_dir / "mlft_comparison.json").exists() is formal_enabled
    assert (run_dir / "mlft_comparison.md").exists() is formal_enabled
    assert (run_dir / "development_backtests/index.json").exists() is formal_enabled
    if formal_enabled:
        formal_result = json.loads((run_dir / "formal_result.json").read_text())
        test_dir = Path(formal_result["test"])
        sidecar = json.loads((run_dir / "mlft_comparison.json").read_text())
        assert len(sidecar["rows"]) == 4
        assert sidecar["rows"][0]["Ridge 平均 IC"] == .125
        assert sidecar["rows"][1]["Ridge 平均 IC"] == .031
        assert sidecar["rows"][1]["LightGBM 平均 IC"] == .052
        assert sidecar["test_origin"] == "synthetic"
        for key, path in (("development_summary_sha256", run_dir / "development_evaluation/summary.json"),
                          ("test_manifest_sha256", test_dir / "manifest.json"),
                          ("holdout_summary_sha256", test_dir / "mainline/evaluation/summary.json")):
            assert sidecar[key] == hashlib.sha256(path.read_bytes()).hexdigest()
        expected = (str(run_dir / "development_evaluation/summary.json"), str(test_dir), str(run_dir))
        assert sum(tuple(map(str, arguments)) == expected for arguments in projects) == 1
        index = json.loads((run_dir / "experiment.json").read_text())
        assert index["stages"]["开发回测"]["两路回测目录及来源"] == str(run_dir / "development_backtests/index.json")
        assert index["stages"]["正式研究"]["本次与教材的比较"] == str(run_dir / "mlft_comparison.md")
        assert "development_backtests/index.json" in (run_dir / "运行索引.md").read_text()
        assert "mlft_comparison.md" in (run_dir / "运行索引.md").read_text()
