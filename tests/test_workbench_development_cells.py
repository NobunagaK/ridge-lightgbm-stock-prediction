"""Run the workbench development cells with explicit, offline helper doubles.

The actual notebook source is executed; these tests do not fit models or claim
that the small receipts below are verified scientific artifacts.
"""

import ast
import json
from pathlib import Path
import re
import socket
import sys
import textwrap
from types import SimpleNamespace

import pytest


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/colab_workflow.ipynb"


def _cell(identifier):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    matches = [cell for cell in notebook["cells"]
               if cell.get("id") == identifier and cell["cell_type"] == "code"]
    assert len(matches) == 1, f"Expected one actual {identifier!r} code cell"
    return "".join(matches[0]["source"])


def _execute(identifier, namespace):
    exec(compile(_cell(identifier), str(NOTEBOOK) + ":" + identifier, "exec"), namespace)


def _defaults():
    namespace = {}
    _execute("parameters", namespace)
    return namespace


def _forbidden(*args, **kwargs):
    pytest.fail("Development-cell test reached a real process, network or fit")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    monkeypatch.setattr(socket, "create_connection", _forbidden)
    monkeypatch.setattr(socket.socket, "connect", _forbidden)


def test_development_controls_are_typed_and_off_by_default():
    defaults = _defaults()
    annotations = dict(re.findall(r"^\s*(\w+)\s*=.*?#\s*@param\s+(.+)$",
                                  _cell("parameters"), flags=re.MULTILINE))
    for name in ("MAINLINE_ACTION", "POSTTRAINING_ACTION"):
        assert defaults[name] == "off"
        assert json.loads(annotations[name]) == ["off", "run", "reuse"]
    for name in ("VALIDATION_INPUT_ROOT", "MAINLINE_RESULT_PATH", "POSTTRAINING_RESULT_PATH"):
        assert type(defaults[name]) is str and defaults[name] == ""
        assert re.search(r'\btype\s*:\s*[\"\']string[\"\']', annotations[name])


def test_off_cells_need_no_data_drive_helpers_or_subprocess():
    # Deliberately omit RUN_DIR, Path, read_json, show_table and Drive settings.
    # A safe off path cannot depend on any earlier data or environment cell.
    namespace = {"MAINLINE_ACTION": "off", "POSTTRAINING_ACTION": "off",
                 "MAINLINE_RESULT_PATH": "", "POSTTRAINING_RESULT_PATH": "",
                 "run_project": _forbidden,
                 "subprocess": SimpleNamespace(run=_forbidden, check_output=_forbidden)}
    _execute("development-setup", namespace)
    _execute("mainline-development", namespace)
    _execute("posttraining-development", namespace)


def _project_script():
    calls = [node for node in ast.walk(ast.parse(_cell("development-setup")))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
             and node.func.id == "run_project"]
    assert len(calls) == 1
    script = ast.literal_eval(calls[0].args[0])
    assert isinstance(script, str)
    return script


def _input_layout(tmp_path, layout):
    run_dir = tmp_path / "current session"
    run_dir.mkdir()
    root = tmp_path / ("restored inputs" if layout == "restored" else "current inputs")
    locations = {name: root / name for name in ("snapshot", "panel", "folds")}
    for path in locations.values():
        path.mkdir(parents=True)
    if layout == "current":
        (run_dir / "inputs.json").write_text(json.dumps({"snapshot": str(locations["snapshot"])}), encoding="utf-8")
        (run_dir / "panel_path.txt").write_text(str(locations["panel"]) + "\n", encoding="utf-8")
        (run_dir / "folds_path.txt").write_text(str(locations["folds"]) + "\n", encoding="utf-8")
    return run_dir, locations, str(root) if layout == "restored" else ""


def _result_files(path, method):
    path.mkdir(parents=True, exist_ok=True)
    selected = ({"R1": {"candidate_id": "ridge-example", "model": "ridge", "feature_group": "F1",
                         "mean_rank_ic": .125, "mean_weekly_mse": .001}}
                if method == "mainline" else
                {"E-PG": {"configuration": "pg-example", "checkpoint": 4096,
                           "mean_rank_ic": .075, "mean_weekly_mse": .002}})
    (path / "selection.json").write_text(json.dumps({"selected": selected,
        "failed_specifications": [], "failed_methods": []}), encoding="utf-8")
    (path / "manifest.json").write_text(json.dumps({
        "status": "completed", "mode": "teaching", "origin": "synthetic",
        "purpose": "development_validation" if method == "mainline" else "posttraining_development",
        "models_fitted": 0, "holdout_accessed": False, "resources": {},
        "trial_status_counts": {"completed": 1},
    }), encoding="utf-8")
    return path


def _active_namespace(tmp_path, monkeypatch, *, layout, method, action):
    from notebooks import development_validation, validation_archive

    run_dir, locations, restored = _input_layout(tmp_path, layout)
    result = _result_files(tmp_path / (method + " selected result"), method)
    drive = tmp_path / "mounted Drive backups"
    drive.mkdir()
    observed = {"project": [], "develop": [], "backup": [], "tables": []}

    def develop(which, operation, **kwargs):
        observed["develop"].append((which, operation, kwargs))
        return result

    def backup(which, selected_result, archive_dir):
        observed["backup"].append((which, selected_result, archive_dir))
        archive = Path(archive_dir) / (which + "-stub-backup.zip")
        archive.write_bytes(b"explicit offline archive double")
        return archive

    monkeypatch.setattr(development_validation, "develop", develop)
    monkeypatch.setattr(validation_archive, "backup_validation", backup)

    def run_project(source, *arguments):
        observed["project"].append((source, arguments))
        with monkeypatch.context() as context:
            context.setattr(sys, "argv", ["notebook-development", *map(str, arguments)])
            exec(compile(textwrap.dedent(source), str(NOTEBOOK) + ":project-script", "exec"), {})

    namespace = {
        **_defaults(), "Path": Path, "json": json, "RUN_DIR": run_dir,
        "VALIDATION_INPUT_ROOT": restored,
        "MOUNT_DRIVE": layout == "restored", "DRIVE_BACKUP_DIR": str(drive),
        "MAINLINE_ACTION": "off", "POSTTRAINING_ACTION": "off",
        "MAINLINE_RESULT_PATH": "", "POSTTRAINING_RESULT_PATH": "",
        "read_json": lambda path: json.loads(Path(path).read_text(encoding="utf-8")),
        "show_table": lambda rows, columns=None: observed["tables"].append({"rows": rows, "columns": columns}),
        "run_project": run_project,
        "subprocess": SimpleNamespace(run=_forbidden, check_output=_forbidden),
    }
    prefix = "MAINLINE" if method == "mainline" else "POSTTRAINING"
    namespace[prefix + "_ACTION"] = action
    namespace[prefix + "_RESULT_PATH"] = str(result) if action == "reuse" else ""
    return namespace, locations, result, drive, observed


@pytest.mark.parametrize("method", ["mainline", "posttraining"])
@pytest.mark.parametrize("action", ["run", "reuse"])
@pytest.mark.parametrize("layout", ["current", "restored"])
def test_active_cells_dispatch_once_and_display_retained_results(tmp_path, monkeypatch, method, action, layout):
    namespace, locations, result, drive, observed = _active_namespace(
        tmp_path, monkeypatch, layout=layout, method=method, action=action)
    _execute("development-setup", namespace)
    _execute(method + "-development", namespace)
    assert len(observed["project"]) == len(observed["develop"]) == len(observed["backup"]) == 1
    source, arguments = observed["project"][0]
    assert source == _project_script()
    archive_dir = drive if layout == "restored" else namespace["RUN_DIR"]
    expected_existing = str(result) if action == "reuse" else ""
    assert tuple(map(str, arguments)) == (
        method, action, str(namespace["RUN_DIR"]), str(locations["snapshot"]),
        str(locations["panel"]), str(locations["folds"]), expected_existing, str(archive_dir), "False")
    assert observed["develop"] == [(method, action, {
        "run_dir": namespace["RUN_DIR"], "snapshot_dir": locations["snapshot"],
        "panel_dir": locations["panel"], "folds_dir": locations["folds"],
        "existing": expected_existing or None, "restart_incomplete": False,
    })]
    assert observed["backup"] == [(method, result, archive_dir)]
    receipt = json.loads((namespace["RUN_DIR"] / (method + "_development.json")).read_text())
    assert Path(receipt["result_dir"]) == result
    assert Path(receipt["archive_path"]) == archive_dir / (method + "-stub-backup.zip")
    assert receipt["action"] == action
    assert observed["tables"], "The chosen parameters must be displayed from the retained selection.json"
    shown = json.dumps(observed["tables"], ensure_ascii=False)
    assert ("ridge-example" if method == "mainline" else "pg-example") in shown


def test_old_synthetic_validation_callback_does_not_replace_new_development_dispatch(tmp_path, monkeypatch):
    from stockrank import validation

    namespace, _locations, result, _drive, observed = _active_namespace(
        tmp_path, monkeypatch, layout="current", method="mainline", action="run")
    run_dir = namespace["RUN_DIR"]
    (run_dir / "settings.json").write_text(json.dumps({"run_synthetic_validation": True}))
    inputs = json.loads((run_dir / "inputs.json").read_text())
    inputs["synthetic"] = True
    (run_dir / "inputs.json").write_text(json.dumps(inputs))
    legacy = _result_files(tmp_path / "earlier optional synthetic result", "mainline")
    prior_calls = []

    def run_validation(folds, output, *, progress):
        prior_calls.append((folds, output))
        progress({"trial_id": "synthetic-example", "status": "completed"})
        return legacy

    monkeypatch.setattr(validation, "validation_plan", lambda: [{"trial_id": "synthetic-example"}])
    monkeypatch.setattr(validation, "run_validation", run_validation)
    monkeypatch.setattr(validation, "verify_validation", lambda path: {"status": "completed"})
    _execute("validation", namespace)
    assert len(prior_calls) == 1
    assert Path((run_dir / "validation_path.txt").read_text()) == legacy
    _execute("development-setup", namespace)
    _execute("mainline-development", namespace)
    _execute("posttraining-development", namespace)  # Default off adds no callback.
    assert len(observed["project"]) == 2  # One earlier synthetic call, one new development call.
    assert len(observed["develop"]) == len(observed["backup"]) == 1
    assert observed["develop"][0][2]["existing"] is None
    receipt = json.loads((run_dir / "mainline_development.json").read_text())
    assert Path(receipt["result_dir"]) == result != legacy
    assert Path((run_dir / "validation_path.txt").read_text()) == legacy
