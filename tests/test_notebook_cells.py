"""Execute notebook guards directly, without provisioning or network access."""

import ast
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import pytest


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "colab_workflow.ipynb"


def cell_source(marker):
    document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    matches = ["".join(cell["source"]) for cell in document["cells"]
               if cell["cell_type"] == "code" and marker in "".join(cell["source"])]
    assert len(matches) == 1, f"Expected one real notebook cell containing {marker!r}"
    return matches[0]


def forbidden(*args, **kwargs):
    pytest.fail("A notebook guard must stop before installation, downloads or acquisition")


def project_script(marker):
    parsed = ast.parse(cell_source(marker))
    calls = [node for node in ast.walk(parsed) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "run_project"]
    assert len(calls) == 1
    source = ast.literal_eval(calls[0].args[0])
    assert isinstance(source, str)
    return source


def execute_inputs(tmp_path, monkeypatch, *, mode, existing_snapshot="", allow_download=False):
    settings = {
        "mode": mode, "allow_download": allow_download,
        "existing_snapshot": existing_snapshot,
        "universe": str(tmp_path / "universe.csv"),
        "metadata": str(tmp_path / "universe_metadata.json"),
    }
    (tmp_path / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["notebook-inputs", str(tmp_path)])
    monkeypatch.setattr("stockrank.data.prepare_data", forbidden)
    monkeypatch.setattr("stockrank.data.verify_snapshot", forbidden)
    monkeypatch.setattr("stockrank.data.yf.download", forbidden)
    monkeypatch.setattr("stockrank.config.load_config", forbidden)
    source = project_script("create_synthetic_inputs")
    exec(compile(source, str(NOTEBOOK) + ":inputs", "exec"), {})


def test_project_venv_kernel_is_rejected_before_uv_or_pip(tmp_path):
    namespace = {
        "Path": Path, "REPO": tmp_path,
        "sys": SimpleNamespace(prefix=str(tmp_path / ".venv")),
        "shutil": SimpleNamespace(which=forbidden),
        "subprocess": SimpleNamespace(run=forbidden, check_output=forbidden),
    }
    with pytest.raises(RuntimeError, match="独立"):
        exec(compile(cell_source("UV_VERSION ="), str(NOTEBOOK) + ":environment", "exec"), namespace)


def test_all_user_action_flags_require_real_booleans(tmp_path):
    flags = ("ALLOW_DOWNLOAD", "MOUNT_DRIVE", "RUN_OFFLINE_TESTS", "DOWNLOAD_ZIP",
             "RUN_SYNTHETIC_VALIDATION")
    for invalid_flag in flags:
        namespace = {
            **dict.fromkeys(flags, False), invalid_flag: "False",
            "MODE": "synthetic", "IN_COLAB": False, "REPO": tmp_path,
            "Path": Path, "subprocess": SimpleNamespace(run=forbidden),
        }
        with pytest.raises(ValueError, match="布尔"):
            exec(compile(cell_source("RUN_DIR ="), str(NOTEBOOK) + ":run-directory", "exec"), namespace)
        assert not (tmp_path / "data").exists()


def test_existing_mode_missing_snapshot_stops_without_download(tmp_path, monkeypatch):
    for source, message in (("", "existing"), (str(tmp_path / "absent"), "manifest.json")):
        with pytest.raises(ValueError, match=message):
            execute_inputs(tmp_path, monkeypatch, mode="existing", existing_snapshot=source)
        assert not (tmp_path / "inputs.json").exists()
        assert not (tmp_path / "download_config.yaml").exists()


def test_serialized_string_false_cannot_authorize_download(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="未授权"):
        execute_inputs(tmp_path, monkeypatch, mode="download", allow_download="False")
    assert not (tmp_path / "download_config.yaml").exists()
    assert not (tmp_path / "inputs.json").exists()


def test_existing_unknown_source_is_not_silently_labeled_market(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "manifest.json").write_text("{}")
    monkeypatch.setattr("stockrank.panel.snapshot_provenance", lambda path: {
        "data_origin": {"kind": "unknown"}, "status": "checks_passed", "tickers": {}})
    with pytest.raises(ValueError, match="来源未知"):
        execute_inputs(tmp_path, monkeypatch, mode="existing", existing_snapshot=str(snapshot))
    assert not (tmp_path / "inputs.json").exists()


def test_eda_unknown_source_stops_before_loading_folds(tmp_path, monkeypatch):
    (tmp_path / "inputs.json").write_text(json.dumps({"snapshot": "retained-snapshot"}))
    (tmp_path / "settings.json").write_text("{}")
    monkeypatch.setattr("stockrank.panel.snapshot_provenance", lambda path: {"data_origin": {"kind": "unknown"}})
    monkeypatch.setattr("stockrank.folds.load_fold", forbidden)
    monkeypatch.setattr(sys, "argv", ["notebook-eda", str(tmp_path), str(tmp_path)])
    with pytest.raises(ValueError, match="来源未知"):
        exec(compile(project_script("# Count each stock-week once"), str(NOTEBOOK) + ":eda", "exec"), {})
    assert not (tmp_path / "plot_data.json").exists()


def test_cold_clone_uses_the_branch_containing_the_new_snapshot_api(tmp_path):
    parameters = {}
    exec(compile(cell_source('MODE = "synthetic"'), str(NOTEBOOK) + ":parameters", "exec"), parameters)
    assert parameters["REPO_REF"] == "feat/powell-extension"
    checkout = ast.parse(cell_source("def clone_private_repository"))
    function = next(node for node in checkout.body if isinstance(node, ast.FunctionDef)
                    and node.name == "clone_private_repository")
    observed = []

    def record_clone(command, *, env, check):
        assert check is True and env["GIT_TERMINAL_PROMPT"] == "0"
        assert Path(env["GIT_ASKPASS"]).is_file()
        observed.append(command)

    namespace = {"getpass": SimpleNamespace(getpass=lambda prompt: "synthetic-test-token"),
                 "os": os, "tempfile": tempfile, "Path": Path,
                 "subprocess": SimpleNamespace(run=record_clone),
                 "REPO_REF": parameters["REPO_REF"],
                 "REPO_URL": "https://github.com/NobunagaK/ridge-lightgbm-stock-prediction.git"}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(NOTEBOOK) + ":clone", "exec"), namespace)
    namespace["clone_private_repository"](tmp_path / "fresh-checkout")
    assert len(observed) == 1
    command = observed[0]
    assert command[command.index("--branch") + 1] == "feat/powell-extension"
    assert all("synthetic-test-token" not in argument for argument in command)


def execute_validation(tmp_path, monkeypatch, *, enabled, synthetic):
    settings = {"run_synthetic_validation": enabled}
    (tmp_path / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    (tmp_path / "inputs.json").write_text(json.dumps({"synthetic": synthetic}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["notebook-validation", str(tmp_path)])
    monkeypatch.setattr("stockrank.validation.run_validation", forbidden)
    monkeypatch.setattr("stockrank.validation.verify_validation", forbidden)
    monkeypatch.setattr("stockrank.validation.fit_model", forbidden)
    source = project_script("from stockrank.validation import validation_plan")
    exec(compile(source, str(NOTEBOOK) + ":validation", "exec"), {})


def test_default_validation_only_writes_plan_without_fitting(tmp_path, monkeypatch):
    execute_validation(tmp_path, monkeypatch, enabled=False, synthetic=True)
    plan = json.loads((tmp_path / "validation_plan.json").read_text(encoding="utf-8"))
    assert len(plan) == 192
    assert all("trial_id" in trial for trial in plan)
    assert not (tmp_path / "validation_path.txt").exists()
    assert not (tmp_path / "validation").exists()


def test_validation_enabled_with_market_inputs_stops_before_fitting(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="只允许合成验证"):
        execute_validation(tmp_path, monkeypatch, enabled=True, synthetic=False)
    assert (tmp_path / "validation_plan.json").exists()
    assert not (tmp_path / "validation_path.txt").exists()
    assert not (tmp_path / "validation").exists()
