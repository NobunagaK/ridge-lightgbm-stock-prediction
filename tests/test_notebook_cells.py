"""Execute notebook guards directly, without provisioning or network access."""

import ast
import json
from pathlib import Path
import sys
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


def input_script():
    parsed = ast.parse(cell_source("create_synthetic_inputs"))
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
    exec(compile(input_script(), str(NOTEBOOK) + ":inputs", "exec"), {})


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
    flags = ("ALLOW_DOWNLOAD", "MOUNT_DRIVE", "RUN_OFFLINE_TESTS", "DOWNLOAD_ZIP")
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
