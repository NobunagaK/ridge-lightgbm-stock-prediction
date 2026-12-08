"""Exercise embedded clone code without GitHub access or real credentials."""

import ast
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import pytest


NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
BOOTSTRAP = NOTEBOOKS / "_teaching_bootstrap.py"
TOKEN = "synthetic-test-token"


def clone_definition(source):
    matches = [node for node in ast.parse(source).body
               if isinstance(node, ast.FunctionDef) and node.name == "clone_repository"]
    assert len(matches) == 1
    return matches[0]


def test_all_notebooks_embed_the_same_clone_function():
    canonical = ast.dump(clone_definition(BOOTSTRAP.read_text(encoding="utf-8")))
    notebooks = sorted(NOTEBOOKS.glob("*.ipynb"))
    assert {path.name for path in notebooks} == {
        "00_engineering.ipynb", "01_data_and_features.ipynb",
        "02_splits_preprocessing.ipynb", "03_models_validation.ipynb",
        "04_final_fit_persistence.ipynb", "05_evaluation_uncertainty.ipynb",
        "06_backtest_costs.ipynb", "07_freeze_reproduction.ipynb",
        "08_powell_extension.ipynb", "colab_workflow.ipynb",
    }
    for path in notebooks:
        document = json.loads(path.read_text(encoding="utf-8"))
        source = "\n".join("".join(cell["source"]) for cell in document["cells"]
                           if cell["cell_type"] == "code")
        assert ast.dump(clone_definition(source)) == canonical, path.name


def run_clone(tmp_path, monkeypatch, *, anonymous_error=None, token=TOKEN, private_fails=False):
    calls, prompts, helpers = [], [], []
    # A user's existing credential helper must not turn the anonymous attempt
    # into a hidden credential prompt. The actual process is always stubbed.
    monkeypatch.setenv("GIT_ASKPASS", "inherited-helper-must-not-run")
    monkeypatch.delenv("STOCKRANK_GITHUB_TOKEN", raising=False)

    def prompt(message):
        assert len(calls) == 1
        prompts.append(message)
        return token

    def git(command, *, env, check=False, **kwargs):
        calls.append({"command": command, "env": env})
        assert env["GIT_TERMINAL_PROMPT"] == "0"
        assert "credential.helper=" in command
        assert command[command.index("--branch") + 1] == "main"
        assert all(TOKEN not in str(argument) for argument in command)
        if len(calls) == 1:
            assert "STOCKRANK_GITHUB_TOKEN" not in env
            assert not env.get("GIT_ASKPASS")
            return subprocess.CompletedProcess(command, 128 if anonymous_error else 0,
                                               stdout="", stderr=anonymous_error or "")
        assert len(calls) == 2 and check is True
        assert env["STOCKRANK_GITHUB_TOKEN"] == token
        helper = Path(env["GIT_ASKPASS"])
        helpers.append(helper)
        assert helper.is_file()
        assert token not in helper.read_text(encoding="utf-8")
        assert "STOCKRANK_GITHUB_TOKEN" in helper.read_text(encoding="utf-8")
        if private_fails:
            raise subprocess.CalledProcessError(128, command, stderr="Authentication failed")
        return subprocess.CompletedProcess(command, 0)

    namespace = {
        "getpass": SimpleNamespace(getpass=prompt), "os": os, "Path": Path,
        "tempfile": tempfile, "subprocess": SimpleNamespace(
            run=git, CalledProcessError=subprocess.CalledProcessError), "REPO_REF": "main",
    }
    definition = clone_definition(BOOTSTRAP.read_text(encoding="utf-8"))
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(BOOTSTRAP), "exec"), namespace)
    destination = tmp_path / "fresh-checkout"
    error = None
    try:
        namespace["clone_repository"](destination)
    except (RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        error = exc
    assert not any(helper.exists() for helper in helpers)
    assert all("STOCKRANK_GITHUB_TOKEN" not in call["env"] for call in calls)
    return calls, prompts, error


def test_public_clone_never_requests_credentials(tmp_path, monkeypatch):
    calls, prompts, error = run_clone(tmp_path, monkeypatch)
    assert error is None
    assert len(calls) == 1 and prompts == []


@pytest.mark.parametrize("message", [
    "fatal: could not read Username for 'https://github.com': terminal prompts disabled",
    "fatal: Authentication failed for 'https://github.com/owner/private.git/'",
    "remote: Repository not found.",
])
def test_authentication_failure_retries_with_temporary_hidden_credentials(
        tmp_path, monkeypatch, capsys, message):
    calls, prompts, error = run_clone(tmp_path, monkeypatch, anonymous_error=message)
    assert error is None
    assert len(calls) == 2 and len(prompts) == 1
    output = capsys.readouterr()
    assert TOKEN not in output.out + output.err


@pytest.mark.parametrize("message", [
    "fatal: unable to access repository: Could not resolve host: github.com",
    "fatal: Remote branch typo not found in upstream origin",
    "fatal: unable to access repository: Failed to connect to github.com port 443",
])
def test_non_authentication_errors_do_not_prompt_for_token(tmp_path, monkeypatch, message):
    calls, prompts, error = run_clone(tmp_path, monkeypatch, anonymous_error=message)
    assert isinstance(error, RuntimeError)
    assert len(calls) == 1 and prompts == []
    assert message in str(error)


@pytest.mark.parametrize("token,private_fails", [("", False), (TOKEN, True)])
def test_cancelled_or_failed_private_retry_leaves_no_credentials(
        tmp_path, monkeypatch, capsys, token, private_fails):
    calls, prompts, error = run_clone(
        tmp_path, monkeypatch, anonymous_error="Authentication failed",
        token=token, private_fails=private_fails)
    assert error is not None
    assert len(prompts) == 1
    assert len(calls) == (2 if token else 1)
    output = capsys.readouterr()
    assert TOKEN not in output.out + output.err + str(error)
