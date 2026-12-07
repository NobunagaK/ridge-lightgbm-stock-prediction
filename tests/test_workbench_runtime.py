"""Offline Git fixtures verify runtime identity without installing or training."""

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from notebooks import workbench_runtime as runtime


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def commit(repo, message):
    git(repo, "add", ".")
    git(repo, "-c", "user.name=Runtime Test", "-c", "user.email=runtime@example.invalid",
        "commit", "-qm", message)
    return git(repo, "rev-parse", "HEAD")


def evidence(repo, directory):
    source = repo / "src/stockrank"
    record = {
        "git_commit": git(repo, "rev-parse", "HEAD"),
        "lock_sha256": runtime._sha(repo / "uv.lock"),
        "source_sha256": {p.relative_to(source).as_posix(): runtime._sha(p)
                          for p in source.rglob("*.py")},
        "dependencies": {"numpy": "2.5.4"},
    }
    directory.mkdir()
    (directory / "run.json").write_text(json.dumps({"provenance": record}))
    latest = directory / "curves/example/latest.json"
    latest.parent.mkdir(parents=True)
    latest.write_text(json.dumps({"versions": {"python": "3.12.9"}}))
    header = {"purpose": "posttraining_development", "status": "completed",
              "holdout_accessed": False, "provenance": record,
              "files": {"run.json": runtime._sha(directory / "run.json"),
                        "curves/example/latest.json": runtime._sha(latest)}}
    (directory / "manifest.json").write_text(json.dumps(header))
    return record


@pytest.fixture
def project(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src/stockrank").mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / "src/stockrank/__init__.py").write_text('VERSION = "old"\n')
    (repo / "uv.lock").write_text("old lock\n")
    (repo / "pyproject.toml").write_text('[project]\nname="stockrank"\n')
    (repo / ".gitignore").write_text(".venv/\n")
    commit(repo, "old recorded source")
    extension = tmp_path / "extension"
    record = evidence(repo, extension)
    (repo / "src/stockrank/__init__.py").write_text('VERSION = "new"\n')
    (repo / "uv.lock").write_text("new lock\n")
    current = commit(repo, "new notebook source")
    return SimpleNamespace(repo=repo, extension=extension, record=record,
                           current=current, cache=tmp_path / "runtimes")


@pytest.fixture
def fake_install(monkeypatch):
    calls = []
    def install(checkout, version, env, uv):
        calls.append((checkout, version, env.copy()))
        return checkout / ".venv/bin/python", {
            "python": version, "source": [str(checkout / "src/stockrank")],
            "dependencies": {"numpy": "2.5.4"},
        }
    monkeypatch.setattr(runtime, "_install", install)
    return calls


def test_recorded_source_uses_isolated_checkout_and_clean_environment(project, fake_install, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(project.repo / "src"))
    monkeypatch.setenv("PYTHONHOME", "/wrong/python")
    monkeypatch.setenv("VIRTUAL_ENV", str(project.repo / ".venv"))
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/wrong/environment")
    selected = runtime.prepare_recorded_runtime(project.repo, project.extension, project.cache,
                                                allow_fetch=False)
    assert selected.cwd != project.repo
    assert git(selected.cwd, "rev-parse", "HEAD") == project.record["git_commit"]
    assert git(project.repo, "rev-parse", "HEAD") == project.current
    assert git(project.repo, "status", "--porcelain") == ""
    assert '"old"' in (selected.cwd / "src/stockrank/__init__.py").read_text()
    assert selected.python_version == "3.12.9"
    assert fake_install[0][1] == "3.12.9"
    assert all(key not in selected.env for key in
               ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"))
    assert selected.env["MPLBACKEND"] == "Agg"
    again = runtime.prepare_recorded_runtime(project.repo, project.extension, project.cache)
    assert again.cwd == selected.cwd
    (selected.cwd / "src/stockrank/__init__.py").write_text("changed\n")
    with pytest.raises(ValueError, match="checkout has changed"):
        runtime.prepare_recorded_runtime(project.repo, project.extension, project.cache)


def test_changed_commit_record_or_bound_run_is_rejected_before_install(project, fake_install):
    run = project.extension / "run.json"
    run.write_text(run.read_text() + " ")
    with pytest.raises(ValueError, match="hash mismatch"):
        runtime.prepare_recorded_runtime(project.repo, project.extension, project.cache)
    assert not fake_install


def test_recorded_source_hash_drift_cannot_be_solved_by_installing(project, fake_install):
    header = json.loads((project.extension / "manifest.json").read_text())
    header["provenance"]["source_sha256"]["__init__.py"] = "0" * 64
    run = project.extension / "run.json"
    run.write_text(json.dumps({"provenance": header["provenance"]}))
    header["files"]["run.json"] = runtime._sha(run)
    (project.extension / "manifest.json").write_text(json.dumps(header))
    with pytest.raises(ValueError, match="source hashes"):
        runtime.prepare_recorded_runtime(project.repo, project.extension, project.cache)
    assert not fake_install


@pytest.mark.parametrize("relative", [".", ".runtimes", ".."])
def test_runtime_never_writes_inside_or_around_original_checkout(project, fake_install, relative):
    with pytest.raises(ValueError, match="separate"):
        runtime.prepare_recorded_runtime(project.repo, project.extension, project.repo / relative)
    assert not fake_install


def test_credential_bearing_origin_is_not_echoed_or_fetched(project, fake_install):
    header = json.loads((project.extension / "manifest.json").read_text())
    header["provenance"]["git_commit"] = "a" * 40
    run = project.extension / "run.json"
    run.write_text(json.dumps({"provenance": header["provenance"]}))
    header["files"]["run.json"] = runtime._sha(run)
    (project.extension / "manifest.json").write_text(json.dumps(header))
    git(project.repo, "remote", "add", "origin", "https://secret-token@example.invalid/private.git")
    with pytest.raises(RuntimeError, match="credential-free") as error:
        runtime.prepare_recorded_runtime(project.repo, project.extension, project.cache)
    assert "secret-token" not in str(error.value)
    assert not fake_install


def test_fetch_missing_commit_uses_existing_origin_without_changing_original(project, fake_install, tmp_path):
    remote = tmp_path / "remote"
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(project.repo), str(remote)], check=True)
    (remote / "src/stockrank/__init__.py").write_text('VERSION = "remote"\n')
    wanted = commit(remote, "commit available only remotely")
    remote_extension = tmp_path / "remote-extension"
    evidence(remote, remote_extension)
    git(project.repo, "remote", "add", "origin", str(remote))
    with pytest.raises(RuntimeError, match="unavailable locally"):
        runtime.prepare_recorded_runtime(project.repo, remote_extension, project.cache, allow_fetch=False)
    selected = runtime.prepare_recorded_runtime(project.repo, remote_extension, project.cache)
    assert selected.commit == wanted
    assert git(project.repo, "rev-parse", "HEAD") == project.current
    result = subprocess.run(["git", "cat-file", "-e", wanted], cwd=project.repo,
                            capture_output=True, check=False)
    assert result.returncode != 0  # Fetch populated only the isolated repository.


@pytest.mark.parametrize("field,value,error", [
    ("source", ["/new-checkout/src/stockrank"], "another checkout"),
    ("python", "3.12.10", "Python"),
    ("dependencies", {"numpy": "wrong"}, "dependencies"),
])
def test_installed_environment_must_match_source_python_and_versions(project, monkeypatch, field, value, error):
    def wrong_install(checkout, version, env, uv):
        info = {"source": [str(checkout / "src/stockrank")], "python": version,
                "dependencies": {"numpy": "2.5.4"}, field: value}
        return checkout / ".venv/bin/python", info
    monkeypatch.setattr(runtime, "_install", wrong_install)
    with pytest.raises(ValueError, match=error):
        runtime.prepare_recorded_runtime(project.repo, project.extension, project.cache)


def test_mainline_must_match_extension_before_provisioning(project, fake_install, tmp_path):
    mainline = tmp_path / "mainline"
    mainline.mkdir()
    (mainline / "manifest.json").write_text(json.dumps({
        "purpose": "development_validation", "status": "completed",
        "source_sha256": {"__init__.py": "0" * 64}, "dependencies": {"numpy": "2.5.4"},
    }))
    with pytest.raises(ValueError, match="source identities differ"):
        runtime.prepare_recorded_runtime(project.repo, project.extension, project.cache, mainline_dir=mainline)
    assert not fake_install


def test_uv_uses_frozen_lock_and_isolated_python_probe(tmp_path, monkeypatch):
    calls = []
    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout=json.dumps({"python": "3.12.9"}))
    monkeypatch.setattr(runtime.subprocess, "run", run)
    runtime._install(tmp_path, "3.12.9", {"PYTHONNOUSERSITE": "1"}, "uv-test")
    assert calls[0][0] == ["uv-test", "sync", "--frozen", "--python", "3.12.9"]
    assert calls[0][1]["cwd"] == tmp_path
    assert "capture_output" not in calls[0][1]
    assert calls[1][0][1:3] == ["-I", "-c"]


@pytest.mark.parametrize("option", ["download_holdout", "restart_incomplete_fit"])
def test_formal_opt_ins_require_actual_booleans(project, option):
    with pytest.raises(ValueError, match=option):
        runtime.run_formal_at_recorded_version(
            project.repo, "main", project.extension, "snapshot", "work",
            holdout_access_status="unknown", **{option: "False"})


def test_formal_helper_runs_streaming_in_old_environment_and_leaves_initial_work_empty(project, tmp_path, monkeypatch):
    cache = project.repo.parent / ".stockrank-recorded-runtimes"
    cache.mkdir()
    selected = runtime.RecordedRuntime(Path("/old/.venv/bin/python"), Path("/old"),
                                       {"PYTHONNOUSERSITE": "1"}, project.record["git_commit"], "3.12.9")
    monkeypatch.setattr(runtime, "prepare_recorded_runtime", lambda *a, **k: selected)
    work = tmp_path / "formal"
    calls = []
    def formal(command, **kwargs):
        assert not work.exists()
        assert command[:2] == [str(selected.python), "-I"]
        assert Path(command[2]) == runtime._FORMAL_HELPER.resolve()
        assert kwargs == {"cwd": selected.cwd, "env": selected.env, "check": False}
        request = json.loads(Path(command[4]).read_text())
        assert request["download_holdout"] is False
        assert request["restart_incomplete_fit"] is True
        assert not Path(command[4]).is_relative_to(work)
        calls.append(request)
        work.mkdir()
        Path(command[6]).write_text(json.dumps({"status": "completed", "report": str(work / "report")}))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(runtime.subprocess, "run", formal)
    result = runtime.run_formal_at_recorded_version(
        project.repo, tmp_path / "main", project.extension, tmp_path / "snapshot", work,
        holdout_access_status="unknown", holdout_snapshot=tmp_path / "holdout",
        restart_incomplete_fit=True)
    assert result["status"] == "completed" and len(calls) == 1
    assert len(list(work.glob("workbench-receipt-*.json"))) == 1
