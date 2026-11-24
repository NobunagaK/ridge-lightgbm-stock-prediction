"""Guards and artifact boundaries for the standalone synthetic teaching notebooks."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import zipfile

import pytest

from notebooks import teaching


REPO = Path(__file__).resolve().parents[1]


def forbidden(*args, **kwargs):
    pytest.fail("The guard must stop before a process, installation or network request")


def session(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src/stockrank").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("")
    return teaching.TeachingSession(repo, "stage1", output_root=tmp_path / "outputs")


def mock_colab(monkeypatch, download):
    google = ModuleType("google")
    google.__path__ = []
    colab = ModuleType("google.colab")
    colab.files = SimpleNamespace(download=download)
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)


def export_session(tmp_path, monkeypatch):
    lab = session(tmp_path)
    lab.run_dir.mkdir(parents=True)
    lab.ready = True
    lab.metadata = {"lesson": "stage1", "synthetic": True, "holdout_accessed": False}
    monkeypatch.setattr(teaching.importlib.metadata, "version", lambda name: "fixture-version")
    return lab


def test_project_kernel_guard_precedes_environment_install(tmp_path, monkeypatch):
    lab = session(tmp_path)
    monkeypatch.setattr(sys, "prefix", str(lab.repo / ".venv"))
    monkeypatch.setattr(subprocess, "run", forbidden)
    with pytest.raises(RuntimeError, match="独立"):
        lab.prepare()
    assert not lab.run_dir.exists()


def test_relative_output_root_is_fixed_before_subprocess_changes_cwd(tmp_path, monkeypatch):
    lab = session(tmp_path)
    monkeypatch.chdir(tmp_path)
    relative = teaching.TeachingSession(lab.repo, "stage1", output_root="relative-results")
    assert relative.run_dir.is_absolute()
    assert relative.run_dir.parent == tmp_path / "relative-results"


def test_run_rejects_wrong_stage_paths_and_source_changes(tmp_path, monkeypatch):
    lab = session(tmp_path)
    monkeypatch.setattr(subprocess, "run", forbidden)
    with pytest.raises(RuntimeError, match="setup"):
        lab.run("stage1", "records")
    lab.ready = True
    with pytest.raises(ValueError, match="belong"):
        lab.run("stage2", "timeline")
    with pytest.raises(ValueError, match="lowercase"):
        lab.run("stage1", "../escape")
    source = lab.repo / "example.py"
    source.write_text("version=1")
    lab.metadata = {"source_sha256": {"example.py": teaching._sha256(source)}}
    source.write_text("version=2")
    with pytest.raises(RuntimeError, match="源码"):
        lab.run("stage1", "records")


def test_archive_contains_only_registered_artifacts_and_verified_hashes(tmp_path, monkeypatch):
    lab = export_session(tmp_path, monkeypatch)
    tracked = lab.run_dir / "records.json"
    tracked.write_text('{"synthetic":true}')
    (lab.run_dir / "not-in-session.txt").write_text("not a teaching output")
    lab.files.add(tracked)
    mock_colab(monkeypatch, forbidden)
    archive = Path(lab.export())
    with zipfile.ZipFile(archive) as package:
        assert set(package.namelist()) == {"records.json", "manifest.json"}
        assert package.testzip() is None
        manifest = json.loads(package.read("manifest.json"))
        assert manifest["synthetic"] is True
        assert manifest["files"] == {"records.json": hashlib.sha256(tracked.read_bytes()).hexdigest()}


def test_nested_artifacts_keep_model_paths_and_skip_unlisted_files(tmp_path, monkeypatch):
    lab = export_session(tmp_path, monkeypatch)
    root = lab.run_dir / "stage4_work" / "models"
    for spec in ("R1", "L1"):
        child = root / spec
        child.mkdir(parents=True)
        (child / "preprocessor.json").write_text(spec)
    tracked = {p.relative_to(root).as_posix(): teaching._sha256(p) for p in root.rglob("*.json")}
    teaching._json(root / "manifest.json", {"files": tracked})
    (root / "unlisted-secret.txt").write_text("not an artifact")
    lab.include_artifact_tree(root)
    mock_colab(monkeypatch, forbidden)
    with zipfile.ZipFile(lab.export()) as archive:
        assert archive.testzip() is None
        assert archive.read("stage4_work/models/R1/preprocessor.json") == b"R1"
        assert archive.read("stage4_work/models/L1/preprocessor.json") == b"L1"
        assert not any("unlisted" in name for name in archive.namelist())
        manifest = json.loads(archive.read("manifest.json"))
        for relative, digest in manifest["files"].items():
            assert hashlib.sha256(archive.read(relative)).hexdigest() == digest


def test_artifact_registration_rejects_external_paths_escape_and_corruption(tmp_path, monkeypatch):
    lab = export_session(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="child directory"):
        lab.include_artifact_tree(tmp_path)
    root = lab.run_dir / "model"
    root.mkdir()
    file = root / "weights.json"
    file.write_text("old")
    teaching._json(root / "manifest.json", {"files": {"weights.json": teaching._sha256(file)}})
    file.write_text("changed")
    with pytest.raises(ValueError, match="SHA-256"):
        lab.include_artifact_tree(root)
    assert not lab.files
    teaching._json(root / "manifest.json", {"files": {"../outside": "bad"}})
    with pytest.raises(ValueError, match="escaped"):
        lab.include_artifact_tree(root)


def test_export_rejects_string_flag_before_writing(tmp_path, monkeypatch):
    lab = export_session(tmp_path, monkeypatch)
    mock_colab(monkeypatch, forbidden)
    with pytest.raises(TypeError, match="download"):
        lab.export(download="False")
    assert list(lab.run_dir.iterdir()) == []


def test_colab_download_receives_the_completed_archive(tmp_path, monkeypatch):
    lab = export_session(tmp_path, monkeypatch)
    requested = []

    def download(path):
        with zipfile.ZipFile(path) as package:
            assert package.testzip() is None
            assert json.loads(package.read("manifest.json"))["synthetic"] is True
        requested.append(path)

    mock_colab(monkeypatch, download)
    archive = lab.export(download=True)
    assert requested == [archive] and Path(archive).is_file()


def test_download_outside_colab_keeps_the_zip(tmp_path, monkeypatch, capsys):
    lab = export_session(tmp_path, monkeypatch)
    monkeypatch.setitem(sys.modules, "google.colab", None)
    archive = lab.export(download=True)
    assert Path(archive).is_file()
    assert "当前不是 Colab" in capsys.readouterr().out


def test_failed_browser_request_keeps_the_zip(tmp_path, monkeypatch, capsys):
    lab = export_session(tmp_path, monkeypatch)

    def interrupted(path):
        raise RuntimeError("browser unavailable")

    mock_colab(monkeypatch, interrupted)
    archive = lab.export(download=True)
    assert Path(archive).is_file()
    assert "下载请求失败" in capsys.readouterr().out


def test_runner_rejects_unknown_lesson_before_writing(tmp_path):
    target = tmp_path / "output.json"
    result = subprocess.run([
        sys.executable, str(REPO / "notebooks/lesson_runner.py"), "--lesson", "stockrank.data",
        "--step", "download", "--output", str(target),
    ], cwd=REPO, capture_output=True, text=True)
    assert result.returncode != 0
    assert not target.exists()


def test_existing_old_checkout_is_reported_without_clone_or_install(tmp_path, monkeypatch):
    lab = session(tmp_path)
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "old-commit\n")
    monkeypatch.setattr(subprocess, "run", forbidden)
    namespace = {"REPO_PATH": str(lab.repo), "REPO_REF": "main", "EXPECTED_COMMIT": "", "LESSON": "stage1"}
    source = (REPO / "notebooks/_teaching_bootstrap.py").read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="缺少教学文件"):
        exec(compile(source, "teaching-bootstrap", "exec"), namespace)


def test_standalone_notebooks_use_identical_shared_bootstrap_and_clean_outputs():
    canonical = (REPO / "notebooks/_teaching_bootstrap.py").read_text(encoding="utf-8")
    for filename in teaching.LESSONS.values():
        document = json.loads((REPO / "notebooks" / filename).read_text(encoding="utf-8"))
        bootstrap, = [cell for cell in document["cells"] if cell["id"] == "shared-bootstrap"]
        assert "".join(bootstrap["source"]) == canonical
        for cell in document["cells"]:
            if cell["cell_type"] == "code":
                assert cell["execution_count"] is None and cell["outputs"] == []


def test_project_subprocess_has_its_own_noninteractive_backend(tmp_path, monkeypatch):
    import os

    inherited = "module://a_notebook_kernel_backend_not_installed_in_the_project"
    monkeypatch.setenv("MPLBACKEND", inherited)
    lab = session(tmp_path)
    assert lab.env["MPLBACKEND"] == "Agg"
    assert os.environ["MPLBACKEND"] == inherited
    result = subprocess.run([sys.executable, "-c", "import matplotlib; print(matplotlib.get_backend())"],
                            env=lab.env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().lower() == "agg"
