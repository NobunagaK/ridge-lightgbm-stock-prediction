"""Session lifecycle and interrupted index writes, without project computation."""

import errno
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from notebooks import workbench_session as session


SETTINGS = {"workflow": "train_and_evaluate", "source": "existing", "existing_snapshot": "/fixed"}
CHILD = """
import json, os, sys
from notebooks.workbench_session import experiment_dir, release_experiment
root = experiment_dir(sys.argv[1], 'example', json.loads(sys.argv[2]))
if len(sys.argv) > 3:
    os._exit(0)
release_experiment(root)
"""


def child(storage, *, abrupt=False):
    return subprocess.run([sys.executable, "-c", CHILD, str(storage), json.dumps(SETTINGS),
                           *(["abrupt"] if abrupt else [])],
                          cwd=Path(__file__).resolve().parents[1], capture_output=True,
                          text=True, check=False, timeout=10)


@pytest.fixture(autouse=True)
def release_test_locks():
    before = set(session._HELD_LOCKS)
    yield
    for root in set(session._HELD_LOCKS) - before:
        session.release_experiment(root)


def test_same_experiment_survives_close_reopen_and_repairs_display_index(tmp_path):
    root = session.experiment_dir(tmp_path, "example", SETTINGS)
    session.record_step(root, "开发结果", {"包": root / "validation", "可选": None})
    saved = (root / "experiment.json").read_bytes()
    session.release_experiment(root / ".")
    (root / "运行索引.md").write_text("old incomplete view", encoding="utf-8")
    again = session.experiment_dir(tmp_path, "example", dict(reversed(list(SETTINGS.items()))))
    assert again == root
    assert (root / "experiment.json").read_bytes() == saved
    assert "开发结果" in (root / "运行索引.md").read_text()
    assert json.loads(saved)["stages"]["开发结果"] == {"包": str(root / "validation")}


def test_repeated_open_does_not_release_existing_session_when_settings_conflict(tmp_path):
    root = session.experiment_dir(tmp_path, "example", SETTINGS)
    held = session._HELD_LOCKS[root]
    assert session.experiment_dir(tmp_path, "example", SETTINGS) == root
    assert session._HELD_LOCKS[root] is held
    with pytest.raises(ValueError, match="其他数据"):
        session.experiment_dir(tmp_path, "example", {**SETTINGS, "source": "download"})
    assert session._HELD_LOCKS[root] is held
    assert child(tmp_path).returncode != 0
    session.record_step(root, "仍有效", {"状态": "已核验"})


def test_storage_alias_uses_one_canonical_session_key(tmp_path):
    storage = tmp_path / "storage"
    storage.mkdir()
    actual = tmp_path / "actual-experiments"
    actual.mkdir()
    (storage / "experiments").symlink_to(actual, target_is_directory=True)
    root = session.experiment_dir(storage, "example", SETTINGS)
    assert root == actual / "example"
    session.release_experiment(storage / "experiments/example")
    assert root not in session._HELD_LOCKS


def test_fresh_conflicting_open_releases_lock_and_never_changes_existing_index(tmp_path):
    root = session.experiment_dir(tmp_path, "example", SETTINGS)
    session.release_experiment(root)
    saved = (root / "experiment.json").read_bytes()
    with pytest.raises(ValueError, match="其他数据"):
        session.experiment_dir(tmp_path, "example", {"source": "download"})
    assert root not in session._HELD_LOCKS
    assert (root / "experiment.json").read_bytes() == saved
    assert child(tmp_path).returncode == 0


def test_interrupted_markdown_write_preserves_json_and_releases_first_lock(tmp_path, monkeypatch):
    save = session._save
    def interrupted(path, text):
        if path.name == "运行索引.md":
            raise OSError("simulated Drive disconnect")
        save(path, text)
    with monkeypatch.context() as patch:
        patch.setattr(session, "_save", interrupted)
        with pytest.raises(OSError, match="disconnect"):
            session.experiment_dir(tmp_path, "example", SETTINGS)
    root = tmp_path / "experiments/example"
    assert root not in session._HELD_LOCKS
    assert json.loads((root / "experiment.json").read_text())["settings"] == SETTINGS
    assert child(tmp_path).returncode == 0
    assert (root / "运行索引.md").is_file()


def test_failed_record_projection_is_repaired_without_losing_committed_step(tmp_path, monkeypatch):
    root = session.experiment_dir(tmp_path, "example", SETTINGS)
    save = session._save
    def interrupted(path, text):
        if path.suffix == ".md":
            raise OSError("projection unavailable")
        save(path, text)
    with monkeypatch.context() as patch:
        patch.setattr(session, "_save", interrupted)
        with pytest.raises(OSError):
            session.record_step(root, "完成阶段", {"结果": "fixed artifact"})
    session.experiment_dir(tmp_path, "example", SETTINGS)
    assert "fixed artifact" in (root / "运行索引.md").read_text()


@pytest.mark.parametrize("contents", ["{truncated", '{"settings":{},"stages":[]}'])
def test_broken_canonical_index_is_not_guessed_from_other_files(tmp_path, contents):
    root = tmp_path / "experiments/example"
    root.mkdir(parents=True)
    (root / "experiment.json").write_text(contents)
    with pytest.raises(ValueError):
        session.experiment_dir(tmp_path, "example", SETTINGS)
    assert root not in session._HELD_LOCKS
    assert (root / "experiment.json").read_text() == contents


def test_missing_canonical_index_with_existing_outputs_is_rejected(tmp_path):
    root = tmp_path / "experiments/example"
    root.mkdir(parents=True)
    (root / "validation_result.json").write_text("{}")
    with pytest.raises(ValueError, match="缺少 experiment.json"):
        session.experiment_dir(tmp_path, "example", SETTINGS)
    assert root not in session._HELD_LOCKS
    assert not (root / "experiment.json").exists()


def test_process_exclusion_release_and_abrupt_exit(tmp_path):
    root = session.experiment_dir(tmp_path, "example", SETTINGS)
    blocked = child(tmp_path)
    assert blocked.returncode != 0 and "无法锁定实验目录" in blocked.stderr
    session.release_experiment(root)
    session.release_experiment(root)  # Idempotent, including after a completed run.
    assert child(tmp_path, abrupt=True).returncode == 0
    assert session.experiment_dir(tmp_path, "example", SETTINGS) == root


def test_drive_unsupported_flock_falls_back_to_local_process_exclusion(tmp_path, monkeypatch):
    file_lock = session._file_lock
    root = tmp_path / "experiments/example"
    def unsupported_on_drive(path):
        if path.parent == root:
            raise OSError(errno.EOPNOTSUPP, "Drive does not implement flock")
        return file_lock(path)
    monkeypatch.setattr(session, "_file_lock", unsupported_on_drive)
    with pytest.warns(RuntimeWarning, match="本机进程锁"):
        assert session.experiment_dir(tmp_path, "example", SETTINGS) == root
    assert child(tmp_path).returncode != 0
    session.release_experiment(root)
    assert child(tmp_path).returncode == 0


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork is a POSIX-only lifecycle")
def test_forked_child_cannot_reuse_inherited_session_ownership(tmp_path):
    root = session.experiment_dir(tmp_path, "example", SETTINGS)
    pid = os.fork()
    if pid == 0:
        try:
            session.experiment_dir(tmp_path, "example", SETTINGS)
        except RuntimeError:
            os._exit(0)
        except BaseException:
            os._exit(2)
        os._exit(1)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert child(tmp_path).returncode != 0  # Child cleanup did not unlock its parent.
    session.release_experiment(root)


def test_record_step_requires_an_owned_session(tmp_path):
    root = session.experiment_dir(tmp_path, "example", SETTINGS)
    session.release_experiment(root)
    with pytest.raises(RuntimeError, match="先通过 experiment_dir"):
        session.record_step(root, "未持锁", {"状态": "不能写入"})


def test_failed_atomic_replace_cleans_temporary_file_and_releases_lock(tmp_path, monkeypatch):
    replace = Path.replace
    def fail(path, destination):
        if Path(destination).name == "experiment.json":
            raise OSError("atomic replace failed")
        return replace(path, destination)
    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        session.experiment_dir(tmp_path, "example", SETTINGS)
    root = tmp_path / "experiments/example"
    assert root not in session._HELD_LOCKS
    assert {p.name for p in root.iterdir()} == {".workbench.lock"}
