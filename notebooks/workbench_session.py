"""Persistent settings and a recoverable index for one named experiment.

Locks coordinate processes on the same machine. A supported storage-level
advisory lock is retained too; Google Drive does not promise exclusion between
different Colab VMs. Run one VM per experiment. This session fallback does not
change native input, final-fit or holdout-journal locking requirements.
"""

import atexit
import errno
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, gettempdir
import warnings


_HELD_LOCKS = {}
_LOCAL_LOCK_DIR = Path(gettempdir()) / "stockrank-workbench-locks"
_UNSUPPORTED_LOCK = {errno.ENOSYS, errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP}


def _file_lock(lockfile):
    if lockfile.is_symlink():
        raise ValueError("实验锁不能是符号链接。")
    stream = lockfile.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            if not lockfile.stat().st_size:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        stream.close()
        raise
    return stream


def _discard_inherited_locks():
    # A forked worker does not own its parent's session. Closing its inherited
    # descriptor leaves the parent's descriptor and operating-system lock held.
    for root, (pid, streams) in list(_HELD_LOCKS.items()):
        if pid != os.getpid():
            for stream in streams:
                stream.close()
            del _HELD_LOCKS[root]


def _lock_experiment(root):
    _discard_inherited_locks()
    if root in _HELD_LOCKS:
        return False
    _LOCAL_LOCK_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(str(root).encode("utf-8")).hexdigest()
    streams = []
    try:
        streams.append(_file_lock(_LOCAL_LOCK_DIR / (key + ".lock")))
        try:
            streams.append(_file_lock(root / ".workbench.lock"))
        except OSError as exc:
            if exc.errno not in _UNSUPPORTED_LOCK:
                raise
            warnings.warn("存储不支持工作台文件锁，已使用本机进程锁；不要在另一台 Colab "
                          "同时运行此实验。后续原生阶段仍会检查各自的锁。", RuntimeWarning, stacklevel=2)
    except BaseException as exc:
        for stream in reversed(streams):
            stream.close()
        if isinstance(exc, OSError):
            raise RuntimeError(f"无法锁定实验目录，请检查其他活动会话及存储权限：{root}") from exc
        raise
    _HELD_LOCKS[root] = (os.getpid(), streams)
    return True


def release_experiment(root):
    """Release this process's session; repeated releases are harmless."""
    _discard_inherited_locks()
    held = _HELD_LOCKS.pop(Path(root).expanduser().resolve(), None)
    if held is not None:
        for stream in reversed(held[1]):
            stream.close()


@atexit.register
def _close_locks():
    for root in list(_HELD_LOCKS):
        release_experiment(root)


def _save(path, text):
    # Each file is replaced separately. JSON is authoritative; reopening repairs
    # a missing/stale Markdown projection if the second replacement was interrupted.
    if path.is_symlink():
        raise ValueError("实验索引不能是符号链接。")
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix="." + path.name, delete=False) as file:
            temporary = Path(file.name)
            file.write(text)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read_index(path):
    if path.is_symlink():
        raise ValueError("实验索引不能是符号链接。")
    index = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(index, dict) or not isinstance(index.get("settings"), dict)
            or not isinstance(index.get("stages"), dict)
            or any(not isinstance(entries, dict) for entries in index["stages"].values())):
        raise ValueError("experiment.json 格式不完整；请恢复原文件，不会从展示索引猜测实验设置。")
    return index


def _write_index(root, index):
    _save(root / "experiment.json", json.dumps(index, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    lines = [f"# {root.name}", "", f"项目目录：`{root}`", "",
             "再次运行时使用相同的实验名与来源。完整开发输入和结果的位置见下表。", "",
             "| 步骤 | 内容 | 路径或状态 |", "| --- | --- | --- |"]
    for stage, entries in index["stages"].items():
        for name, value in entries.items():
            lines.append(f"| {stage} | {name} | `{value}` |")
    _save(root / "运行索引.md", "\n".join(lines) + "\n")


def experiment_dir(storage_dir, name, settings):
    """Open one named experiment, rejecting conflicting input choices on restart."""
    if not isinstance(name, str) or not re.fullmatch(r"[\w-][\w.-]{0,79}", name):
        raise ValueError("实验名须为 1–80 个字母、数字、中文、下划线、短横线或点，不可含路径。")
    if not isinstance(settings, dict):
        raise ValueError("实验设置必须为 JSON 对象。")
    settings_json = json.dumps(settings, sort_keys=True, allow_nan=False)
    settings = json.loads(settings_json)
    root = Path(storage_dir).expanduser().resolve() / "experiments" / name
    if root.is_symlink():
        raise ValueError("实验目录不能是符号链接。")
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    state = root / "experiment.json"
    acquired = _lock_experiment(root)
    try:
        if state.is_file():
            saved = _read_index(state)
            if json.dumps(saved["settings"], sort_keys=True, allow_nan=False) != settings_json:
                raise ValueError(f"此实验名已绑定其他数据或工作流。请恢复原设置或使用新的实验名：{root}")
        elif any(path.name != ".workbench.lock" for path in root.iterdir()):
            raise ValueError(f"目录已有内容但缺少 experiment.json；请检查原目录或使用新实验名：{root}")
        else:
            saved = {"settings": settings, "stages": {"开始": {"实验目录": str(root)}}}
        _write_index(root, saved)
    except BaseException:
        if acquired:
            release_experiment(root)
        raise
    return root


def record_step(root, stage, entries):
    root = Path(root).expanduser().resolve()
    _discard_inherited_locks()
    if root not in _HELD_LOCKS:
        raise RuntimeError("请先通过 experiment_dir 打开并锁定实验，再记录步骤。")
    if not isinstance(stage, str) or not stage or not isinstance(entries, dict):
        raise ValueError("步骤名称须为非空字符串，内容须为字典。")
    index = _read_index(root / "experiment.json")
    index["stages"][stage] = {key: str(value) for key, value in entries.items() if value is not None}
    _write_index(root, index)
