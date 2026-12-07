"""Run the formal orchestrator against the development artifacts' recorded source.

This module uses only the standard library. It prepares an isolated checkout;
the original stockrank freeze and artifact verifiers still decide admissibility.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from uuid import uuid4


_FORMAL_HELPER = Path(__file__).with_name("workbench_formal.py")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Recorded runtime evidence must be an ordinary file")
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate field in recorded runtime evidence")
            result[key] = value
        return result
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs)


def _relative(name):
    path = PurePosixPath(name) if isinstance(name, str) else None
    if (path is None or not name or "\\" in name or path.is_absolute()
            or ".." in path.parts or path.as_posix() != name or ":" in name):
        raise ValueError("Unsafe path in recorded source inventory")
    return path


def _bound_file(root, name, files):
    path = root.joinpath(*_relative(name).parts)
    if (any(part.is_symlink() for part in (path, *path.parents) if part != root.parent)
            or not path.is_file() or _sha(path) != files.get(name)):
        raise ValueError("Recorded runtime evidence hash mismatch: " + name)
    return path


def _record(extension_dir):
    root = Path(extension_dir).resolve()
    manifest = _read(root / "manifest.json")
    if (manifest.get("purpose") != "posttraining_development"
            or manifest.get("status") != "completed" or manifest.get("holdout_accessed") is not False):
        raise ValueError("A completed development post-training package is required")
    files = manifest.get("files", {})
    run = _read(_bound_file(root, "run.json", files))
    record = manifest.get("provenance")
    if not isinstance(record, dict) or record != run.get("provenance"):
        raise ValueError("Development provenance differs from its retained run record")
    commit, lock = record.get("git_commit"), record.get("lock_sha256")
    if (not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", commit)
            or not isinstance(lock, str) or not re.fullmatch(r"[0-9a-f]{64}", lock)):
        raise ValueError("Development package needs a full Git commit and lock SHA-256")
    sources, dependencies = record.get("source_sha256"), record.get("dependencies")
    if not isinstance(sources, dict) or not sources or not isinstance(dependencies, dict) or not dependencies:
        raise ValueError("Development source and dependency identities are required")
    for name, digest in sources.items():
        _relative(name)
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid recorded source hash")
    if any(not isinstance(k, str) or not isinstance(v, str) or not v for k, v in dependencies.items()):
        raise ValueError("Invalid recorded dependency versions")
    # Older E provenance omitted Python, but retained curve versions record it.
    versions = {record[k] for k in ("python", "python_version") if record.get(k)}
    for name in files:
        if re.fullmatch(r"(?:curves|ablations)/[^/]+/latest\.json", name):
            version = _read(_bound_file(root, name, files)).get("versions", {}).get("python")
            if version:
                versions.add(version)
    if len(versions) > 1 or any(not isinstance(v, str) or not re.fullmatch(r"3\.12\.\d+", v) for v in versions):
        raise ValueError("Recorded Python versions must agree on one Python 3.12 release")
    return record, next(iter(versions), "3.12")


def _environment():
    env = os.environ.copy()
    for name in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "UV_PROJECT_ENVIRONMENT",
                 "UV_PYTHON", "UV_PROJECT", "UV_WORKING_DIRECTORY", "GIT_DIR",
                 "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        env.pop(name, None)
    env.update(PYTHONNOUSERSITE="1", MPLBACKEND="Agg", GIT_TERMINAL_PROMPT="0")
    return env


def _git(repo, *arguments, env):
    # Git errors can repeat credential-bearing configuration; never echo stderr.
    return subprocess.run(["git", *arguments], cwd=repo, env=env,
                          capture_output=True, text=True, check=False)


def _check_source(checkout, record, env):
    head = _git(checkout, "rev-parse", "HEAD", env=env)
    dirty = _git(checkout, "status", "--porcelain", "--untracked-files=all", env=env)
    if head.returncode or head.stdout.strip() != record["git_commit"] or dirty.returncode or dirty.stdout:
        raise ValueError("Recorded checkout has changed; preserve it and use a new runtime directory")
    source = checkout / "src/stockrank"
    if source.is_symlink() or source.parent.is_symlink():
        raise ValueError("Recorded source must remain inside its checkout")
    actual = {p.relative_to(source).as_posix(): _sha(p) for p in source.rglob("*.py")}
    if any(p.is_symlink() for p in source.rglob("*")) or actual != record["source_sha256"]:
        raise ValueError("Recorded commit does not reproduce the development source hashes")
    lock = checkout / "uv.lock"
    if lock.is_symlink() or not lock.is_file() or _sha(lock) != record["lock_sha256"]:
        raise ValueError("Recorded commit does not reproduce the development dependency lock")


def _checkout(repo, runtime_root, record, env, allow_fetch):
    commit = record["git_commit"]
    target = runtime_root / commit
    if target.is_symlink():
        raise ValueError("Recorded checkout cannot be a symbolic link")
    if target.exists():
        _check_source(target, record, env)
        return target
    runtime_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=runtime_root) as temporary:
        stage = Path(temporary) / "checkout"
        clone = _git(repo, "clone", "--no-hardlinks", "--no-checkout", "--", str(repo), str(stage), env=env)
        if clone.returncode:
            raise RuntimeError("Cannot copy local Git objects into an isolated runtime checkout")
        present = _git(stage, "cat-file", "-e", commit + "^{commit}", env=env)
        if present.returncode:
            origin = _git(repo, "remote", "get-url", "origin", env=env)
            url = origin.stdout.strip()
            parsed = urlsplit(url)
            if not allow_fetch or origin.returncode or not url:
                raise RuntimeError("Recorded commit is unavailable locally; fetch it with the original repository's access, then retry")
            if parsed.scheme in {"https", "http"} and (parsed.username or parsed.password):
                raise RuntimeError("Use a credential-free origin URL and existing Git credentials, then retry")
            fetched = _git(stage, "fetch", "--no-tags", "--", url, commit, env=env)
            if fetched.returncode:
                raise RuntimeError("Cannot fetch the recorded commit; restore repository access or fetch it in the original checkout, then retry. Do not put a token in the URL")
        checked = _git(stage, "checkout", "--detach", commit, env=env)
        if checked.returncode:
            raise RuntimeError("Cannot check out the recorded development commit")
        _check_source(stage, record, env)
        stage.rename(target)
    return target


def _install(checkout, python_version, env, uv_executable):
    if (checkout / ".venv").is_symlink():
        raise ValueError("Recorded virtual environment cannot point outside its checkout")
    uv = uv_executable or shutil.which("uv")
    if not uv:
        raise RuntimeError("Install uv in the notebook controller environment, then retry")
    result = subprocess.run([str(uv), "sync", "--frozen", "--python", python_version],
                            cwd=checkout, env=env, check=False)
    if result.returncode:
        raise RuntimeError("Cannot install the recorded locked environment; inspect the installation error and retry without changing uv.lock")
    python = checkout / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    probe = subprocess.run([
        str(python), "-I", "-c",
        "import json,platform,importlib.metadata as m,stockrank; "
        "print(json.dumps({'python':platform.python_version(),'source':list(stockrank.__path__),"
        "'dependencies':{d.metadata['Name'].lower():d.version for d in m.distributions()}}))",
    ], cwd=checkout, env=env, capture_output=True, text=True, check=False)
    if probe.returncode:
        raise RuntimeError("Cannot load stockrank from the isolated project interpreter")
    return python, json.loads(probe.stdout)


@dataclass(frozen=True)
class RecordedRuntime:
    python: Path
    cwd: Path
    env: dict
    commit: str
    python_version: str


def prepare_recorded_runtime(repo, extension_dir, runtime_root, *, mainline_dir=None,
                             allow_fetch=True, uv_executable=None):
    """Select, verify and provision the recorded source without editing ``repo``."""
    if type(allow_fetch) is not bool:
        raise ValueError("allow_fetch must be a boolean")
    repo, runtime_root = Path(repo).resolve(), Path(runtime_root).resolve()
    if runtime_root == repo or repo.is_relative_to(runtime_root) or runtime_root.is_relative_to(repo):
        raise ValueError("Runtime directory must be separate from the source checkout")
    record, python_version = _record(extension_dir)
    expected_dependencies = dict(record["dependencies"])
    if mainline_dir is not None:
        main = _read(Path(mainline_dir) / "manifest.json")
        if main.get("purpose") != "development_validation" or main.get("status") != "completed":
            raise ValueError("A completed mainline development package is required")
        sources, dependencies = main.get("source_sha256"), main.get("dependencies")
        if not isinstance(sources, dict) or not sources or not isinstance(dependencies, dict) or not dependencies:
            raise ValueError("Mainline source and dependency identities are required")
        for name, digest in sources.items():
            if record["source_sha256"].get(name) != digest:
                raise ValueError("Mainline and extension development source identities differ")
        for name, version in dependencies.items():
            if not isinstance(name, str) or not isinstance(version, str) or not version:
                raise ValueError("Invalid mainline dependency versions")
            if name in expected_dependencies and expected_dependencies[name] != version:
                raise ValueError("Mainline and extension dependency versions differ")
            expected_dependencies[name] = version
    env = _environment()
    checkout = _checkout(repo, runtime_root, record, env, allow_fetch)
    python, info = _install(checkout, python_version, env, uv_executable)
    if (not re.fullmatch(r"3\.12\.\d+", info.get("python", ""))
            or python_version != "3.12" and info["python"] != python_version):
        raise ValueError("Installed Python differs from the recorded Python 3.12 version")
    if [str(Path(p).resolve()) for p in info.get("source", [])] != [str(checkout / "src/stockrank")]:
        raise ValueError("The selected interpreter imported stockrank from another checkout")
    if any(info.get("dependencies", {}).get(name.lower()) != version for name, version in expected_dependencies.items()):
        raise ValueError("Installed dependencies differ from the development artifacts")
    _check_source(checkout, record, env)
    return RecordedRuntime(python, checkout, env, record["git_commit"], info["python"])


def run_formal_at_recorded_version(repo, mainline, posttraining, snapshot, work_dir, *,
                                   holdout_access_status, download_holdout=False,
                                   holdout_snapshot=None, access_dir=None,
                                   restart_incomplete_fit=False):
    """Run the current pure controller with the recorded stockrank installation.

    Output streams stay attached to the caller. Native stages retain their own
    state; a failed attempt must be recovered there, never relabelled complete.
    """
    if type(download_holdout) is not bool:
        raise ValueError("download_holdout must be a boolean")
    if type(restart_incomplete_fit) is not bool:
        raise ValueError("restart_incomplete_fit must be a boolean")
    repo, work = Path(repo).resolve(), Path(work_dir).resolve()
    runtime_root = repo.parent / ".stockrank-recorded-runtimes"
    runtime = prepare_recorded_runtime(repo, posttraining, runtime_root, mainline_dir=mainline)
    request = {name: str(Path(value).resolve()) for name, value in {
        "mainline": mainline, "posttraining": posttraining, "snapshot": snapshot,
        "work_dir": work,
    }.items()}
    request.update(holdout_access_status=holdout_access_status, download_holdout=download_holdout,
                   restart_incomplete_fit=restart_incomplete_fit,
                   holdout_snapshot=str(Path(holdout_snapshot).resolve()) if holdout_snapshot is not None else None,
                   access_dir=str(Path(access_dir).resolve()) if access_dir is not None else None)
    receipt = work / ("workbench-receipt-" + uuid4().hex + ".json")
    print("Formal runtime:", runtime.commit, "Python", runtime.python_version, flush=True)
    # Keep the request outside work_dir: a new formal run requires an empty directory.
    with TemporaryDirectory(prefix=".request-", dir=runtime_root) as temporary:
        request_path = Path(temporary) / "request.json"
        request_path.write_text(json.dumps(request, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        result = subprocess.run([
            str(runtime.python), "-I", str(_FORMAL_HELPER.resolve()),
            "--request", str(request_path), "--receipt", str(receipt),
        ], cwd=runtime.cwd, env=runtime.env, check=False)
    if result.returncode:
        raise RuntimeError(f"Formal run exited with code {result.returncode}; inspect {work / 'state.json'} and retained stage outputs before retrying")
    result = _read(receipt)
    print("Formal run receipt:", receipt, flush=True)
    return result
