"""Verified ZIP backups of completed validation packages, using only the standard library.

Call the method's native verifier before this helper. This module checks copied
bytes and package boundaries; it does not re-run model or selection semantics.
"""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
from tempfile import TemporaryDirectory
import zipfile


_PURPOSES = {"mainline": "development_validation", "posttraining": "posttraining_development"}


def _digest(stream):
    checksum = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(block)
    return checksum.hexdigest()


def _source_inventory(root, purpose):
    """Reject extra files rather than silently backing up unrelated credentials."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Validation result must be an ordinary directory")
    actual = set()
    for folder, directories, files in os.walk(root, followlinks=False):
        for name in directories:
            if (Path(folder) / name).is_symlink():
                raise ValueError("Validation backup refuses symbolic links")
        for name in files:
            path = Path(folder) / name
            if not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError("Validation backup requires ordinary files")
            actual.add(path.relative_to(root).as_posix())
    if "manifest.json" not in actual:
        raise ValueError("Validation manifest is missing")
    raw = (root / "manifest.json").read_bytes()
    header = json.loads(raw)
    if (header.get("schema_version") != 1 or header.get("purpose") != purpose
            or header.get("status") != "completed"):
        raise ValueError("Backup requires a completed validation package of the requested method")
    files = header.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Validation manifest must register its files")
    for relative, checksum in files.items():
        path = PurePosixPath(relative)
        if (not relative or "\\" in relative or path.is_absolute() or ".." in path.parts
                or path.as_posix() != relative or relative == "manifest.json"
                or not isinstance(checksum, str) or len(checksum) != 64
                or any(c not in "0123456789abcdef" for c in checksum)):
            raise ValueError("Invalid validation manifest file registration")
    registered = {"manifest.json", *files}
    if purpose == _PURPOSES["posttraining"]:
        # E's native manifest excludes interrupted atomic-write temporaries.
        # Only unregistered ordinary files qualify; links were rejected above.
        actual = {relative for relative in actual
                  if relative in registered or not PurePosixPath(relative).name.endswith(".tmp")}
    if actual != registered:
        raise ValueError("Validation directory contains missing or unregistered files")
    expected = {**files, "manifest.json": hashlib.sha256(raw).hexdigest()}
    for relative, checksum in expected.items():
        with (root / relative).open("rb") as stream:
            if _digest(stream) != checksum:
                raise ValueError("Validation source content differs from its manifest")
    return expected


def _verify_archive(path, prefix, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Validation archive must be an ordinary ZIP file")
    try:
        with zipfile.ZipFile(path) as package:
            names = package.namelist()
            if len(names) != len(set(names)) or set(names) != {prefix + name for name in expected}:
                raise ValueError("Validation ZIP inventory differs from the source package")
            if package.testzip() is not None:
                raise ValueError("Validation ZIP CRC verification failed")
            for relative, checksum in expected.items():
                with package.open(prefix + relative) as stream:
                    if _digest(stream) != checksum:
                        raise ValueError("Validation ZIP content differs from the source manifest")
    except (zipfile.BadZipFile, EOFError, RuntimeError) as exc:
        raise ValueError("Validation ZIP is corrupt or unreadable") from exc


def backup_validation(method, result_dir, archive_dir) -> Path:
    """Archive one already-verified completed run; never replace an existing ZIP.

    The member layout is ``<method>_validation/<run_id>/...``. A run ID and
    manifest digest identify the ZIP. Repeated calls verify and reuse it; a
    corrupt existing archive is retained and rejected. A sibling lock prevents
    simultaneous publishers using this helper. After a hard process stop, inspect
    any retained lock/staging directory before manually removing it and retrying.
    """
    if method not in _PURPOSES:
        raise ValueError("method must be mainline or posttraining")
    source = Path(result_dir).absolute()
    destination = Path(archive_dir).resolve()
    if destination.is_relative_to(source.resolve()):
        raise ValueError("Archive directory must be outside the validation package")
    expected = _source_inventory(source, _PURPOSES[method])
    if source.name in {"", ".", ".."} or "\\" in source.name:
        raise ValueError("Validation run ID must be a directory name")
    prefix = f"{method}_validation/{source.name}/"
    name = f"{method}_validation-{source.name}-{expected['manifest.json'][:16]}.zip"
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / name
    lock = destination / ("." + name + ".lock")
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise FileExistsError("Archive creation is active or a previous lock needs inspection") from exc
    try:
        if target.exists() or target.is_symlink():
            _verify_archive(target, prefix, expected)
        else:
            # Compress on local disk; only the verified ZIP is copied to Drive.
            with TemporaryDirectory(prefix="stockrank-validation-") as temporary:
                local = Path(temporary) / name
                with zipfile.ZipFile(local, "x", compression=zipfile.ZIP_DEFLATED) as package:
                    for relative in sorted(expected):
                        package.write(source / relative, prefix + relative)
                _verify_archive(local, prefix, expected)
                if _source_inventory(source, _PURPOSES[method]) != expected:
                    raise ValueError("Validation source changed while creating the backup")
                staged = lock / "archive.partial"
                shutil.copyfile(local, staged)
                _verify_archive(staged, prefix, expected)
                if target.exists() or target.is_symlink():
                    raise FileExistsError("Archive destination appeared during publication")
                os.replace(staged, target)
            _verify_archive(target, prefix, expected)
        if _source_inventory(source, _PURPOSES[method]) != expected:
            raise ValueError("Validation source changed while verifying the backup")
        return target
    finally:
        shutil.rmtree(lock)
