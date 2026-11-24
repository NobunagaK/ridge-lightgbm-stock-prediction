"""Atomic, relocatable bundles linked by the digest of their manifest."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from stockrank.data import sha256_file
from stockrank.evaluation.runner import _files
from stockrank.posttraining.artifacts import read_json, write_json


def _regular_files(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a local bundle directory: {root}")
    return sorted(_files(root))


def manifest_hash(path):
    root = Path(path)
    manifest = root / "manifest.json"
    if root.is_symlink() or manifest.is_symlink() or not manifest.is_file():
        raise ValueError(f"Missing regular manifest in {root}")
    return sha256_file(manifest)


def copy_tree(source, destination):
    """Copy regular inputs without importing an external link into a run."""
    source, destination = Path(source), Path(destination)
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("Cannot retain an input inside itself")
    _regular_files(source)
    shutil.copytree(source, destination, symlinks=True, copy_function=shutil.copyfile)
    _regular_files(destination)


def publish(parent, kind, build, *, name=None):
    """Publish one complete generation; callers validate existing named generations."""
    parent = Path(parent)
    name = uuid4().hex if name is None else name
    if not isinstance(name, str) or not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError("Invalid bundle name")
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / name
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Bundle already exists: {destination}")
    with TemporaryDirectory(dir=parent, prefix=".building-") as tmp:
        stage = Path(tmp) / "payload"
        stage.mkdir()
        metadata = build(stage)
        files = _regular_files(stage)
        if not isinstance(metadata, dict) or metadata.keys() & {"artifact_type", "schema_version", "files"}:
            raise ValueError("Unexpected bundle header")
        if not files or "manifest.json" in files:
            raise ValueError("Expected payload files and a single generated root manifest")
        inventory = {key: sha256_file(stage / key) for key in files}
        write_json(stage / "manifest.json", dict(metadata, artifact_type=kind, schema_version=1, files=inventory))
        for key in [*files, "manifest.json"]:
            (stage / key).chmod(0o444)
        stage.rename(destination)
    return destination


def verify_bundle(path, kind):
    root = Path(path)
    files = set(_regular_files(root))
    if "manifest.json" not in files:
        raise ValueError("Missing bundle manifest")
    header = read_json(root / "manifest.json")
    if (not isinstance(header, dict) or header.get("artifact_type") != kind
            or type(header.get("schema_version")) is not int or header["schema_version"] != 1):
        raise ValueError(f"Unexpected bundle type/version; expected {kind}")
    digests = header.get("files")
    if not isinstance(digests, dict) or not digests or files - {"manifest.json"} != set(digests):
        raise ValueError("Bundle inventory differs from manifest")
    for key, recorded in digests.items():
        if sha256_file(root / key) != recorded:
            raise ValueError(f"Bundle SHA-256 mismatch for {key}")
    return header
