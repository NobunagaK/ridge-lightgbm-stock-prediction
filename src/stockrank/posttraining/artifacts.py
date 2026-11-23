"""Finite JSON, immutable input copies and manifests for extension artifacts."""

from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import shutil
from uuid import uuid4

import numpy as np
import pandas as pd

from stockrank.data import sha256_file, verify_snapshot
from stockrank.features import FEATURE_GROUPS
from stockrank.panel import SOURCE_MANIFEST_NAME, panel_provenance, resolve_panel_provenance
from stockrank.persistence import _read_json
from stockrank.splits import load_panel


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if value is pd.NA or value is pd.NaT or value is None:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def write_json(path, value):
    """Commit a complete record on the local filesystem, never truncate the old one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")


def read_json(path):
    return _read_json(path)


def provenance():
    source = Path(__file__).parents[1]
    repository = source.parents[1]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repository,
                            capture_output=True, text=True, check=False)
    lock = repository / "uv.lock"
    return {"source_sha256": {p.relative_to(source).as_posix(): sha256_file(p)
                              for p in sorted(source.rglob("*.py"))},
            "dependencies": {name: version(name) for name in ("numpy", "scipy", "pandas", "scikit-learn")},
            "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "lock_sha256": sha256_file(lock) if lock.exists() else None}


def new_directory(parent):
    path = Path(parent).resolve() / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=False)
    return path


def _panel_header(manifest):
    if (manifest.get("purpose") != "development_panel"
            or "panel.csv" not in manifest.get("files", {})
            or manifest.get("audit", {}).get("status") != "checks_passed"
            or manifest.get("feature_groups") != {k: list(v) for k, v in FEATURE_GROUPS.items()}):
        raise ValueError("Post-training requires an audited development panel")


def panel_input(path, *, source_snapshot=None):
    root = Path(path).resolve()
    manifest = panel_provenance(root, source_snapshot=source_snapshot)
    _panel_header(manifest)
    panel = load_panel(root / "panel.csv")
    if len(panel) != manifest["audit"].get("rows"):
        raise ValueError("Panel rows differ from source audit")
    return panel, manifest


def copy_panel_inputs(path, inputs_dir, *, source_snapshot=None):
    """Copy original input bytes and verified provenance, without relabelling inputs."""
    root, target = Path(path), Path(inputs_dir)
    manifest = panel_provenance(root, source_snapshot=source_snapshot)
    _panel_header(manifest)
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / "panel.csv", target / "panel.csv")
    shutil.copyfile(root / "manifest.json", target / "source_panel_manifest.json")
    source = (Path(source_snapshot) / "manifest.json" if source_snapshot is not None
              else root / SOURCE_MANIFEST_NAME)
    if source.exists():
        shutil.copyfile(source, target / SOURCE_MANIFEST_NAME)
    elif (target / SOURCE_MANIFEST_NAME).exists():
        raise ValueError("Cannot retain stale panel-source evidence in an output package")
    return manifest


def panel_copy_provenance(root):
    """Recover the same source classification from exported or downstream inputs."""
    root = Path(root)
    manifest = read_json(root / "inputs/source_panel_manifest.json")
    if manifest.get("files", {}).get("panel.csv") != sha256_file(root / "inputs/panel.csv"):
        raise ValueError("Retained panel differs from source provenance")
    source_path = root / "inputs" / SOURCE_MANIFEST_NAME
    source = read_json(source_path) if source_path.exists() else None
    digest = sha256_file(source_path) if source_path.exists() else None
    if SOURCE_MANIFEST_NAME in manifest.get("files", {}) and digest != manifest["files"][SOURCE_MANIFEST_NAME]:
        raise ValueError("Retained panel is missing or has changed its registered source evidence")
    return resolve_panel_provenance(manifest, source_manifest=source, source_digest=digest)


def copy_retained_panel_inputs(root, inputs_dir):
    """Preserve the verified panel/source pair while final-fit and prediction copy it."""
    root, target = Path(root), Path(inputs_dir)
    manifest = panel_copy_provenance(root)
    _panel_header(manifest)
    target.mkdir(parents=True, exist_ok=True)
    for name in ("panel.csv", "source_panel_manifest.json", SOURCE_MANIFEST_NAME):
        source = root / "inputs" / name
        if source.exists():
            shutil.copyfile(source, target / name)
        elif (target / name).exists():
            raise ValueError("Cannot retain stale panel-source evidence in an output package")
    return manifest


def finish_manifest(root, purpose, status, **extra):
    root = Path(root)
    manifest = {"schema_version": 1, "purpose": purpose, "status": status,
                "holdout_accessed": False, **extra,
                "files": {p.relative_to(root).as_posix(): sha256_file(p)
                          for p in sorted(root.rglob("*"))
                          if p.is_file() and p != root / "manifest.json" and not p.name.endswith(".tmp")}}
    write_json(root / "manifest.json", manifest)
    return manifest


def verify_manifest(root, purpose):
    manifest = read_json(Path(root) / "manifest.json")
    if (manifest.get("schema_version") != 1 or manifest.get("purpose") != purpose
            or manifest.get("holdout_accessed") is not False
            or manifest.get("status") not in {"completed", "failed", "interrupted"}
            or manifest.get("mode") not in {"research", "teaching"}):
        raise ValueError("Unexpected post-training artifact schema, purpose, mode or status")
    verify_snapshot(root)
    root = Path(root).resolve()
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*")
              if p.is_file() and p != root / "manifest.json" and not p.name.endswith(".tmp")}
    if set(manifest["files"]) != actual:
        raise ValueError("Artifact inventory differs from its manifest")
    return manifest


def bound_path(root, relative, *, manifest=None):
    """Resolve one registered file, optionally reusing an already verified manifest."""
    root = Path(root).resolve()
    manifest = read_json(root / "manifest.json") if manifest is None else manifest
    if not isinstance(relative, str) or relative not in manifest["files"]:
        raise ValueError("Artifact reference is not covered by its manifest")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Artifact reference escapes its package")
    return path


def read_panel_copy(root):
    root = Path(root)
    manifest = panel_copy_provenance(root)
    _panel_header(manifest)
    frame = load_panel(root / "inputs/panel.csv")
    if len(frame) != manifest["audit"].get("rows"):
        raise ValueError("Retained panel row count differs from source audit")
    return frame
