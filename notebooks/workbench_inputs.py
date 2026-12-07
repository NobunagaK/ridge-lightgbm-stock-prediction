"""Persistent native development inputs for the Colab workbench.

Completed input choices are fixed in input_state.json. An unfinished acquisition
without a native manifest is preserved, not advertised as a resumable snapshot.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from stockrank.config import load_config
from stockrank.data import _error, prepare_data, sha256_file, verify_snapshot
from stockrank.folds import prepare_folds, verify_folds
from stockrank.panel import build_panel, snapshot_provenance, verify_panel


_FILES = ("development.yaml", "universe.csv", "universe_metadata.json")


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _path_file(path, value):
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_text(str(value))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _lock(root):
    import fcntl

    path = root / "input.lock"
    if path.is_symlink():
        raise ValueError("Input lock must be an ordinary file")
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("This experiment already has an active input preparation") from exc
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _retain_snapshot(source, parent):
    manifest = verify_snapshot(source)
    digest = sha256_file(source / "manifest.json")
    target = parent / digest
    parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        verify_snapshot(target)
        if sha256_file(target / "manifest.json") != digest:
            raise ValueError("Retained snapshot differs from its original source")
        return target
    with TemporaryDirectory(dir=parent, prefix=".retaining-") as temporary:
        stage = Path(temporary) / "snapshot"
        stage.mkdir()
        for relative in ("manifest.json", *manifest["files"]):
            original = source / relative
            if original.is_symlink() or not original.resolve().is_relative_to(source.resolve()):
                raise ValueError("Snapshot copy refuses linked or escaping input files")
            copied = stage / relative
            copied.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, copied)
        verify_snapshot(stage)
        if sha256_file(stage / "manifest.json") != digest:
            raise ValueError("Snapshot source changed while retaining it")
        stage.rename(target)
    return target


def prepare_inputs(run_dir, repo, mode, existing_snapshot="") -> dict:
    """Prepare or reuse fixed snapshot/panel/folds below one persistent run directory.

    ``download`` explicitly authorizes development acquisition, ``existing``
    never downloads, and ``synthetic`` uses the normal offline input generator.
    Full native failed snapshots may retry through ``prepare_data(reuse=...)``;
    a hard stop without a manifest requires a recorded new acquisition attempt.
    """
    if mode not in {"download", "existing", "synthetic"}:
        raise ValueError("mode must be download, existing or synthetic")
    root, repository = Path(run_dir).expanduser().resolve(), Path(repo).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with _lock(root):
        state_path = root / "input_state.json"
        state = _read(state_path) if state_path.exists() else None
        config_hashes = {name: sha256_file(repository / "configs" / name) for name in _FILES}
        if state is None:
            if (root / "inputs.json").exists():
                raise ValueError("Legacy inputs already exist; restore their packages or choose a new experiment directory")
            state = {"schema_version": 1, "mode": mode, "config_sha256": config_hashes,
                     "paths": {}, "digests": {}, "events": [], "status": "preparing"}
        elif (state.get("schema_version") != 1 or state.get("mode") != mode
              or state.get("config_sha256") != config_hashes):
            raise ValueError("Experiment mode or frozen configuration changed; retain this run and use a new directory")

        def event(name, **details):
            state["events"].append({"event": name, "utc": datetime.now(timezone.utc).isoformat(), **details})
            _write(state_path, state)

        def pin(role, path):
            state["paths"][role] = str(path)
            state["digests"][role] = sha256_file(path / "manifest.json")
            event("input_fixed", role=role, path=str(path), manifest_sha256=state["digests"][role])

        def fixed(role, verifier):
            if role not in state["paths"]:
                return None
            path = Path(state["paths"][role])
            if sha256_file(path / "manifest.json") != state["digests"][role]:
                raise ValueError(f"Fixed {role} changed; no replacement or redownload is permitted")
            verifier(path)
            return path

        def candidates(parent, verifier):
            found = []
            if not parent.exists():
                return found
            for path in sorted(parent.iterdir()):
                if not path.is_dir() or path.name.startswith("."):
                    continue
                if path.is_symlink():
                    raise ValueError("Input artifact directories cannot be symbolic links")
                if not (path / "manifest.json").is_file():
                    event("unfinished_directory_retained", path=str(path),
                          detail="Previous attempt did not form a verifiable native snapshot/package")
                    continue
                found.append((path, verifier(path)))
            return found

        try:
            frozen = root / "frozen_inputs"
            frozen.mkdir(exist_ok=True)
            for name, expected in config_hashes.items():
                destination = frozen / name
                if destination.exists():
                    if sha256_file(destination) != expected:
                        raise ValueError("Frozen input configuration bytes changed")
                else:
                    shutil.copyfile(repository / "configs" / name, destination)
            _write(state_path, state)
            config = load_config(frozen / "development.yaml")
            source_inputs = {"universe": str(frozen / "universe.csv"),
                             "metadata": str(frozen / "universe_metadata.json"),
                             "development_config": str(frozen / "development.yaml")}
            snapshot = fixed("snapshot", verify_snapshot)
            if mode == "existing":
                supplied = Path(existing_snapshot).expanduser().resolve() if existing_snapshot else None
                if supplied is not None:
                    verify_snapshot(supplied)
                    digest = sha256_file(supplied / "manifest.json")
                    if state.get("existing_source_sha256") not in {None, digest}:
                        raise ValueError("existing_snapshot differs from the experiment's fixed original source")
                    state["existing_source_sha256"] = digest
                    event("existing_source_selected", manifest_sha256=digest)
                elif snapshot is None:
                    raise ValueError("existing mode requires a complete snapshot directory; it never downloads")
                if snapshot is None:
                    snapshot = _retain_snapshot(supplied, root / "retained_snapshots")
            elif mode == "synthetic":
                if snapshot is None and state.get("synthetic_inputs"):
                    source_inputs = state["synthetic_inputs"]
                    snapshot = Path(source_inputs["snapshot"])
                    verify_snapshot(snapshot)
                elif snapshot is None:
                    from notebooks.support import create_synthetic_inputs

                    event("synthetic_generation_started")
                    source_inputs = create_synthetic_inputs(root / "synthetic")
                    state["synthetic_inputs"] = source_inputs
                    snapshot = Path(source_inputs["snapshot"])
                    event("synthetic_generation_completed")
                else:
                    source_inputs = state["synthetic_inputs"]
            elif snapshot is None:
                found = candidates(config.data_dir / "snapshots", verify_snapshot)
                for path, header in found:
                    if (header.get("request") != config.request_parameters()
                            or header.get("purpose") != "development"
                            or header.get("config_sha256") != config_hashes["development.yaml"]
                            or header.get("tickers_file_sha256") != config_hashes["universe.csv"]
                            or set(header.get("tickers", {})) != set(config.tickers)
                            or header.get("calendar") != config.calendar):
                        raise ValueError("Acquisition directory contains another configuration or source")
                complete = [(path, header) for path, header in found if header.get("status") == "checks_passed"]
                if len(complete) > 1:
                    raise ValueError("Multiple completed snapshots exist; do not choose a different vintage automatically")
                if complete:
                    snapshot = complete[0][0]
                else:
                    if any(header.get("status") == "review_required" for _, header in found):
                        raise ValueError("Existing snapshot requires audit review; no automatic redownload is permitted")
                    if any(header.get("status") != "download_or_audit_failed" for _, header in found):
                        raise ValueError("Unrecognized acquisition state; preserve the original records")
                    referenced = {header.get("reused_snapshot", {}).get("manifest_sha256")
                                  for _, header in found if header.get("reused_snapshot")}
                    leaves = [path for path, _ in found if sha256_file(path / "manifest.json") not in referenced]
                    if len(leaves) > 1:
                        raise ValueError("Multiple failed acquisition branches exist; inspect the original attempts")
                    reuse = leaves[0] if leaves else None
                    event("acquisition_started", reuse=str(reuse) if reuse else None,
                          detail="Retry only native failed tickers" if reuse else
                          "New development acquisition; incomplete directories cannot prove reusable ticker successes")
                    snapshot = prepare_data(config, reuse=reuse,
                        progress=lambda i, n, ticker, status: print(f"{i}/{n} {ticker}: {status}", flush=True))
                    header = verify_snapshot(snapshot)
                    event("acquisition_finished", path=str(snapshot), acquisition_status=header.get("status"))
                    if header.get("status") != "checks_passed":
                        raise ValueError(f"Snapshot requires review or retry: {snapshot}/audit.md; status={header.get('status')}")
            manifest = snapshot_provenance(snapshot)
            if (manifest.get("status") != "checks_passed" or manifest.get("purpose") != "development"
                    or manifest.get("request", {}).get("start") != "2015-01-01"
                    or manifest.get("request", {}).get("end") != "2024-01-01"
                    or manifest["data_origin"]["kind"] == "unknown"):
                raise ValueError("Input must be a verified, classified 2015–2023 development snapshot")
            if mode == "download" and manifest["data_origin"]["kind"] != "market":
                raise ValueError("Download mode cannot use synthetic or unknown provenance")
            if "snapshot" not in state["paths"]:
                pin("snapshot", snapshot)
            panel = fixed("panel", verify_panel)
            if panel is None:
                found = candidates(root / "panels", verify_panel)
                if len(found) > 1:
                    raise ValueError("Multiple panels exist; inspect the fixed source instead of selecting automatically")
                if found:
                    panel = found[0][0]
                else:
                    event("panel_build_started")
                    panel = build_panel(snapshot, source_inputs["universe"], source_inputs["metadata"], root / "panels")
                header = verify_panel(panel)
                if (header.get("source_manifest_sha256") != state["digests"]["snapshot"]
                        or header.get("universe_sha256") != sha256_file(Path(source_inputs["universe"]))
                        or header.get("audit", {}).get("status") != "checks_passed"):
                    raise ValueError("Panel differs from the fixed snapshot/universe or requires audit review")
                pin("panel", panel)
            folds = fixed("folds", verify_folds)
            if folds is None:
                found = candidates(root / "folds", verify_folds)
                if len(found) > 1:
                    raise ValueError("Multiple fold packages exist; inspect the fixed source")
                if found:
                    folds = found[0][0]
                else:
                    event("fold_preparation_started")
                    folds = prepare_folds(panel, root / "folds")
                header = verify_folds(folds)
                if header.get("source_panel_manifest_sha256") != state["digests"]["panel"]:
                    raise ValueError("Fold package differs from the fixed panel")
                pin("folds", folds)
            result = {**source_inputs, "snapshot": str(snapshot), "panel": str(panel), "folds": str(folds),
                      "synthetic": manifest["synthetic"], "data_origin": manifest["data_origin"]}
            _write(root / "inputs.json", result)
            _path_file(root / "panel_path.txt", panel)
            _path_file(root / "folds_path.txt", folds)
            state["status"] = "completed"
            event("inputs_ready")
            return result
        except BaseException as exc:
            state["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            event("input_preparation_failed", error=_error(exc))
            raise
