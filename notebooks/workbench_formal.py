"""Persistent Stage 7 orchestration, executed by the recorded project interpreter.

This script deliberately imports no project code until ``run_formal`` is called.
Launching its absolute filename with an older checkout's Python therefore keeps
the native scientific implementation and its provenance in that checkout.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4


_STAGES = ("freeze", "mainline_models", "extension_models", "binding", "holdout", "test", "report")


class IncompleteFinalFitError(RuntimeError):
    """A retained final-fit family requires inspection; it is never silently refit."""


def _native_api():
    from stockrank.data import verify_snapshot
    from stockrank.panel import snapshot_provenance
    from stockrank.final_fit import fit_final_models, verify_final_models
    from stockrank.posttraining.runner import fit_final_posttraining, verify_final_posttraining
    from stockrank.reproduction.freeze import (
        freeze_protocol, verify_freeze, require_frozen_runtime, bind_final_models, verify_binding,
    )
    from stockrank.reproduction.holdout import prepare_holdout, verify_holdout
    from stockrank.reproduction.evaluate import evaluate_test, verify_test
    from stockrank.reproduction.report import build_report_assets, verify_report_assets
    return SimpleNamespace(**locals())


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write(path, value):
    path = Path(path)
    temporary = path.with_name("." + path.name + "." + uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _locked(root):
    import fcntl
    path = root / ".formal.lock"
    if path.is_symlink():
        raise ValueError("Formal work directory must not contain a symbolic lock")
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("This persistent formal run is already active") from error
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _event(state, stage, status, **details):
    state["events"].append({"utc": datetime.now(timezone.utc).isoformat(),
                            "stage": stage, "status": status, **details})


def _completed(header, stage):
    if header.get("status") != "completed":
        raise ValueError(f"{stage} is not completed; inspect its retained manifest")


def _incomplete_fit(stage, paths):
    outstanding = []
    for path in paths:
        for name, key in (("trials.json", "specification"), ("models.json", "model_id")):
            if (path / name).is_file():
                records = _read(path / name)
                outstanding.extend(str(row.get(key, row.get("spec", "unknown")))
                                   for row in records if row.get("status") != "completed")
    detail = ", ".join(outstanding) if outstanding else "inspect trials.json/models.json and checkpoints"
    raise IncompleteFinalFitError(
        f"{stage} has a retained incomplete final-fit family at {[str(p) for p in paths]}; "
        f"unfinished: {detail}. The native final-fit API has no family resume. No successful "
        "model is overwritten or automatically refit. Inspect these records; before any binding "
        "or test access, restart_incomplete_fit=True may archive this incomplete route and "
        "refit that entire route once. Keep the work directory, freeze and access registry unchanged.")


def _restart_fit(root, state, name, path, verify, source_hash, retry_budget):
    """Archive an attributable unfinished route; never salvage or overwrite weights."""
    if retry_budget["used"]:
        raise ValueError("Only one incomplete final-fit route may be restarted per invocation")
    later = _STAGES[_STAGES.index(name) + 1:]
    if any(stage in state["stages"] or ((root / stage).exists() and any((root / stage).iterdir()))
           for stage in later):
        raise ValueError("Cannot restart final fitting after a downstream stage exists")
    registry = Path(state["identity"]["access_dir"])
    for journal in registry.glob("*/journal.json"):
        saved = _read(journal)
        if saved.get("development_snapshot_manifest_sha256") in {None, state["identity"]["snapshot"]}:
            raise ValueError("Cannot restart final fitting after this development source has a test access journal")
    if not any(event["stage"] == name and event["status"] == "running" for event in state["events"]):
        raise ValueError("Incomplete final fitting has no attributable start record")
    for folder, dirs, files in os.walk(path):
        if any((Path(folder) / item).is_symlink() for item in [*dirs, *files]):
            raise ValueError("Incomplete fitting contains a symbolic link; inspect it before retrying")
    retained_source = path / "inputs/source_validation_manifest.json"
    if not retained_source.is_file() or _hash(retained_source) != source_hash:
        raise ValueError("Cannot establish the incomplete final route's original development input")
    manifest = path / "manifest.json"
    header = None
    if manifest.exists():
        # A damaged complete package must never become permission to retrain.
        header = verify(path)
        if (header.get("status") not in {"failed", "cancelled", "interrupted"}
                or header.get("source_validation_manifest_sha256") != source_hash):
            raise ValueError("The incomplete final route is not a verified retryable failure")
    inventory = {p.relative_to(path).as_posix(): _hash(p) for p in sorted(path.rglob("*")) if p.is_file()}
    attempt = root / "attempts" / name / uuid4().hex
    attempt.mkdir(parents=True)
    saved_path = attempt / path.name
    record = {"stage": name, "path": str(saved_path.relative_to(root)),
              "original_status": header["status"] if header else "unpublished_interruption",
              "source_validation_manifest_sha256": source_hash,
              "files": inventory, "retry_scope": "entire_incomplete_route"}
    state.setdefault("retained_attempts", []).append(record)
    _event(state, name, "restart_authorized", retained_path=record["path"],
           scope="entire_incomplete_route; completed sibling remains unchanged")
    # Persist authorization before the atomic move, including the destination.
    _write(root / "state.json", state)
    path.rename(saved_path)
    _write(attempt / "attempt.json", record)
    retry_budget["used"] += 1


def _stage(root, state, name, produce, verify, *, final_fit=False, reconcile=False,
           restart_incomplete=False, source_hash=None, retry_budget=None):
    """Adopt a published generation even if the process died before saving state."""
    parent = root / name
    if parent.is_symlink():
        raise ValueError("Formal stages must use ordinary directories")
    parent.mkdir(exist_ok=True)
    known = state["stages"].get(name)
    children = list(parent.iterdir())
    if any(p.is_symlink() or not p.is_dir() for p in children):
        raise ValueError(f"Unexpected file or link in {name}; inspect retained outputs")
    # Native publish() leaves only hidden build directories after a hard kill.
    # They remain evidence, but never count as a published model or test result.
    builds = [p for p in children if p.name.startswith(".building-")]
    published = [p for p in children if p not in builds]
    if len(published) > 1:
        raise ValueError(f"Ambiguous {name} generations; do not choose a result silently")
    reused = bool(known or published)
    if published and not known and final_fit:
        path = published[0]
        if (not (path / "manifest.json").is_file()
                or _read(path / "manifest.json").get("status") != "completed"):
            if not restart_incomplete:
                _incomplete_fit(name, published)
            _restart_fit(root, state, name, path, verify, source_hash, retry_budget)
            published, reused = [], False
    if known:
        path = root / known["path"]
        if path.parent != parent or published != [path]:
            raise ValueError(f"Saved {name} path differs from the retained stage directory")
        if _hash(path / "manifest.json") != known["manifest_sha256"]:
            raise ValueError(f"Saved {name} manifest changed")
    elif published:
        path = published[0]
    else:
        _event(state, name, "running", retained_builds=[p.name for p in builds])
        state["active_stage"] = name
        _write(root / "state.json", state)
        print(f"Formal stage {name}: running", flush=True)
        path = Path(produce(parent)).resolve()
        if path.parent != parent or path.is_symlink():
            raise ValueError(f"Native {name} producer returned an unexpected output directory")
    if final_fit and (not (path / "manifest.json").is_file()
                      or _read(path / "manifest.json").get("status") != "completed"):
        _incomplete_fit(name, [path])
    print(f"Formal stage {name}: verifying {'retained' if reused else 'new'} result", flush=True)
    header = verify(path)
    _completed(header, name)
    if reused and reconcile:
        # A native package can be published before the final journal update.
        # Its verified access journal must already exist before reconciliation.
        recovered = Path(produce(parent)).resolve()
        if recovered != path:
            raise ValueError(f"Native {name} recovery returned a different generation")
    state["stages"][name] = {"path": str(path.relative_to(root)),
                              "manifest_sha256": _hash(path / "manifest.json")}
    _event(state, name, "verified")
    state["active_stage"] = None
    _write(root / "state.json", state)
    return path, header


def run_formal(mainline, posttraining, snapshot, work_dir, *, holdout_access_status,
               download_holdout=False, holdout_snapshot=None, access_dir=None,
               restart_incomplete_fit=False):
    """Continue one persistent freeze → final fit → test → report chain.

    Market execution uses the full verified research development packages and
    their recorded code/dependencies. Synthetic teaching packages remain marked
    synthetic and require a supplied synthetic holdout snapshot. Downloading is
    authorized only by literal ``download_holdout=True``. The native persistent
    access journal binds its first snapshot across failures and later calls.

    Native final-fit families have no resume interface. An explicit
    ``restart_incomplete_fit=True`` may archive one attributable incomplete
    family and refit that route, only before any downstream stage or test access.
    It never overwrites a complete family, and a complete sibling is reused.
    Old attempts and their costs remain in ``attempts/`` and the state record.
    """
    if holdout_access_status not in {"untouched", "unknown", "accessed_exploratory"}:
        raise ValueError("An explicit valid holdout_access_status is required")
    if type(download_holdout) is not bool or (holdout_snapshot is None) != download_holdout:
        raise ValueError("Choose exactly one supplied holdout_snapshot or download_holdout=True")
    if type(restart_incomplete_fit) is not bool:
        raise ValueError("restart_incomplete_fit must be a boolean")
    paths = [Path(p).expanduser().resolve() for p in (mainline, posttraining, snapshot)]
    mainline, posttraining, snapshot = paths
    root = Path(work_dir).expanduser().resolve()
    if any(root.is_relative_to(p) or p.is_relative_to(root) for p in paths):
        raise ValueError("Formal work directory and original inputs must be separate")
    registry = Path(access_dir).expanduser().resolve() if access_dir is not None else root / "holdout_access"
    if any(registry.is_relative_to(p) for p in paths):
        raise ValueError("Holdout access registry cannot be inside immutable inputs")
    if any(registry.is_relative_to(root / stage) for stage in _STAGES):
        raise ValueError("Holdout access registry must be separate from formal artifact stages")
    supplied = Path(holdout_snapshot).expanduser().resolve() if holdout_snapshot is not None else None
    if supplied is not None and (root.is_relative_to(supplied) or supplied.is_relative_to(root)):
        raise ValueError("Supplied holdout snapshot must remain outside the formal output directory")
    # Hashing the supplied full-span manifest does not inspect prices or labels.
    identity = {"mainline": _hash(mainline / "manifest.json"),
                "posttraining": _hash(posttraining / "manifest.json"),
                "snapshot": _hash(snapshot / "manifest.json"),
                "holdout_access_status": holdout_access_status,
                "download_holdout": download_holdout,
                "holdout_snapshot": _hash(supplied / "manifest.json") if supplied is not None else None,
                "access_dir": str(registry)}
    api = _native_api()
    source = api.snapshot_provenance(snapshot)
    origin = source.get("data_origin", {}).get("kind")
    if (origin not in {"market", "synthetic"} or source.get("status") != "checks_passed"
            or source.get("purpose") != "development"
            or source.get("request", {}).get("start") != "2015-01-01"
            or source.get("request", {}).get("end") != "2024-01-01"):
        raise ValueError("Formal execution requires the audited original development snapshot")
    if origin == "synthetic" and download_holdout:
        raise ValueError("Synthetic formal rehearsals must supply a synthetic snapshot; downloading is disabled")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "state.json").is_symlink():
        raise ValueError("Formal state must be an ordinary file")
    with _locked(root):
        state_path = root / "state.json"
        if state_path.exists():
            state = _read(state_path)
            if state.get("schema_version") != 1 or state.get("identity") != identity:
                raise ValueError("Persistent formal inputs or access declaration changed; do not mix studies")
        else:
            allowed = {".formal.lock"}
            if any(p.name not in allowed for p in root.iterdir()):
                raise ValueError("A nonempty formal directory has no state; recover its original state first")
            state = {"schema_version": 1, "identity": identity, "origin": origin,
                     "orchestrator_sha256": _hash(__file__),
                     "status": "running", "active_stage": None, "stages": {}, "events": []}
            _write(state_path, state)
        try:
            retry_budget = {"used": 0}
            def check_freeze(path):
                header = api.verify_freeze(path)
                expected = {"mainline_validation_manifest_sha256": identity["mainline"],
                            "extension_validation_manifest_sha256": identity["posttraining"],
                            "development_snapshot_manifest_sha256": identity["snapshot"],
                            "holdout_access_status": holdout_access_status, "origin": origin}
                if any(header.get(k) != v for k, v in expected.items()):
                    raise ValueError("Joint freeze does not bind these exact development inputs and declaration")
                return header

            frozen, header = _stage(root, state, "freeze", lambda out: api.freeze_protocol(
                mainline, posttraining, out, holdout_access_status=holdout_access_status), check_freeze)
            # Recheck before final fits, not just at acquisition and evaluation.
            api.require_frozen_runtime(header)
            main, _ = _stage(root, state, "mainline_models",
                lambda out: api.fit_final_models(mainline, out), api.verify_final_models, final_fit=True,
                restart_incomplete=restart_incomplete_fit, source_hash=identity["mainline"],
                retry_budget=retry_budget)
            extension, _ = _stage(root, state, "extension_models",
                lambda out: api.fit_final_posttraining(posttraining, out), api.verify_final_posttraining,
                final_fit=True, restart_incomplete=restart_incomplete_fit,
                source_hash=identity["posttraining"], retry_budget=retry_budget)
            bound, _ = _stage(root, state, "binding",
                lambda out: api.bind_final_models(frozen, main, extension, out),
                lambda path: api.verify_binding(frozen, path))
            def check_holdout(path):
                verified = api.verify_holdout(frozen, bound, path)
                access_identity = verified.get("access_identity")
                if (not isinstance(access_identity, str) or len(access_identity) != 64
                        or any(c not in "0123456789abcdef" for c in access_identity)
                        or not (registry / access_identity / "journal.json").is_file()):
                    raise ValueError("The canonical holdout access journal is missing; restore it before continuing")
                return verified

            held, _ = _stage(root, state, "holdout", lambda out: api.prepare_holdout(
                frozen, bound, snapshot, out, snapshot_dir=supplied, download=download_holdout,
                access_dir=registry), check_holdout, reconcile=True)
            tested, _ = _stage(root, state, "test", lambda out: api.evaluate_test(frozen, bound, held, out),
                lambda path: api.verify_test(frozen, bound, held, path))
            report, _ = _stage(root, state, "report", lambda out: api.build_report_assets(
                frozen, bound, held, tested, out),
                lambda path: api.verify_report_assets(frozen, bound, held, tested, path))
            state.update(status="completed", active_stage=None)
            _event(state, "formal", "completed")
            _write(state_path, state)
        except BaseException as error:
            state["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
            _event(state, state.get("active_stage") or "verification", state["status"],
                   error={"type": type(error).__name__, "message": str(error)})
            _write(state_path, state)
            raise
        return {"status": "completed", "origin": origin, "state": str(state_path),
                "access_dir": str(registry), "holdout_access_status": holdout_access_status,
                "retained_attempts": [record["path"] for record in state.get("retained_attempts", [])],
                **{name: str(root / state["stages"][name]["path"]) for name in _STAGES}}


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, help="JSON object containing run_formal arguments")
    parser.add_argument("--receipt", required=True, help="Success receipt outside immutable packages")
    args = parser.parse_args(argv)
    result = run_formal(**_read(args.request))
    receipt = Path(args.receipt).expanduser().resolve()
    if any(receipt.is_relative_to(Path(result[name])) for name in _STAGES):
        raise ValueError("Receipt cannot be written inside an immutable formal package")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    _write(receipt, result)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
