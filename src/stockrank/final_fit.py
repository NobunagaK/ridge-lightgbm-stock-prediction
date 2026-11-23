"""Six final development fits with portable inputs and frozen model artifacts."""

from copy import deepcopy
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import time
from uuid import uuid4
import warnings

import numpy as np
import pandas as pd

from stockrank.data import _error, _json, sha256_file, verify_snapshot
from stockrank.features import FEATURE_GROUPS
from stockrank.panel import SOURCE_MANIFEST_NAME, retained_panel_provenance
from stockrank.persistence import load_model, save_model, verify_model
from stockrank.models import candidate_grid, fit_model
from stockrank.preprocessing import FoldPreprocessor
from stockrank.splits import load_panel, split_final_fit
from stockrank.validation import select_candidate, validation_plan, verify_selection


SPECIFICATIONS = ("R1", "R2", "R3", "L1", "L2", "L3")
_STATUSES = ("completed", "failed", "cancelled", "not_run", "pending", "running")
_SOURCE_FILES = {
    "selection.json": "selection.json",
    "source_validation_manifest.json": "manifest.json",
    "source_fold_manifest.json": "inputs/folds/manifest.json",
    "source_panel_manifest.json": "inputs/folds/source_panel_manifest.json",
    "panel.csv": "inputs/folds/panel.csv",
    "validation_plan.json": "plan.json",
    "validation_trials.json": "trials.json",
    "candidate_summary.json": "candidate_summary.json",
}


def _read(path):
    def unique_fields(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON field: " + key)
            result[key] = value
        return result

    value = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    json.dumps(value, allow_nan=False)
    return value


def _write_records(path, records):
    temporary = path.with_suffix(".tmp")
    _json(temporary, records)
    temporary.replace(path)


def _plan(selection):
    records = []
    for spec in SPECIFICATIONS:
        chosen = selection["selected"][spec]
        records.append({"specification": spec, "model": chosen["model"],
                        "feature_group": chosen["feature_group"],
                        "candidate_id": chosen["candidate_id"],
                        "parameters": deepcopy(chosen["parameters"]), "status": "pending"})
    return records


def _candidate(record):
    return {name: deepcopy(record[name]) for name in ("candidate_id", "parameters")}


def _validate_selection_copy(root):
    """Check retained hand-off evidence; full week-by-week review precedes fitting."""
    inputs = root / "inputs"
    source = _read(inputs / "source_validation_manifest.json")
    folds = _read(inputs / "source_fold_manifest.json")
    panel = _read(inputs / "source_panel_manifest.json")
    selection = _read(inputs / "selection.json")
    if (source.get("purpose") != "development_validation" or source.get("status") != "completed"
            or source.get("holdout_accessed") is not False
            or selection.get("status") != "completed"
            or selection.get("final_models_fitted") is not False
            or selection.get("holdout_accessed") is not False
            or selection.get("failed_specifications") != {}
            or set(selection.get("selected", {})) != set(SPECIFICATIONS)):
        raise ValueError("Final fitting requires a completed six-specification development selection")
    for saved, original in _SOURCE_FILES.items():
        if original != "manifest.json" and source["files"].get(original) != sha256_file(inputs / saved):
            raise ValueError(f"Validation source provenance mismatch: {saved}")
    if (source["source_fold_manifest_sha256"] != sha256_file(inputs / "source_fold_manifest.json")
            or folds.get("purpose") != "development_folds"
            or folds.get("validation_years") != [2020, 2021, 2022, 2023]
            or folds.get("feature_groups") != {k: list(v) for k, v in FEATURE_GROUPS.items()}
            or panel.get("purpose") != "development_panel"
            or panel.get("audit", {}).get("status") != "checks_passed"):
        raise ValueError("Invalid final-fit source fold or panel provenance")
    for filename, key in (("panel.csv", "source_panel_csv_sha256"),
                          ("source_panel_manifest.json", "source_panel_manifest_sha256")):
        digest = sha256_file(inputs / filename)
        if digest != folds["files"].get(filename) or digest != folds.get(key):
            raise ValueError(f"Fold source provenance mismatch: {filename}")
    if panel["files"].get("panel.csv") != sha256_file(inputs / "panel.csv"):
        raise ValueError("Panel source provenance mismatch")
    retained = inputs / SOURCE_MANIFEST_NAME
    # A legacy final-model package may lack bytes its source fold once retained.
    # When present, verify both the validation/fold chain and the panel binding.
    if retained.exists() or retained.is_symlink():
        digest = sha256_file(retained)
        if (source["files"].get("inputs/folds/" + SOURCE_MANIFEST_NAME) != digest
                or folds["files"].get(SOURCE_MANIFEST_NAME) != digest):
            raise ValueError("Final-fit retained source provenance mismatch")
        retained_panel_provenance(inputs, folds, panel)

    plan = _read(inputs / "validation_plan.json")
    trials = _read(inputs / "validation_trials.json")
    summaries = _read(inputs / "candidate_summary.json")
    if plan != validation_plan() or len(trials) != 192 or len(summaries) != 48:
        raise ValueError("Incomplete final-fit selection evidence")
    for expected, recorded in zip(plan, trials):
        if (any(recorded.get(k) != v for k, v in expected.items())
                or recorded.get("status") not in {"completed", "failed"}):
            raise ValueError("Invalid retained validation trial")
    counts = {name: sum(t["status"] == name for t in trials) for name in _STATUSES}
    if source.get("trial_status_counts") != counts:
        raise ValueError("Retained validation status counts disagree")
    for spec in SPECIFICATIONS:
        model, group = ("ridge" if spec.startswith("R") else "lightgbm"), "F" + spec[1:]
        candidates = [c for c in summaries if c.get("model") == model and c.get("feature_group") == group]
        registered = {c["candidate_id"]: c["parameters"] for c in candidate_grid(model)}
        if (len(candidates) != 8 or {c["candidate_id"] for c in candidates} != set(registered)
                or any(c["parameters"] != registered[c["candidate_id"]] for c in candidates)):
            raise ValueError("Candidate summaries differ from the registered grid")
        winner = selection["selected"][spec]
        if winner != select_candidate(model, candidates):
            raise ValueError("Selected candidate differs from the retained winning candidate")
        selected_trials = [t for t in trials if t["model"] == model and t["feature_group"] == group
                           and t["candidate_id"] == winner["candidate_id"]]
        if (winner.get("status") != "valid" or winner.get("folds_completed") != 4
                or len(selected_trials) != 4 or any(t["status"] != "completed" for t in selected_trials)):
            raise ValueError("Each selected candidate needs four successful validation folds")
    return selection


def fit_final_models(validation_dir, output_dir="artifacts/final_models", *, progress=None) -> Path:
    """Refit only the six selected specifications, never search or access holdout.

    Invalid inputs are rejected before creating a run. Per-model failures return
    a failed artifact; interruptions and run-level errors retain it then re-raise.
    """
    source, destination = Path(validation_dir).resolve(), Path(output_dir).resolve()
    selection = verify_selection(source)
    if selection.get("status") != "completed":
        raise ValueError("Final fitting requires a completed development selection")
    if destination.is_relative_to(source):
        raise ValueError("Final model output must be outside the immutable validation input")
    panel = load_panel(source / "inputs/folds/panel.csv")
    split = split_final_fit(panel)
    if split.train.empty:
        raise ValueError("Final fitting requires nonempty eligible, mature development training rows")

    now = datetime.now(timezone.utc)
    output = destination / (now.strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8])
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=False)
    for saved, original in _SOURCE_FILES.items():
        shutil.copyfile(source / original, inputs / saved)
    optional_source = source / "inputs/folds" / SOURCE_MANIFEST_NAME
    if optional_source.is_file():
        shutil.copyfile(optional_source, inputs / SOURCE_MANIFEST_NAME)
    _validate_selection_copy(output)
    split.assignments.to_csv(output / "membership.csv", index=False, lineterminator="\n")
    _json(output / "split.json", split.metadata)
    configuration = {
        "specifications": list(SPECIFICATIONS), "feature_groups": {k: list(v) for k, v in FEATURE_GROUPS.items()},
        "ridge_tolerance": {"atol": 1e-12, "rtol": 1e-12},
        "lightgbm_tolerance": {"atol": 1e-10, "rtol": 1e-10},
        "selection_verification": "verify_selection: rebuild all 48 candidate summaries and six selections",
    }
    _json(inputs / "final_fit_config.json", configuration)
    checkout = Path(__file__).resolve().parents[2]
    for filename in ("pyproject.toml", "uv.lock"):
        if (checkout / filename).is_file():
            shutil.copyfile(checkout / filename, inputs / filename)
    records, roundtrip, processors = _plan(selection), {}, {}
    _write_records(output / "trials.json", records)
    (output / "preprocessing").mkdir()
    (output / "models").mkdir()
    (output / "checks").mkdir()
    status, interrupted, run_error = "failed", None, None
    started = time.perf_counter()
    try:
        # One new training-only state per feature group, shared by both algorithms.
        for group, names in FEATURE_GROUPS.items():
            processors[group] = FoldPreprocessor.fit(split.train, names)
            _json(output / "preprocessing" / f"{group}.json", processors[group].to_dict())
        for record in records:
            trial_started = time.perf_counter()
            record["status"] = "running"
            _write_records(output / "trials.json", records)
            spec, model, group = record["specification"], record["model"], record["feature_group"]
            try:
                processor = processors[group]
                raw_features = split.train.loc[:, list(FEATURE_GROUPS[group])]
                transformed = processor.transform(raw_features, model=model)
                record.update(train_rows=len(split.train), feature_names=list(raw_features.columns))
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always")
                    try:
                        fitted = fit_model(model, record["parameters"], transformed, split.train["label"])
                        record.update(effective_params=fitted.effective_params, library_version=fitted.library_version)
                        before = fitted.predict(transformed)
                        model_path = output / "models" / spec
                        save_model(model_path, fitted, processor, specification=spec, candidate=_candidate(record))
                        restored = load_model(model_path)
                        after = restored.predict(raw_features)
                    finally:
                        record["warnings"] = [f"{w.category.__name__}: {w.message}" for w in captured]
                tolerance = configuration[model + "_tolerance"]
                comparison = pd.DataFrame({"row_id": split.train["row_id"],
                                           "prediction_before": before, "prediction_after": after})
                comparison_path = output / "checks" / f"{spec}_roundtrip.csv"
                comparison.to_csv(comparison_path, index=False, float_format="%.17g", lineterminator="\n")
                difference = float(np.max(np.abs(np.asarray(before) - np.asarray(after))))
                passed = bool(np.allclose(before, after, **tolerance))
                roundtrip[spec] = {"status": "passed" if passed else "failed", "rows": len(split.train),
                                   **tolerance, "max_abs_error": difference,
                                   "predictions_path": comparison_path.relative_to(output).as_posix()}
                if not passed:
                    raise ValueError(f"{spec} saved/loaded predictions differ beyond the fixed tolerance")
                record.update(status="completed", model_path=model_path.relative_to(output).as_posix())
            except KeyboardInterrupt:
                record.update(status="cancelled", error="KeyboardInterrupt")
                raise
            except Exception as exc:
                record.update(status="failed", error=_error(exc))
            finally:
                record["elapsed_seconds"] = time.perf_counter() - trial_started
                _write_records(output / "trials.json", records)
                _json(output / "roundtrip.json", roundtrip)
            if progress:
                progress(deepcopy(record))
        status = "completed" if all(r["status"] == "completed" for r in records) else "failed"
    except BaseException as exc:
        interrupted, run_error = exc, _error(exc)
        status = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
        for record in records:
            if record["status"] in {"pending", "running"}:
                record["status"] = "not_run"
    finally:
        _write_records(output / "trials.json", records)
        _json(output / "roundtrip.json", roundtrip)
        source_panel = _read(inputs / "source_panel_manifest.json")
        manifest = {
            "schema_version": 1, "purpose": "final_models", "status": status,
            "created_utc": now.isoformat(), "elapsed_seconds": time.perf_counter() - started,
            "planned_fits": 6, "fit_status_counts": {s: sum(r["status"] == s for r in records) for s in _STATUSES},
            "models_fitted": sum("effective_params" in r for r in records),
            "final_models_fitted": status == "completed", "holdout_accessed": False,
            "synthetic": source_panel.get("synthetic"), "training_rows": len(split.train),
            "source_validation_manifest_sha256": sha256_file(inputs / "source_validation_manifest.json"),
            "source_fold_manifest_sha256": sha256_file(inputs / "source_fold_manifest.json"),
            "source_panel_csv_sha256": sha256_file(inputs / "panel.csv"),
            "source_sha256": {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            "dependencies": {name: importlib.metadata.version(name)
                             for name in ("numpy", "pandas", "scikit-learn", "lightgbm")},
            "python_version": sys.version.split()[0], "error": run_error,
            "files": {p.relative_to(output).as_posix(): sha256_file(p)
                      for p in sorted(output.rglob("*")) if p.is_file()},
        }
        _json(output / "manifest.json", manifest)
        for path in output.rglob("*"):
            if path.is_file():
                path.chmod(0o444)
    if interrupted is not None:
        print(f"Final fitting {status}; retained records: {output}", file=sys.stderr)
        raise interrupted
    return output


def _verify_final_models(root):
    manifest = _read(root / "manifest.json")
    required_fields = {
        "schema_version", "purpose", "status", "created_utc", "elapsed_seconds", "planned_fits",
        "fit_status_counts", "models_fitted", "final_models_fitted", "holdout_accessed", "synthetic",
        "training_rows", "source_validation_manifest_sha256", "source_fold_manifest_sha256",
        "source_panel_csv_sha256", "source_sha256", "dependencies", "python_version", "error", "files",
    }
    if not isinstance(manifest, dict) or set(manifest) != required_fields:
        raise ValueError("Incomplete or unexpected final-model manifest")
    verify_snapshot(root)
    if (type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1
            or manifest.get("purpose") != "final_models"
            or manifest.get("status") not in {"completed", "failed", "cancelled"}
            or type(manifest.get("planned_fits")) is not int or manifest["planned_fits"] != 6
            or manifest.get("holdout_accessed") is not False):
        raise ValueError("Not a supported final-model artifact")
    if (type(manifest["training_rows"]) is not int or manifest["training_rows"] <= 0
            or type(manifest["models_fitted"]) is not int or not 0 <= manifest["models_fitted"] <= 6
            or (manifest["synthetic"] is not None and type(manifest["synthetic"]) is not bool)
            or not isinstance(manifest["fit_status_counts"], dict)
            or set(manifest["fit_status_counts"]) != set(_STATUSES)
            or any(type(v) is not int or v < 0 for v in manifest["fit_status_counts"].values())
            or manifest["dependencies"] != {name: importlib.metadata.version(name)
                                             for name in ("numpy", "pandas", "scikit-learn", "lightgbm")}
            or not isinstance(manifest["source_sha256"], dict) or not manifest["source_sha256"]
            or any(not isinstance(v, str) or re.fullmatch(r"[0-9a-f]{64}", v) is None
                   for v in manifest["source_sha256"].values())):
        raise ValueError("Invalid final-model counts, provenance or dependency versions")
    covered = manifest["files"]
    for name in covered:
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name or (root / name).is_symlink():
            raise ValueError("Invalid final-model manifest file path")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != set(covered) | {"manifest.json"}:
        raise ValueError("Untracked or incomplete final-model artifact files")
    required = {f"inputs/{name}" for name in _SOURCE_FILES} | {
        "inputs/final_fit_config.json", "membership.csv", "split.json", "trials.json", "roundtrip.json"}
    if not required.issubset(covered):
        raise ValueError("Missing final-model artifact records")
    for filename, key in (("source_validation_manifest.json", "source_validation_manifest_sha256"),
                          ("source_fold_manifest.json", "source_fold_manifest_sha256"),
                          ("panel.csv", "source_panel_csv_sha256")):
        if sha256_file(root / "inputs" / filename) != manifest.get(key):
            raise ValueError("Final-model source hash mismatch")
    selection = _validate_selection_copy(root)
    split = split_final_fit(load_panel(root / "inputs/panel.csv"))
    if (split.metadata != _read(root / "split.json")
            or split.assignments.to_csv(index=False, lineterminator="\n") != (root / "membership.csv").read_text()
            or len(split.train) != manifest.get("training_rows") or split.train.empty):
        raise ValueError("Final training membership or metadata mismatch")
    records, expected = _read(root / "trials.json"), _plan(selection)
    if not isinstance(records, list) or len(records) != 6:
        raise ValueError("Final fitting must retain all six trial records")
    for record, planned in zip(records, expected):
        if (any(record.get(k) != v for k, v in planned.items() if k != "status")
                or record.get("status") not in {"completed", "failed", "cancelled", "not_run"}):
            raise ValueError("Final trial differs from its selected specification")
        if record["status"] in {"failed", "cancelled"} and not record.get("error"):
            raise ValueError("Failed final fitting must retain its error")
    counts = {s: sum(r["status"] == s for r in records) for s in _STATUSES}
    if (counts != manifest.get("fit_status_counts")
            or manifest.get("models_fitted") != sum("effective_params" in r for r in records)
            or manifest.get("final_models_fitted") is not (manifest["status"] == "completed")):
        raise ValueError("Final fitting status counts disagree")
    if manifest["status"] == "completed" and counts["completed"] != 6:
        raise ValueError("Completed final fitting requires all six successful specifications")
    if ((manifest["status"] == "completed" and manifest["error"] is not None)
            or (manifest["status"] == "failed" and not counts["failed"] and not manifest["error"])
            or (manifest["status"] == "cancelled" and not manifest["error"])):
        raise ValueError("Final fitting failure status lacks a corresponding recorded error")
    configuration = _read(root / "inputs/final_fit_config.json")
    if (configuration.get("specifications") != list(SPECIFICATIONS)
            or configuration.get("feature_groups") != {k: list(v) for k, v in FEATURE_GROUPS.items()}
            or configuration.get("ridge_tolerance") != {"atol": 1e-12, "rtol": 1e-12}
            or configuration.get("lightgbm_tolerance") != {"atol": 1e-10, "rtol": 1e-10}):
        raise ValueError("Final fitting configuration differs from the fixed protocol")
    states = {}
    for group, names in FEATURE_GROUPS.items():
        path = root / "preprocessing" / f"{group}.json"
        if path.is_file():
            state = _read(path)
            processor = FoldPreprocessor.from_dict(state)
            if processor.feature_names != names or processor.training_rows != len(split.train):
                raise ValueError("Final preprocessor feature order or training count mismatch")
            states[group] = state
    reports = _read(root / "roundtrip.json")
    if not isinstance(reports, dict) or set(reports) - set(SPECIFICATIONS):
        raise ValueError("Invalid final-model roundtrip report")
    for record in records:
        spec, group, model = record["specification"], record["feature_group"], record["model"]
        if record["status"] != "completed":
            continue
        if (group not in states or record.get("model_path") != f"models/{spec}"
                or record.get("train_rows") != len(split.train)
                or record.get("feature_names") != list(FEATURE_GROUPS[group])):
            raise ValueError("Completed final model has no matching persisted preprocessor")
        directory = root / record["model_path"]
        metadata = verify_model(directory)
        if (metadata.get("specification") != spec or metadata.get("model") != model
                or metadata.get("feature_group") != group or metadata.get("n_train") != len(split.train)
                or metadata.get("feature_names") != list(FEATURE_GROUPS[group])
                or metadata.get("candidate") != _candidate(record)
                or metadata.get("effective_params") != record.get("effective_params")
                or metadata.get("library_version") != record.get("library_version")
                or _read(directory / "preprocessor.json") != states[group]):
            raise ValueError("Final model metadata differs from its selected task or shared preprocessing")
        report = reports.get(spec)
        tolerance = configuration[model + "_tolerance"]
        if (not isinstance(report, dict) or report.get("status") != "passed"
                or report.get("rows") != len(split.train)
                or any(report.get(k) != v for k, v in tolerance.items())
                or report.get("predictions_path") != f"checks/{spec}_roundtrip.csv"):
            raise ValueError("Completed final model requires a successful roundtrip report")
        comparison = pd.read_csv(root / report["predictions_path"],
                                 converters={"prediction_before": float, "prediction_after": float})
        if (list(comparison.columns) != ["row_id", "prediction_before", "prediction_after"]
                or comparison.row_id.tolist() != split.train.row_id.tolist()):
            raise ValueError("Roundtrip prediction rows differ from final training membership")
        values = comparison[["prediction_before", "prediction_after"]].to_numpy(dtype=float)
        error = float(np.max(np.abs(values[:, 0] - values[:, 1])))
        if (not np.isfinite(values).all() or not np.allclose(values[:, 0], values[:, 1], **tolerance)
                or type(report.get("max_abs_error")) not in {int, float}
                or not np.isfinite(report["max_abs_error"])
                or not np.isclose(report["max_abs_error"], error, rtol=1e-12, atol=1e-18)):
            raise ValueError("Saved roundtrip predictions fail the fixed tolerance")
    return manifest


def verify_final_models(path) -> dict:
    """Verify portable complete or failed records, without fitting or downloading."""
    try:
        return _verify_final_models(Path(path).resolve())
    except (KeyError, TypeError, IndexError, AttributeError, OSError) as exc:
        raise ValueError(f"Invalid final-model artifact: {_error(exc)}") from exc


def load_final_model(path, spec):
    """Load one raw-feature predictor only from a complete six-model run."""
    if spec not in SPECIFICATIONS:
        raise ValueError(f"Expected a final model specification from {SPECIFICATIONS}")
    root = Path(path).resolve()
    if verify_final_models(root)["status"] != "completed":
        raise ValueError("Only a completed six-model artifact can be loaded for prediction")
    return load_model(root / "models" / spec)
