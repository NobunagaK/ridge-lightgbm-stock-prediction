"""Fixed-budget development validation, with auditable failures and selection."""

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time
from uuid import uuid4
import warnings

import numpy as np
import pandas as pd

from stockrank.data import _error, _json, sha256_file, verify_snapshot
from stockrank.features import FEATURE_GROUPS
from stockrank.folds import VALIDATION_YEARS, load_fold, verify_folds
from stockrank.metrics import build_evaluation_mask, evaluate_predictions
from stockrank.models import _parameters, candidate_grid, fit_model
from stockrank.splits import load_panel

MODELS = ("ridge", "lightgbm")
TIE_TOLERANCE = 1e-6


def validation_plan() -> list[dict]:
    """Describe all 192 fits without reading data or fitting a model."""
    return [
        {"trial_id": f"{model}-{group}-{candidate['candidate_id']}-{year}",
         "model": model, "feature_group": group, **candidate, "validation_year": year}
        for model in MODELS for group in FEATURE_GROUPS
        for candidate in candidate_grid(model) for year in VALIDATION_YEARS
    ]


def select_candidate(model: str, candidates: list[dict]) -> dict | None:
    """Apply the complexity tie-break only within tolerance of the global best."""
    if model not in MODELS:
        raise ValueError("Expected ridge or lightgbm")
    valid = [c for c in candidates if c["status"] == "valid"
             and c.get("mean_rank_ic") is not None and np.isfinite(c["mean_rank_ic"])]
    if not valid:
        return None
    best = max(c["mean_rank_ic"] for c in valid)
    tied = [c for c in valid if best - c["mean_rank_ic"] <= TIE_TOLERANCE]
    if model == "ridge":
        return min(tied, key=lambda c: -c["parameters"]["lambda_normalized"])
    return min(tied, key=lambda c: (
        c["parameters"]["num_leaves"], -c["parameters"]["min_child_samples"],
        c["parameters"]["n_estimators"]))


def _write_records(path: Path, records: list[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    _json(temporary, records)
    temporary.replace(path)


def _summary(records, weekly):
    summaries, selected, failures = [], {}, {}
    for model in MODELS:
        for group in FEATURE_GROUPS:
            candidates = []
            for candidate in candidate_grid(model):
                trials = [r for r in records if r["model"] == model
                          and r["feature_group"] == group
                          and r["candidate_id"] == candidate["candidate_id"]]
                reason = []
                if len(trials) != 4 or any(r["status"] != "completed" for r in trials):
                    reason.append("incomplete_or_failed_folds")
                tables = [weekly[r["trial_id"]] for r in trials if r["trial_id"] in weekly]
                if len(tables) == 4:
                    if any(not t["common_rank_eligible"].any() for t in tables):
                        reason.append("fold_no_common_rank_weeks")
                    if any((t["common_rank_eligible"] & t["prediction_constant"]).any() for t in tables):
                        reason.append("constant_predictions_in_common_week")
                scores = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
                ic = scores["rank_ic"].dropna() if not scores.empty else pd.Series(dtype=float)
                mse = scores["mse"].dropna() if not scores.empty else pd.Series(dtype=float)
                if not len(ic):
                    reason.append("no_rank_weeks")
                row = {
                    "model": model, "feature_group": group, **candidate,
                    "status": "invalid" if reason else "valid", "reasons": reason,
                    # An invalid candidate never receives a selectable partial mean.
                    "mean_rank_ic": None if reason else float(ic.mean()),
                    "rank_ic_std": None if reason or len(ic) < 2 else float(ic.std(ddof=1)),
                    "defined_rank_weeks": len(ic), "mse_weeks": len(mse),
                    "mean_weekly_mse": float(mse.mean()) if len(mse) and len(tables) == 4 else None,
                    "folds_completed": sum(r["status"] == "completed" for r in trials),
                }
                candidates.append(row)
                summaries.append(row)
            specification = ("R" if model == "ridge" else "L") + group[1:]
            winner = select_candidate(model, candidates)
            if winner is None:
                failures[specification] = "No candidate satisfies all four validation folds"
            else:
                selected[specification] = winner
    return summaries, {
        "status": "failed" if failures else "completed",
        "score": "equal-weight mean of all common evaluable weeks across four folds",
        "tie_tolerance": TIE_TOLERANCE,
        "selected": selected, "failed_specifications": failures,
        "final_models_fitted": False, "holdout_accessed": False,
    }


def run_validation(folds_path, output_dir="artifacts/validation", *, progress=None) -> Path:
    """Run the fixed search only on verified 2020–2023 development folds.

    This does not acquire data, refit preprocessing, fit final models or access
    holdout prices. Real-market experiments remain a separate project milestone.
    """
    source, destination = Path(folds_path).resolve(), Path(output_dir).resolve()
    source_manifest = verify_folds(source)
    if destination.is_relative_to(source):
        raise ValueError("Validation output must be outside the immutable fold artifact")
    now = datetime.now(timezone.utc)
    output = destination / (now.strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    retained = output / "inputs" / "folds"
    retained.mkdir(parents=True)
    # Copy only manifest-covered inputs, not unrelated files next to an artifact.
    for relative in ("manifest.json", *source_manifest["files"]):
        target = retained / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)
    verify_folds(retained)
    plan = validation_plan()
    records = [{**trial, "status": "pending"} for trial in plan]
    _json(output / "plan.json", plan)
    _write_records(output / "trials.json", records)
    weekly, prepared, evaluation = {}, {}, {}
    status, selection, summaries = "failed", None, []
    interrupted = None
    started = time.perf_counter()
    try:
        panel = load_panel(retained / "panel.csv")
        for year in VALIDATION_YEARS:
            for group in FEATURE_GROUPS:
                ridge = load_fold(retained, year, group, model="ridge")
                prepared[("ridge", group, year)] = ridge
                prepared[("lightgbm", group, year)] = replace(
                    ridge, x_train=ridge.preprocessor.transform(ridge.train, model="lightgbm"),
                    x_validation=ridge.preprocessor.transform(ridge.validation, model="lightgbm"))
            boundaries = ridge.metadata
            start, end = pd.Timestamp(boundaries["validation_start"]), pd.Timestamp(boundaries["validation_end"])
            rows = panel.loc[panel.entry_time.ge(start) & panel.entry_time.lt(end)
                             & panel.exit_time.lt(end)].copy().reset_index(drop=True)
            if set(rows.loc[rows.eligible, "row_id"]) != set(ridge.validation.row_id):
                raise ValueError("Evaluation signal rows differ from the frozen fold")
            evaluation[year] = rows
            folder = output / "common" / str(year)
            folder.mkdir(parents=True)
            build_evaluation_mask(rows).to_csv(folder / "evaluation_mask.csv", index=False, lineterminator="\n")

        for record in records:
            trial_started = time.perf_counter()
            record["status"] = "running"
            _write_records(output / "trials.json", records)
            try:
                model, group, year = record["model"], record["feature_group"], record["validation_year"]
                fold = prepared[(model, group, year)]
                record.update(train_rows=len(fold.train), prediction_rows=len(fold.validation),
                              feature_names=list(fold.x_train.columns))
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always")
                    try:
                        fitted = fit_model(model, record["parameters"], fold.x_train, fold.train["label"])
                        record.update(effective_params=fitted.effective_params,
                                      library_version=fitted.library_version)
                        predicted = fitted.predict(fold.x_validation)
                    finally:
                        record["warnings"] = [f"{w.category.__name__}: {w.message}" for w in captured]
                rows = evaluation[year]
                by_key = pd.Series(predicted, index=fold.validation.row_id)
                predictions = rows.row_id.map(by_key).to_numpy(dtype=float)
                table = evaluate_predictions(rows, predictions)
                table.insert(0, "validation_year", year)
                folder = output / "fits" / record["trial_id"]
                folder.mkdir(parents=True)
                result = rows[["row_id", "ticker", "signal_session", "entry_time", "exit_time",
                               "eligible", "label_available", "label"]].copy()
                result["prediction"] = predictions
                result.to_csv(folder / "predictions.csv", index=False, float_format="%.17g", lineterminator="\n")
                table.to_csv(folder / "weekly_metrics.csv", index=False, float_format="%.17g", lineterminator="\n")
                weekly[record["trial_id"]] = table
                record.update(status="completed",
                              predictions_path=(folder / "predictions.csv").relative_to(output).as_posix(),
                              weekly_metrics_path=(folder / "weekly_metrics.csv").relative_to(output).as_posix())
            except KeyboardInterrupt:
                record.update(status="cancelled", error="KeyboardInterrupt")
                raise
            except Exception as exc:
                record.update(status="failed", error=_error(exc))
            finally:
                record["elapsed_seconds"] = time.perf_counter() - trial_started
                _write_records(output / "trials.json", records)
            if progress:
                progress(deepcopy(record))
        summaries, selection = _summary(records, weekly)
        status = selection["status"]
    except BaseException as exc:
        interrupted = exc
        status = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
        for record in records:
            if record["status"] in {"pending", "running"}:
                record["status"] = "not_run"
        _write_records(output / "trials.json", records)
        selection = {
            "status": status, "selected": {}, "failed_specifications": {},
            "error": _error(exc), "final_models_fitted": False, "holdout_accessed": False,
        }
    finally:
        _json(output / "candidate_summary.json", summaries)
        _json(output / "selection.json", selection)
        counts = {name: sum(r["status"] == name for r in records)
                  for name in ("completed", "failed", "cancelled", "not_run", "pending", "running")}
        _json(output / "manifest.json", {
            "schema_version": 1, "purpose": "development_validation", "status": status,
            "created_utc": now.isoformat(), "elapsed_seconds": time.perf_counter() - started,
            "planned_fits": len(plan), "trial_status_counts": counts,
            "validation_years": list(VALIDATION_YEARS),
            "source_fold_manifest_sha256": sha256_file(retained / "manifest.json"),
            "source_sha256": {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            "dependencies": {name: importlib.metadata.version(name)
                             for name in ("numpy", "pandas", "scikit-learn", "lightgbm")},
            "models_fitted": sum("effective_params" in r for r in records),
            "final_models_fitted": False, "holdout_accessed": False,
            "files": {p.relative_to(output).as_posix(): sha256_file(p)
                      for p in sorted(output.rglob("*")) if p.is_file()},
        })
        for path in output.rglob("*"):
            if path.is_file():
                path.chmod(0o444)
    if interrupted is not None:
        print(f"Validation {status}; retained records: {output}", file=sys.stderr)
        raise interrupted
    return output


def verify_validation(path) -> dict:
    """Verify complete or failed search artifacts without fitting any model."""
    root = Path(path)
    manifest = verify_snapshot(root)
    if (manifest.get("purpose") != "development_validation"
            or manifest.get("validation_years") != list(VALIDATION_YEARS)
            or manifest.get("planned_fits") != 192):
        raise ValueError("Not a supported 192-fit development validation artifact")
    required = {"plan.json", "trials.json", "candidate_summary.json", "selection.json",
                "inputs/folds/manifest.json"}
    if not required.issubset(manifest["files"]):
        raise ValueError("Incomplete validation manifest")
    if sha256_file(root / "inputs/folds/manifest.json") != manifest["source_fold_manifest_sha256"]:
        raise ValueError("Fold provenance mismatch")
    verify_folds(root / "inputs/folds")
    records = json.loads((root / "trials.json").read_text())
    plan = json.loads((root / "plan.json").read_text())
    if (plan != validation_plan() or len(records) != 192
            or len({r["trial_id"] for r in records}) != 192
            or [r["trial_id"] for r in records] != [r["trial_id"] for r in plan]):
        raise ValueError("Validation trial inventory differs from the full plan")
    for expected, recorded in zip(plan, records):
        if any(recorded.get(key) != value for key, value in expected.items()):
            raise ValueError("Recorded trial differs from the registered candidate or fold")
    counts = {name: sum(r["status"] == name for r in records)
              for name in ("completed", "failed", "cancelled", "not_run", "pending", "running")}
    if counts != manifest["trial_status_counts"] or sum(counts.values()) != 192:
        raise ValueError("Validation status counts do not match the retained trials")
    selection = json.loads((root / "selection.json").read_text())
    if selection["status"] != manifest["status"]:
        raise ValueError("Selection status differs from the run manifest")
    if manifest["status"] == "completed" and (
            set(selection["selected"]) != {"R1", "R2", "R3", "L1", "L2", "L3"}
            or counts["pending"] or counts["running"] or counts["not_run"] or counts["cancelled"]):
        raise ValueError("Completed validation must select all six specifications")
    return manifest


def _same_summary(actual, expected) -> bool:
    """Allow only serialization-scale float differences, not changed decisions."""
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys() == expected.keys()
                and all(_same_summary(actual[k], v) for k, v in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(_same_summary(a, b) for a, b in zip(actual, expected)))
    if isinstance(expected, float):
        return (type(actual) in {int, float} and np.isfinite(actual)
                and bool(np.isclose(actual, expected, rtol=1e-12, atol=1e-12)))
    return type(actual) is type(expected) and actual == expected


def verify_selection(path) -> dict:
    """Rebuild a completed selection from retained predictions, without fitting.

    Hash checks establish consistency with the supplied manifest. This additional
    check establishes the link between original development rows, weekly scores,
    candidate summaries and all six winners under the registered decision rule.
    """
    root = Path(path)
    manifest = verify_validation(root)
    if manifest["status"] != "completed":
        raise ValueError("Final fitting requires a completed development validation")
    if manifest.get("holdout_accessed") is not False or manifest.get("final_models_fitted") is not False:
        raise ValueError("Expected development-only validation provenance")
    records = json.loads((root / "trials.json").read_text())
    panel = load_panel(root / "inputs/folds/panel.csv")
    evaluation = {}
    for year in VALIDATION_YEARS:
        start = pd.Timestamp(f"{year}-01-01", tz="America/New_York").tz_convert("UTC")
        end = pd.Timestamp(f"{year + 1}-01-01", tz="America/New_York").tz_convert("UTC")
        evaluation[year] = panel.loc[panel.entry_time.ge(start) & panel.entry_time.lt(end)
                                     & panel.exit_time.lt(end)].copy().reset_index(drop=True)
    weekly = {}
    metadata_columns = ["row_id", "ticker", "signal_session", "entry_time", "exit_time",
                        "eligible", "label_available", "label"]
    try:
        for record in records:
            if record["status"] not in {"completed", "failed"}:
                raise ValueError("Completed selection has unfinished validation trials")
            if record["status"] == "failed":
                continue
            prediction_name = f"fits/{record['trial_id']}/predictions.csv"
            weekly_name = f"fits/{record['trial_id']}/weekly_metrics.csv"
            if (record.get("predictions_path") != prediction_name
                    or record.get("weekly_metrics_path") != weekly_name
                    or prediction_name not in manifest["files"] or weekly_name not in manifest["files"]):
                raise ValueError("Selected trial artifacts are missing or not manifest-bound")
            rows = evaluation[record["validation_year"]]
            # Python float preserves the retained 17-digit prediction values exactly.
            saved = pd.read_csv(root / prediction_name,
                                converters={"prediction": lambda value: float(value or "nan")})
            if (list(saved.columns) != [*metadata_columns, "prediction"]
                    or saved.row_id.tolist() != rows.row_id.tolist()):
                raise ValueError("Retained predictions differ from the original development row keys")
            predictions = saved.prediction.to_numpy(dtype=float)
            expected_predictions = rows[metadata_columns].copy()
            expected_predictions["prediction"] = predictions
            if expected_predictions.to_csv(index=False, float_format="%.17g", lineterminator="\n") != (
                    root / prediction_name).read_text():
                raise ValueError("Retained prediction metadata differs from the original panel")
            table = evaluate_predictions(rows, predictions)
            table.insert(0, "validation_year", record["validation_year"])
            if table.to_csv(index=False, float_format="%.17g", lineterminator="\n") != (
                    root / weekly_name).read_text():
                raise ValueError("Weekly metrics disagree with retained predictions and original labels")
            weekly[record["trial_id"]] = table
        expected_candidates, expected_selection = _summary(records, weekly)
        candidates = json.loads((root / "candidate_summary.json").read_text())
        selection = json.loads((root / "selection.json").read_text())
        if not _same_summary(candidates, expected_candidates):
            raise ValueError("Candidate summaries disagree with retained weekly metrics")
        # Candidate IDs, failure states and the winning set must match exactly.
        if expected_selection["status"] != "completed" or not _same_summary(selection, expected_selection):
            raise ValueError("Selection winners disagree with the registered selection rule")
        for candidate in candidates:
            _parameters(candidate["model"], candidate["parameters"])
        for candidate in selection["selected"].values():
            _parameters(candidate["model"], candidate["parameters"])
        return selection
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed retained validation selection") from exc
