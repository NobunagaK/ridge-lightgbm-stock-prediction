"""Controlled fixed-model test inference, statistics, accounts and semantic replay.

The public development evaluators keep their original date restrictions. This
module first verifies all three immutable parents, then reuses their numerical
primitives. A contact declaration is evidence supplied by the researcher, not
proof that no person has previously seen the test outcomes.
"""

from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from stockrank.backtest.runner import _render_accounts
from stockrank.baselines import predict_baseline
from stockrank.data import sha256_file
from stockrank.evaluation.adapters import EvaluationInput, PREDICTION_COLUMNS
from stockrank.evaluation.runner import _files, _json_bytes, _producer, _verify_producer
from stockrank.evaluation.statistics import MAIN_SPECIFICATIONS, _analyze_test
from stockrank.features import FEATURE_GROUPS
from stockrank.persistence import load_model
from stockrank.posttraining.artifacts import clean, read_json, write_csv, write_json
from stockrank.posttraining.persistence import load_policy
from stockrank.posttraining.protocol import CONTROLS, FINAL_SEEDS, METHODS

from .bundle import manifest_hash, publish, verify_bundle
from .holdout import load_holdout_calendar, load_holdout_panel, load_holdout_prices, verify_holdout


_TYPE = "controlled_test"
_FAMILIES = (("mainline", "mainline"), ("posttraining", "extension"))
_PARENT_TYPES = ("joint_protocol_freeze", "final_model_binding", "holdout")


def _parent_evidence(freeze_dir, binding_dir, holdout_dir, *, _already_verified=False):
    """Byte/inventory verification only; suitable for a preverified remote run."""
    paths = tuple(Path(path) for path in (freeze_dir, binding_dir, holdout_dir))
    records = (tuple(read_json(path / "manifest.json") for path in paths) if _already_verified else
               tuple(verify_bundle(path, kind) for path, kind in zip(paths, _PARENT_TYPES)))
    frozen, binding, holdout = records
    hashes = dict(zip(("freeze_manifest_sha256", "binding_manifest_sha256", "holdout_manifest_sha256"),
                      (manifest_hash(path) for path in paths)))
    if (binding.get("freeze_manifest_sha256") != hashes["freeze_manifest_sha256"]
            or holdout.get("freeze_manifest_sha256") != hashes["freeze_manifest_sha256"]
            or holdout.get("binding_manifest_sha256") != hashes["binding_manifest_sha256"]):
        raise ValueError("Controlled test parents belong to different freeze/model generations")
    if binding.get("status") != "completed" or holdout.get("status") != "completed":
        raise ValueError("Controlled test requires complete model and holdout parents")
    origin, contact = frozen.get("origin"), frozen.get("holdout_access_status")
    if origin not in {"market", "synthetic", "unknown"} or contact not in {"untouched", "unknown", "accessed_exploratory"}:
        raise ValueError("Unknown source/contact declaration")
    for record in (binding, holdout):
        if record.get("origin") != origin or record.get("holdout_access_status") != contact:
            raise ValueError("Source/contact declarations differ across the frozen parent chain")
    development = frozen.get("development_snapshot_manifest_sha256")
    if (not isinstance(development, str) or holdout.get("development_snapshot_manifest_sha256") != development
            or binding.get("development_snapshot_manifest_sha256", development) != development):
        raise ValueError("Controlled test parents disagree on the frozen development snapshot")
    if (holdout.get("holdout_accessed") is not True or holdout.get("models_fitted") is not False
            or holdout.get("metrics_computed") is not False):
        raise ValueError("Unexpected holdout preparation status")
    for kind, expected in (("freeze", hashes["freeze_manifest_sha256"]),
                           ("binding", hashes["binding_manifest_sha256"])):
        if sha256_file(paths[2] / "inputs" / f"source_{kind}_manifest.json") != expected:
            raise ValueError("Holdout retained parent manifest differs from the supplied generation")
    if (manifest_hash(paths[2] / "snapshot") != holdout.get("source_snapshot_manifest_sha256")
            or manifest_hash(paths[2] / "inputs/development_snapshot") != development):
        raise ValueError("Holdout retained snapshot manifests differ from the parent declarations")
    return records, {**hashes, "origin": origin, "holdout_access_status": contact,
                     "development_snapshot_manifest_sha256": development,
                     "source_snapshot_manifest_sha256": holdout["source_snapshot_manifest_sha256"]}


def _frame(panel, specification, seed, scores, returns, error=None):
    eligible = panel.eligible.to_numpy(dtype=bool)
    scores, returns = scores.copy(), returns.copy()
    status = np.where(eligible, "ok", "signal_ineligible").astype(object)
    if error is not None:
        status[eligible] = "prediction_failed_" + error
        scores[eligible], returns[eligible] = np.nan, np.nan
    else:
        usable = np.isfinite(scores)
        if specification != "B1":
            usable &= np.isfinite(returns)
        status[eligible & ~usable] = "nonfinite_prediction"
        scores[eligible & ~usable], returns[eligible & ~usable] = np.nan, np.nan
    return pd.DataFrame({"row_id": panel.row_id.to_numpy(), "specification": specification,
                         "seed": pd.Series([seed] * len(panel), dtype=object),
                         "score_norm": scores, "y_pred_return": returns,
                         "eligible": eligible, "status": status})[PREDICTION_COLUMNS]


def predict_fixed(binding_dir, panel: pd.DataFrame) -> dict:
    """Run eight/seventeen frozen predictors; the caller verifies binding and panel.

    Loading checks each predictor's native schema and locked dependencies, but
    does not authorize any date interval. This inference-only primitive supports
    cross-machine reload checks without recomputing the reference statistics.
    A numerical forward failure remains in the complete roster as failed rows;
    a corrupted model package is rejected by its loader before inference.
    """
    root = Path(binding_dir)
    eligible = panel.eligible.to_numpy(dtype=bool)
    frames = {"mainline": [], "extension": []}
    for spec in MAIN_SPECIFICATIONS:
        if spec in {"B0", "B1"}:
            scores = predict_baseline(panel, spec).prediction.to_numpy(dtype=float)
            returns = scores.copy() if spec == "B0" else np.full(len(panel), np.nan)
            frames["mainline"].append(_frame(panel, spec, None, scores, returns))
            continue
        model = load_model(root / "models/mainline/models" / spec)
        if model.metadata["specification"] != spec:
            raise ValueError("A bound model directory contains the wrong specification")
        scores, error = np.full(len(panel), np.nan), None
        try:
            if eligible.any():
                scores[eligible] = model.predict(panel.loc[eligible, list(FEATURE_GROUPS["F" + spec[1]])])
        except (ValueError, FloatingPointError, ArithmeticError) as exc:
            error = type(exc).__name__
        frames["mainline"].append(_frame(panel, spec, None, scores, scores.copy(), error))
    roster = [(method, None) for method in CONTROLS]
    roster.extend((method, seed) for method in METHODS for seed in FINAL_SEEDS)
    for method, seed in roster:
        identity = method if seed is None else f"{method}-{seed}"
        model = load_policy(root / "models/extension/models" / identity)
        if model.metadata["method"] != method or model.metadata["seed"] != seed:
            raise ValueError("A bound policy directory contains the wrong method/seed")
        scores, returns = np.full(len(panel), np.nan), np.full(len(panel), np.nan)
        error = None
        try:
            if eligible.any():
                raw = panel.loc[eligible, list(FEATURE_GROUPS["F3"])]
                scores[eligible] = model.predict_scores(raw)
                returns[eligible] = model.predict_returns(raw)
        except (ValueError, FloatingPointError, ArithmeticError) as exc:
            error = type(exc).__name__
        frames["extension"].append(_frame(panel, method, seed, scores, returns, error))
    return {name: pd.concat(parts, ignore_index=True) for name, parts in frames.items()}


def _interpretation(origin, contact):
    authorized = origin == "market" and contact == "untouched"
    scope = "confirmatory_under_self_declared_untouched_status" if authorized else (
        "synthetic_mechanism_only" if origin == "synthetic" else "exploratory_only")
    return {"formal_interpretation_authorized": authorized, "interpretation_scope": scope,
            "holdout_access_status_is_self_declared": True,
            "untouched_status_independently_proven": False}


def _activate_criteria(results, family, origin, contact):
    """Interpret existing statistics under the frozen, family-specific criteria."""
    authorization = _interpretation(origin, contact)
    summary = results["summary"]
    summary.update(authorization, origin=origin, holdout_access_status=contact,
                   inference_scope=authorization["interpretation_scope"])
    for comparison in summary["primary_comparisons"]:
        if family == "mainline":
            point = comparison["point_estimate"]
            interval = results["bootstrap_results"]["comparisons"][comparison["comparison"]]["4"]
            lower = interval["lower"]
            years = comparison["by_entry_year"]
            complete_years = {year["entry_year"] for year in years} == {2024, 2025}
            defined_years = complete_years and all(year["mean_difference"] is not None for year in years)
            conditions = {
                "mean_difference_positive": None if point is None else point > 0,
                "interval_95_percent_above_zero": None if lower is None else lower > 0,
                "both_2024_2025_differences_positive": all(year["mean_difference"] > 0 for year in years) if defined_years else None,
                "coverage_within_5_percent": not comparison["unstable_coverage"],
            }
        else:
            descriptive = comparison["descriptive_criteria"]
            conditions = {key: value for key, value in descriptive.items() if key != "formal_verdict"}
            years = comparison["by_entry_year"]
            if {row["entry_year"] for row in years} != {2024, 2025}:
                conditions["all_reported_entry_year_differences_positive"] = None
        satisfied = all(value is True for value in conditions.values())
        if not authorization["formal_interpretation_authorized"]:
            verdict = authorization["interpretation_scope"]
        elif any(value is False for value in conditions.values()):
            verdict = "registered_improvement_criteria_not_met"
        elif any(value is None for value in conditions.values()):
            verdict = "insufficient_evidence_to_assess_registered_criteria"
        else:
            verdict = "registered_improvement_criteria_met"
        comparison.update(observed_criteria=conditions, confirmation_status=verdict,
                          formal_interpretation_authorized=authorization["formal_interpretation_authorized"],
                          improvement_claim_authorized=authorization["formal_interpretation_authorized"] and satisfied)
        if family == "posttraining":
            comparison["descriptive_criteria"]["formal_verdict"] = verdict
            comparison["ranking_and_calibration_tradeoff"] = comparison["mse_deterioration_over_5_percent"]
    return results


def _write_statistics(path, results):
    path.mkdir(parents=True)
    for name in ("weekly_metrics", "method_weekly_metrics", "paired_differences"):
        write_csv(path / f"{name}.csv", results[name])
    for name in ("summary", "bootstrap_results", "seed_breakdown"):
        if name in results:
            write_json(path / f"{name}.json", clean(results[name]))


def _render(binding_dir, holdout_dir, output, evidence):
    panel = load_holdout_panel(holdout_dir)
    windows = load_holdout_calendar(holdout_dir)
    if (len(windows) != 104 or len(panel) != 5200 or panel.ticker.nunique() != 50
            or windows.entry_session.dt.year.value_counts().to_dict() != {2024: 53, 2025: 51}):
        raise ValueError("The controlled test must preserve all 104 registered weeks and 50 stocks")
    predictions = predict_fixed(binding_dir, panel)
    opens, closes = load_holdout_prices(holdout_dir)
    calendar = windows[["signal_session"]].assign(entry_year=windows.entry_session.dt.year.to_numpy())
    inputs = output / "inputs"
    inputs.mkdir()
    shutil.copyfile(Path(holdout_dir) / "panel.csv", inputs / "panel.csv")
    shutil.copyfile(Path(holdout_dir) / "calendar.csv", inputs / "calendar.csv")
    family_records = {}
    for family, directory in _FAMILIES:
        destination = output / directory
        destination.mkdir()
        frame = predictions[directory]
        write_csv(destination / "predictions.csv", frame)
        roster = [{"specification": specification, "seed": None if pd.isna(seed) else int(seed)}
                  for specification, seed in frame[["specification", "seed"]].drop_duplicates().itertuples(index=False, name=None)]
        results = _analyze_test(family, panel, frame, calendar)
        _activate_criteria(results, family, evidence["origin"], evidence["holdout_access_status"])
        _write_statistics(destination / "evaluation", results)
        accounts_input = EvaluationInput(panel, frame, calendar, "final_test", evidence["origin"], {"roster": roster})
        backtest = destination / "backtest"
        backtest.mkdir()
        accounts = _render_accounts(family, accounts_input, {"test_2024_2025": windows}, opens, closes, backtest)
        failures = frame.loc[frame.eligible & frame.status.ne("ok")]
        family_records[directory] = {
            "specification_count": len(roster), "prediction_rows": len(frame),
            "failed_prediction_rows": len(failures),
            "prediction_failure_status_counts": {str(key): int(value) for key, value in failures.status.value_counts().items()},
            "portfolio_status": "completed" if all(row["status"] == "completed" for row in accounts["accounts"])
                                else "completed_with_invalid_accounts",
            "account_count": len(accounts["accounts"]),
            "invalid_account_count": sum(row["status"] != "completed" for row in accounts["accounts"]),
            "primary_comparisons": results["summary"]["primary_comparisons"],
        }
    return clean({**evidence, **_interpretation(evidence["origin"], evidence["holdout_access_status"]),
                  "status": "completed" if all(row["failed_prediction_rows"] == 0 and row["invalid_account_count"] == 0
                                                for row in family_records.values()) else "completed_with_invalid_results",
                  "purpose": "controlled_final_test", "holdout_accessed": True,
                  "models_fitted": False, "hyperparameters_selected": False, "metrics_computed": True,
                  "test_weeks": 104, "test_rows": 5200, "stocks": 50,
                  "entry_year_weeks": {"2024": 53, "2025": 51}, "families": family_records,
                  "portfolio_segment": "test_2024_2025", "cross_year_account_reset": False,
                  "inference_verification": "actual_forward_replay_of_all_8_mainline_and_17_extension_predictors"})


def _verified_context(freeze_dir, binding_dir, holdout_dir):
    # The holdout verifier first verifies its freeze/binding, so do not repeat
    # those expensive semantic checks separately before opening the panel.
    verify_holdout(freeze_dir, binding_dir, holdout_dir)
    return _parent_evidence(freeze_dir, binding_dir, holdout_dir, _already_verified=True)[1]


def _run_name(evidence):
    identity = {key: evidence[key] for key in ("freeze_manifest_sha256", "binding_manifest_sha256", "holdout_manifest_sha256")}
    return "test-" + sha256(_json_bytes(identity)).hexdigest()[:24]


def evaluate_test(freeze_dir, binding_dir, holdout_dir, output_dir):
    """Publish deterministic results once per immutable parent triple; never fit."""
    evidence = _verified_context(freeze_dir, binding_dir, holdout_dir)
    parent = Path(output_dir).resolve()
    if any(parent.is_relative_to(Path(path).resolve()) for path in (freeze_dir, binding_dir, holdout_dir)):
        raise ValueError("Controlled test output must be outside every immutable input")
    destination = parent / _run_name(evidence)
    if destination.exists() or destination.is_symlink():
        _verify_test_with_context(freeze_dir, binding_dir, holdout_dir, destination, evidence)
        return destination
    from .freeze import require_frozen_runtime
    frozen_header = read_json(Path(freeze_dir) / "manifest.json")
    require_frozen_runtime(frozen_header)
    def build(stage):
        header = _render(binding_dir, holdout_dir, stage, evidence)
        # A long calculation must not be published under a runtime changed
        # after its initial gate. Historical replay deliberately omits this gate.
        require_frozen_runtime(frozen_header)
        for kind, path in (("freeze", freeze_dir), ("binding", binding_dir), ("holdout", holdout_dir)):
            shutil.copyfile(Path(path) / "manifest.json", stage / "inputs" / f"source_{kind}_manifest.json")
        return {**header, "producer": _producer()}
    return publish(parent, _TYPE, build, name=destination.name)


def verify_test_evidence(freeze_dir, binding_dir, holdout_dir, test_dir):
    """Verify bytes and parent linkages without local floating-point recomputation.

    Use this for a remote reference that was semantically verified on its
    originating platform. Hash consistency alone does not authenticate its
    provenance or prove that the original numerical computation was correct.
    """
    _, evidence = _parent_evidence(freeze_dir, binding_dir, holdout_dir)
    return _check_test_evidence(freeze_dir, binding_dir, holdout_dir, test_dir, evidence)


def _check_test_evidence(freeze_dir, binding_dir, holdout_dir, test_dir, evidence):
    root = Path(test_dir)
    header = verify_bundle(root, _TYPE)
    for key, expected in evidence.items():
        if header.get(key) != expected:
            raise ValueError("Controlled test parent binding differs: " + key)
    if (header.get("holdout_accessed") is not True or header.get("models_fitted") is not False
            or header.get("hyperparameters_selected") is not False or header.get("metrics_computed") is not True
            or header.get("purpose") != "controlled_final_test"):
        raise ValueError("Unexpected controlled-test execution declaration")
    for kind, path in (("freeze", freeze_dir), ("binding", binding_dir), ("holdout", holdout_dir)):
        if sha256_file(root / "inputs" / f"source_{kind}_manifest.json") != manifest_hash(path):
            raise ValueError("Controlled test retained parent manifest differs")
    for name in ("panel.csv", "calendar.csv"):
        if sha256_file(root / "inputs" / name) != sha256_file(Path(holdout_dir) / name):
            raise ValueError("Controlled test retained panel/calendar differs from its gated source")
    for key, value in _interpretation(evidence["origin"], evidence["holdout_access_status"]).items():
        if header.get(key) != value:
            raise ValueError("Controlled-test interpretation exceeds the provenance/contact declaration")
    _verify_producer(header.get("producer"))
    required = {"reproduction/evaluate.py", "evaluation/statistics.py", "backtest/accounting.py", "backtest/runner.py"}
    if not required.issubset(header["producer"]["source_sha256"]):
        raise ValueError("Missing controlled-test numerical source provenance")
    return header


def verify_test(freeze_dir, binding_dir, holdout_dir, test_dir):
    """Semantically replay all forwards, statistics and ledgers in the locked platform."""
    evidence = _verified_context(freeze_dir, binding_dir, holdout_dir)
    return _verify_test_with_context(freeze_dir, binding_dir, holdout_dir, test_dir, evidence)


def _verify_test_with_context(freeze_dir, binding_dir, holdout_dir, test_dir, evidence):
    header = _check_test_evidence(freeze_dir, binding_dir, holdout_dir, test_dir, evidence)
    root = Path(test_dir)
    with TemporaryDirectory(prefix="stockrank-test-replay-") as temporary:
        replay = Path(temporary)
        expected = _render(binding_dir, holdout_dir, replay, evidence)
        retained = {"inputs/source_" + kind + "_manifest.json" for kind in ("freeze", "binding", "holdout")}
        if set(header["files"]) != _files(replay) | retained:
            raise ValueError("Controlled test contains missing or unexpected outputs")
        for relative in _files(replay):
            if sha256_file(replay / relative) != header["files"][relative]:
                raise ValueError("Controlled test replay differs: " + relative)
    actual = {key: value for key, value in header.items() if key not in {"artifact_type", "schema_version", "files", "producer"}}
    if _json_bytes(actual) != _json_bytes(expected):
        raise ValueError("Controlled-test metadata differs from semantic replay")
    return header
