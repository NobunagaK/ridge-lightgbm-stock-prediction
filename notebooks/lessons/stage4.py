"""Stateful, offline final-fit lessons using real synthetic validation artifacts.

The synthetic 192-trial search and six final fits run once per teaching session.
Later lessons verify and reuse their saved paths; no completed result is invented.
"""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from stockrank.baselines import baseline_policy, predict_baseline
from stockrank.calendar import weekly_windows
from stockrank.data import sha256_file
from stockrank.features import FEATURES, FEATURE_GROUPS
from stockrank.final_fit import fit_final_models, load_final_model, verify_final_models
from stockrank.folds import prepare_folds, verify_folds
from stockrank.metrics import evaluate_predictions
from stockrank.panel import verify_panel
from stockrank.persistence import verify_model
from stockrank.prediction import predict_panel, verify_predictions
from stockrank.preprocessing import FoldPreprocessor
from stockrank.splits import load_panel, split_final_fit, split_panel, validate_panel
from stockrank.validation import run_validation, verify_validation


STEPS = (
    "refit_objective", "synthetic_inputs", "development_search", "final_membership",
    "final_refit", "frozen_pipeline", "baselines", "prediction_contract",
    "fresh_process", "tamper_detection", "version_boundary", "frozen_predictions", "provenance",
)
SPECIFICATIONS = ("R1", "R2", "R3", "L1", "L2", "L3")
SEED = 548704


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(item) for item in value]
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _json(path, value):
    Path(path).write_text(json.dumps(_clean(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def _state(root):
    path = root / "state.json"
    if not path.exists():
        return {"schema_version": 1, "synthetic": True, "seed": SEED}
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("synthetic") is not True or state.get("seed") != SEED:
        raise ValueError("This session is not the registered synthetic stage4 fixture")
    return state


def _path(root, name):
    state = _state(root)
    if name not in state:
        prerequisites = {"panel": "synthetic_inputs", "folds": "synthetic_inputs",
                         "validation": "development_search", "final_models": "final_refit",
                         "predictions": "frozen_predictions"}
        raise ValueError("Run the earlier lesson step first: " + prerequisites[name])
    result = (root / state[name]).resolve()
    if not result.is_relative_to(root.resolve()) or not result.is_dir():
        raise ValueError("Saved lesson artifacts must exist inside this teaching session")
    return result


def _remember(root, **paths):
    state = _state(root)
    state.update({name: path.resolve().relative_to(root.resolve()).as_posix()
                  for name, path in paths.items()})
    _json(root / "state.json", state)


def _source_panel(root):
    path = _path(root, "panel")
    verify_panel(path)
    return load_panel(path)


def _expected_failure(operation):
    try:
        operation()
    except (ValueError, RuntimeError) as exc:
        return {"type": type(exc).__name__, "message": str(exc)}
    raise AssertionError("The intentionally invalid example was unexpectedly accepted")


def _refit_objective(root):
    # This two-block algebra example has no clipping; it isolates n*lambda and refitting.
    x = np.array([-1., 1., -2., 2.])[:, None]
    y, lam = np.array([-1., 1., -6., 6.]), 1.
    a = Ridge(alpha=2 * lam, solver="svd").fit(x[:2], y[:2])
    b = Ridge(alpha=2 * lam, solver="svd").fit(x[2:], y[2:])
    pooled = Ridge(alpha=4 * lam, solver="svd").fit(x, y)
    wrong = Ridge(alpha=2 * lam, solver="svd").fit(x, y)
    np.testing.assert_allclose([a.coef_[0], b.coef_[0], pooled.coef_[0]],
                               [.5, 2.4, 26 / 14], rtol=1e-12)
    averaged = (a.coef_[0] + b.coef_[0]) / 2
    assert not np.isclose(averaged, pooled.coef_[0])
    grid = np.linspace(-2.5, 2.5, 41)
    return {"lambda_normalized": lam, "x": x.ravel(), "y": y,
            "rows": [
                {"method": "block A", "n": 2, "alpha": 2., "beta": a.coef_[0]},
                {"method": "block B", "n": 2, "alpha": 2., "beta": b.coef_[0]},
                {"method": "average of block coefficients", "n": None, "alpha": None,
                 "beta": averaged},
                {"method": "refit A+B, fixed lambda", "n": 4, "alpha": 4.,
                 "beta": pooled.coef_[0]},
                {"method": "wrong: keep old alpha", "n": 4, "alpha": 2.,
                 "beta": wrong.coef_[0]},
            ], "grid": grid, "refit_predictions": pooled.predict(grid[:, None]),
            "averaged_predictions": grid * averaged,
            "normal_equation": {"sum_x_squared": 10., "sum_xy": 26., "n_lambda": 4.},
            "interpretation": "Independent algebra with fixed coordinates, not a fold ensemble or stock result"}


def _make_panel():
    windows = weekly_windows("2015-01-01", "2024-01-01")
    regular = windows.loc[windows.entry_session.dt.year.between(2016, 2023)]
    regular = regular.groupby(regular.entry_session.dt.year, sort=True).head(4)
    boundary = windows.loc[windows.signal_session.isin(pd.to_datetime([
        "2015-12-24", "2019-12-27", "2023-12-22"]))]
    selected = pd.concat([regular, boundary]).drop_duplicates("signal_session").sort_values("signal_session")
    rng, pieces = np.random.default_rng(SEED), []
    for window in selected.to_dict("records"):
        frame = pd.DataFrame({key: [value] * 50 for key, value in window.items()})
        frame["ticker"] = [f"SYN{i:03}" for i in range(50)]
        for name in FEATURES:
            values = rng.normal(size=50)
            frame[name] = np.abs(values) if name.startswith("vol_") else values
        frame["label"] = .01 * frame.ret_1 + .002 * frame.ret_5
        frame["quote_valid"] = frame["history_61_valid"] = frame["eligible"] = True
        frame["feature_time_max"] = frame.signal_time
        frame["label_maturity_time"] = frame.exit_time
        frame["label_reason"] = ""
        pieces.append(frame)
    panel = pd.concat(pieces, ignore_index=True)
    # The last scheduled exit is a calendar timestamp, never a looked-up holdout price.
    late = panel.exit_session.ge(pd.Timestamp("2024-01-01"))
    missing = panel.signal_session.eq(pd.Timestamp("2020-01-03")) & panel.ticker.eq("SYN000")
    invalid = panel.signal_session.eq(pd.Timestamp("2022-01-07")) & panel.ticker.eq("SYN049")
    panel.loc[late | missing, "label"] = np.nan
    panel.loc[late, "label_reason"] = "exit_outside_development"
    panel.loc[missing, "label_reason"] = "synthetic_missing_label"
    panel.loc[invalid, "ret_60"] = np.nan
    panel.loc[invalid, "eligible"] = False
    panel["label_available"] = panel.label.notna()
    panel["label_available_time"] = panel.exit_time.where(panel.label_available)
    panel["supervised_eligible"] = panel.eligible & panel.label_available
    panel["eligible_count"] = panel.groupby("signal_session").eligible.transform("sum")
    panel["ranking_eligible"] = panel.eligible_count.ge(40)
    return validate_panel(panel)


def _synthetic_inputs(root):
    reused = "folds" in _state(root)
    if reused:
        source, folds = _path(root, "panel"), _path(root, "folds")
        verify_panel(source)
        verify_folds(folds)
        panel = load_panel(source)
    else:
        source = root / "synthetic_panel"
        source.mkdir(exist_ok=False)
        panel = _make_panel()
        panel.to_csv(source / "panel.csv", index=False, float_format="%.17g", lineterminator="\n")
        _json(source / "manifest.json", {
            "schema_version": 1, "purpose": "development_panel", "synthetic": True,
            "fixture": "stage4_direct_feature_fixture", "seed": SEED,
            "feature_groups": FEATURE_GROUPS,
            "audit": {"status": "checks_passed", "rows": len(panel),
                      "scope": "synthetic panel timing/schema, not market or OHLCV audit"},
            "files": {"panel.csv": sha256_file(source / "panel.csv")},
        })
        folds = prepare_folds(source, root / "folds")
        _remember(root, panel=source, folds=folds)
    rows = panel.assign(year=panel.entry_session.dt.year).groupby("year").agg(
        rows=("ticker", "size"), weeks=("signal_session", "nunique"),
        eligible=("eligible", "sum"), labels=("label_available", "sum")).reset_index()
    return {"rows": rows.to_dict("records"), "total_rows": len(panel),
            "weeks": panel.signal_session.nunique(), "stocks": panel.ticker.nunique(),
            "reused": reused, "fits_executed": 0, "seed": SEED,
            "panel_sha256": sha256_file(source / "panel.csv"),
            "artifact_paths": [source.relative_to(root.parent).as_posix(),
                               folds.relative_to(root.parent).as_posix()],
            "sample": panel[["row_id", "entry_session", "exit_session", "ret_1", "label"]].head(6).to_dict("records"),
            "interpretation": "Invented feature values under protocol names, not OHLCV-derived prices; labels have a deliberately easy linear rule"}


def _development_search(root):
    reused = "validation" in _state(root)
    if reused:
        output = _path(root, "validation")
    else:
        output = run_validation(_path(root, "folds"), root / "validation")
        _remember(root, validation=output)
    manifest = verify_validation(output)
    if manifest["status"] != "completed":
        raise ValueError("Synthetic validation did not complete; inspect its saved failures before final fitting")
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    rows = [{"specification": spec, **value} for spec, value in selection["selected"].items()]
    assert set(selection["selected"]) == set(SPECIFICATIONS)
    return {"rows": rows, "reused": reused, "fits_executed": 0 if reused else manifest["models_fitted"],
            "recorded_fits": manifest["models_fitted"], "trial_status_counts": manifest["trial_status_counts"],
            "status": manifest["status"], "selection_sha256": sha256_file(output / "selection.json"),
            "artifact_path": output.relative_to(root.parent).as_posix(),
            "interpretation": "Actual fixed 192-fit search on this synthetic fixture; selected settings have no market evidential meaning"}


def _final_membership(root):
    panel = _source_panel(root)
    final, v1 = split_final_fit(panel), split_panel(panel, 2020)
    ids = {"SYN000|2015-12-24", "SYN000|2019-12-27", "SYN000|2020-01-03",
           "SYN049|2022-01-07", "SYN000|2023-12-22", "SYN001|2020-01-03"}
    selected = final.assignments.loc[final.assignments.row_id.isin(ids)].copy()
    selected["V1_split"] = selected.row_id.map(v1.assignments.set_index("row_id")["split"])
    assert "SYN000|2019-12-27" in set(final.train.row_id)
    assert "SYN000|2019-12-27" not in set(v1.train.row_id)
    assert "SYN000|2023-12-22" not in set(final.train.row_id)
    return {"rows": selected.to_dict("records"), "metadata": final.metadata,
            "train_rows": len(final.train), "source_rows": len(panel),
            "by_year": final.train.groupby(final.train.entry_session.dt.year).size().rename("rows").reset_index().to_dict("records"),
            "fits_executed": 0,
            "interpretation": "A label may be unavailable to V1 but mature by final fitting; previous validation years become training only after settings are fixed"}


def _final_refit(root):
    reused = "final_models" in _state(root)
    if reused:
        output = _path(root, "final_models")
    else:
        output = fit_final_models(_path(root, "validation"), root / "final_models")
        _remember(root, final_models=output)
    manifest = verify_final_models(output)
    if manifest["status"] != "completed":
        raise ValueError("Final fitting did not complete; preserved partial artifacts are not deployable")
    rows = []
    for spec in SPECIFICATIONS:
        restored = load_final_model(output, spec)
        meta = restored.metadata
        candidate = meta["candidate"]
        lam = candidate["parameters"].get("lambda_normalized")
        alpha = meta["effective_params"].get("alpha")
        if lam is not None:
            np.testing.assert_allclose(alpha, restored.n_train * lam, rtol=1e-12)
        rows.append({"specification": spec, "candidate_id": candidate["candidate_id"],
                     "model": restored.model, "features": len(restored.feature_names),
                     "n_train": restored.n_train, "lambda_normalized": lam, "alpha": alpha,
                     "model_path": f"models/{spec}", "library_version": meta["library_version"]})
    return {"rows": rows, "status": manifest["status"], "reused": reused,
            "fits_executed": 0 if reused else manifest["models_fitted"],
            "recorded_fits": manifest["models_fitted"],
            "roundtrip": json.loads((output / "roundtrip.json").read_text(encoding="utf-8")),
            "artifact_path": output.relative_to(root.parent).as_posix(),
            "interpretation": "Six fresh fits after fixed synthetic selection; no continuation of fold estimator state"}


def _frozen_pipeline(root):
    train = pd.DataFrame({"x": [0., 10., 20., 30., 40.]})
    processor = FoldPreprocessor.fit(train, ("x",))
    grid = pd.DataFrame({"x": [-20., 0., 10., 20., 30., 40., 100.]})
    clipped = processor.transform(grid, model="lightgbm").x.to_numpy()
    standardized = processor.transform(grid, model="ridge").x.to_numpy()
    coefficient, intercept = .02, .01
    correct, wrong = intercept + coefficient * standardized, intercept + coefficient * grid.x.to_numpy()
    np.testing.assert_allclose(clipped[[0, -1]], [.4, 39.6], atol=1e-12)
    np.testing.assert_allclose(np.var(processor.transform(train, model="lightgbm").x), 193.664)
    return {"rows": [{"raw_x": raw, "clipped_x": clip, "z": z,
                      "correct_prediction": good, "wrong_raw_prediction": bad}
                     for raw, clip, z, good, bad in zip(grid.x, clipped, standardized, correct, wrong)],
            "preprocessor": processor.to_dict(), "training_values": train.x.to_list(),
            "coefficient": coefficient, "intercept": intercept,
            "standard_deviation": np.sqrt(193.664),
            "clipped_coordinate_coefficient": coefficient / np.sqrt(193.664),
            "clipped_coordinate_intercept": intercept - coefficient * 20 / np.sqrt(193.664),
            "interpretation": "Coefficients are deliberately supplied for arithmetic; this is not an additional fitted research model"}


def _baselines(root):
    panel = _source_panel(root)
    rows = panel.loc[panel.signal_session.eq(pd.Timestamp("2020-01-03"))].copy()
    b0, b1 = predict_baseline(rows, "B0"), predict_baseline(rows, "B1")
    np.testing.assert_allclose(b1.prediction, rows.ret_20)
    # Targets change only in this counterexample; a decision rule must not consult them.
    changed = rows.copy()
    changed["label"] = -999.
    np.testing.assert_array_equal(predict_baseline(changed, "B1").prediction.to_numpy(), b1.prediction.to_numpy())
    labels_removed = rows.drop(columns=[name for name in rows if name.startswith("label") or name == "supervised_eligible"])
    np.testing.assert_array_equal(predict_baseline(labels_removed, "B1").prediction.to_numpy(), b1.prediction.to_numpy())
    metrics = []
    for name, score in (("B0", b0.prediction.to_numpy()), ("B1", b1.prediction.to_numpy()),
                        ("10 * B1 (counterexample)", 10 * b1.prediction.to_numpy())):
        item = evaluate_predictions(rows, score).iloc[0].to_dict()
        metrics.append({"method": name, **item})
    np.testing.assert_allclose(metrics[1]["rank_ic"], metrics[2]["rank_ic"], atol=1e-12)
    assert metrics[1]["mse"] != metrics[2]["mse"]
    # A 39-stock cross-section can be scored; the evaluation gate is a separate layer.
    small = rows.iloc[:39].copy()
    small["eligible_count"], small["ranking_eligible"] = 39, False
    small_scores = predict_baseline(small, "B1")
    small_evaluation = evaluate_predictions(small, small_scores.prediction.to_numpy()).iloc[0].to_dict()
    bad_rows = panel.loc[panel.signal_session.eq(pd.Timestamp("2022-01-07"))]
    invalid = predict_baseline(bad_rows, "B1").loc[lambda frame: ~frame.eligible]
    previews = [{"row_id": row_id, "label_available": available, "raw_ret_20": raw,
                 "B0": zero, "B1": score}
                for row_id, available, raw, zero, score in zip(rows.row_id.head(8), rows.label_available.head(8),
                    rows.ret_20.head(8), b0.prediction.head(8), b1.prediction.head(8))]
    return {"rows": previews, "metrics": metrics, "invalid_rows": invalid.to_dict("records"),
            "policies": [baseline_policy("B0"), baseline_policy("B1")],
            "small_cross_section": small_evaluation, "small_scores_finite": np.isfinite(small_scores.prediction).all(),
            "changed_labels_preserve_scores": True, "fits_executed": 0,
            "interpretation": "B1 raw ret_20 is a ranking score, not a calibrated forecast of the next holding-period return; B0 IC is undefined"}


def _probe(root):
    final = _path(root, "final_models")
    verify_final_models(final)
    rows = split_final_fit(_source_panel(root)).train.head(8)
    return final, rows


def _prediction_contract(root):
    final, rows = _probe(root)
    results, rejected = [], []
    reports = json.loads((final / "roundtrip.json").read_text(encoding="utf-8"))
    for spec in SPECIFICATIONS:
        model = load_final_model(final, spec)
        names = list(model.feature_names)
        prediction = model.predict(rows[names])
        report = reports[spec]
        reference = pd.read_csv(final / report["predictions_path"],
                                converters={"prediction_before": float, "prediction_after": float})
        before = reference.set_index("row_id").loc[rows.row_id, "prediction_before"].to_numpy()
        np.testing.assert_allclose(prediction, before, atol=report["atol"], rtol=report["rtol"])
        results.append({"specification": spec, "rows": len(rows),
                        "max_abs_error_vs_before_save": np.max(np.abs(prediction - before)),
                        "atol": report["atol"], "rtol": report["rtol"],
                        "first_prediction": prediction[0], "ordered_features": names})
        if spec == "R1":
            bad_inputs = {"reversed_columns": rows[names[::-1]],
                          "missing_feature": rows[names[:-1]],
                          "extra_label": rows[names + ["label"]],
                          "nonfinite_value": rows[names].assign(**{names[0]: np.nan})}
            for name, values in bad_inputs.items():
                rejected.append({"case": name, **_expected_failure(lambda values=values: model.predict(values))})
    return {"rows": results, "rejected": rejected, "fits_executed": 0,
            "interpretation": "Raw feature columns in exact saved order; a zero prediction difference tests restoration, not forecast quality"}


_FRESH_PROCESS = '''
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor
from stockrank.preprocessing import FoldPreprocessor
from stockrank.final_fit import load_final_model
from stockrank.features import FEATURES
def forbidden(*args, **kwargs):
    raise AssertionError("Fresh-process restoration must not fit anything")
Ridge.fit = forbidden
LGBMRegressor.fit = forbidden
FoldPreprocessor.fit = forbidden
def no_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError("Fresh-process teaching must remain offline")
sys.addaudithook(no_network)
package, source, target = map(Path, sys.argv[1:])
rows = pd.read_csv(source, converters={name: float for name in FEATURES})
result = {}
for spec in ("R1", "R2", "R3", "L1", "L2", "L3"):
    model = load_final_model(package, spec)
    result[spec] = model.predict(rows[list(model.feature_names)]).tolist()
target.write_text(json.dumps(result, allow_nan=False) + "\\n", encoding="utf-8")
'''


def _fresh_process(root):
    final, rows = _probe(root)
    probe_dir = root / "prediction_probe"
    probe_dir.mkdir(exist_ok=True)
    source, target = probe_dir / "raw_features.csv", probe_dir / "fresh_predictions.json"
    rows[["row_id", *FEATURES]].to_csv(source, index=False, float_format="%.17g", lineterminator="\n")
    subprocess.run([sys.executable, "-c", _FRESH_PROCESS, str(final), str(source), str(target)],
                   cwd=root, check=True, text=True, capture_output=True, timeout=600)
    fresh = json.loads(target.read_text(encoding="utf-8"))
    reports = json.loads((final / "roundtrip.json").read_text(encoding="utf-8"))
    comparisons, points = [], []
    for spec in SPECIFICATIONS:
        report = reports[spec]
        original = pd.read_csv(final / report["predictions_path"],
                               converters={"prediction_before": float, "prediction_after": float})
        expected = original.set_index("row_id").loc[rows.row_id, "prediction_before"].to_numpy()
        actual = np.asarray(fresh[spec])
        np.testing.assert_allclose(actual, expected, atol=report["atol"], rtol=report["rtol"])
        comparisons.append({"specification": spec, "rows": len(rows),
                            "max_abs_error": np.max(np.abs(actual - expected)),
                            "atol": report["atol"], "rtol": report["rtol"], "status": "passed"})
        points.extend({"specification": spec, "row_id": row_id, "before_save": old,
                       "fresh_process": new} for row_id, old, new in zip(rows.row_id, expected, actual))
    _json(probe_dir / "comparison.json", comparisons)
    _json(probe_dir / "manifest.json", {
        "schema_version": 1, "purpose": "synthetic_prediction_probe", "synthetic": True,
        "holdout_accessed": False,
        "files": {name: sha256_file(probe_dir / name)
                  for name in ("raw_features.csv", "fresh_predictions.json", "comparison.json")},
    })
    return {"rows": comparisons, "points": points, "fits_executed": 0,
            "fit_methods_forbidden_in_child": True,
            "artifact_path": probe_dir.relative_to(root.parent).as_posix(),
            "interpretation": "Independent process restores six saved packages without fitting; comparison uses genuine pre-save predictions"}


def _tamper_detection(root):
    source = _path(root, "final_models") / "models/R1"
    original_hash = sha256_file(source / "ridge.json")
    with TemporaryDirectory(prefix="tamper-example-", dir=root) as temp:
        copy = Path(temp) / "model"
        shutil.copytree(source, copy)
        target = copy / "ridge.json"
        target.chmod(0o644)
        target.write_bytes(target.read_bytes() + b"\n")
        modified_hash = sha256_file(target)
        failure = _expected_failure(lambda: verify_model(copy))
    assert sha256_file(source / "ridge.json") == original_hash
    return {"rows": [{"file": "ridge.json", "original_sha256": original_hash,
                      "copy_sha256_after_one_newline": modified_hash}],
            "rejection": failure, "original_unchanged": True, "fits_executed": 0,
            "interpretation": "Hash detects byte changes, including harmless whitespace; it does not authenticate the author or prove market validity"}


def _version_boundary(root):
    source = _path(root, "final_models") / "models/R1"
    with TemporaryDirectory(prefix="version-example-", dir=root) as temp:
        copy = Path(temp) / "model"
        shutil.copytree(source, copy)
        meta_path, manifest_path = copy / "model_meta.json", copy / "manifest.json"
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_version = metadata["dependencies"]["numpy"]
        metadata["dependencies"]["numpy"] = "0.0.0"
        meta_path.chmod(0o644)
        _json(meta_path, metadata)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"]["model_meta.json"] = sha256_file(meta_path)
        manifest_path.chmod(0o644)
        _json(manifest_path, manifest)
        assert manifest["files"]["model_meta.json"] == sha256_file(meta_path)
        failure = _expected_failure(lambda: verify_model(copy))
    return {"rows": [{"dependency": "numpy", "runtime_version": actual_version,
                      "copy_claims_version": "0.0.0", "copy_file_hash_updated": True}],
            "rejection": failure, "fits_executed": 0,
            "interpretation": "A hash-consistent copy can still violate the exact-version loading contract; never bypass it by editing real metadata"}


def _frozen_predictions(root):
    reused = "predictions" in _state(root)
    if reused:
        output = _path(root, "predictions")
    else:
        output = predict_panel(_path(root, "final_models"), _path(root, "panel"), root / "predictions")
        _remember(root, predictions=output)
    manifest = verify_predictions(output)
    panel = _source_panel(root)
    predictions = pd.read_csv(output / "predictions.csv",
                              converters={"prediction": lambda value: float(value or "nan")})
    policies = json.loads((output / "policies.json").read_text(encoding="utf-8"))
    summaries = []
    for spec in (*SPECIFICATIONS, "B0", "B1"):
        frame = predictions.loc[predictions.specification.eq(spec)]
        assert frame.row_id.tolist() == panel.row_id.tolist()
        finite = np.isfinite(frame.prediction.to_numpy())
        missing = ~panel.label_available.to_numpy()
        summaries.append({"specification": spec, "rows": len(frame),
                          "finite_predictions": finite.sum(), "ineligible_rows": (~frame.eligible).sum(),
                          "unlabeled_rows_with_prediction": (finite & missing).sum(),
                          "identical_row_order": True})
    demonstration = predictions.loc[predictions.row_id.isin([
        "SYN000|2020-01-03", "SYN049|2022-01-07"])].copy()
    demonstration["label_available"] = demonstration.row_id.map(panel.set_index("row_id").label_available)
    assert manifest["models_fitted"] is False and manifest["metrics_computed"] is False
    return {"rows": summaries, "sample": demonstration.to_dict("records"),
            "policies": [{"specification": spec, **policy} for spec, policy in policies.items()],
            "panel_rows": manifest["panel_rows"], "prediction_rows": manifest["prediction_rows"],
            "models_fitted": manifest["models_fitted"], "metrics_computed": manifest["metrics_computed"],
            "reused": reused, "fits_executed": 0,
            "artifact_path": output.relative_to(root.parent).as_posix(),
            "interpretation": "Frozen inference on the complete synthetic source panel, including training rows; no independent performance evaluation"}


def _provenance(root):
    final = _path(root, "final_models")
    manifest = verify_final_models(final)
    artifacts = {name: _path(root, name) for name in ("panel", "folds", "validation", "final_models", "predictions")}
    if (root / "prediction_probe").is_dir():
        artifacts["prediction_probe"] = root / "prediction_probe"
    rows = []
    for kind, path in artifacts.items():
        files = [item for item in path.rglob("*") if item.is_file()]
        rows.append({"kind": kind, "artifact": path.relative_to(root.parent).as_posix(),
                     "files": len(files), "bytes": sum(item.stat().st_size for item in files),
                     "manifest_sha256": sha256_file(path / "manifest.json")})
    return {"rows": rows, "artifact_paths": [path.relative_to(root.parent).as_posix() for path in artifacts.values()],
            "models_fitted": manifest["models_fitted"], "holdout_accessed": manifest["holdout_accessed"],
            "fits_executed": 0,
            "interpretation": "Export includes this synthetic session's actual artifacts and provenance, not a final-test authorization or a market result"}


def run_step(step, *, work_dir):
    """Execute one fixed lesson; dependent steps require the earlier saved artifacts."""
    if step not in STEPS:
        raise ValueError("Unknown stage4 lesson step")
    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    data = globals()["_" + step](root)
    return _clean({"stage": "stage4", "step": step, "synthetic": True,
                   "holdout_accessed": False, **data})
