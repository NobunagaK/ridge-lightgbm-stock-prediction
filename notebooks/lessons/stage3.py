"""Independent synthetic model lessons; no market input or full search is read/run."""

from collections import Counter
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from stockrank.features import FEATURE_GROUPS
from stockrank.metrics import evaluate_predictions
from stockrank.models import candidate_grid, fit_model
from stockrank.preprocessing import FoldPreprocessor
from stockrank.validation import select_candidate, validation_plan


def _ridge_reference(x, y, lam):
    """Small algebraic reference, deliberately independent of the official wrapper."""
    xc, yc = x - x.mean(axis=0), y - y.mean()
    beta = np.linalg.solve(xc.T @ xc + len(x) * lam * np.eye(x.shape[1]), xc.T @ yc)
    return beta, float(y.mean() - x.mean(axis=0) @ beta)


def _ridge_solution():
    x = np.array([[1., 0.], [0., 1.], [2., 1.], [1., 3.], [-1., 2.]])
    y = np.array([2., 1., -1., 3., 0.])
    lam = .1
    beta, intercept = _ridge_reference(x, y, lam)
    official = Ridge(alpha=len(x) * lam, fit_intercept=True, solver="svd").fit(x, y)
    reference = intercept + x @ beta
    np.testing.assert_allclose(reference, official.predict(x), atol=1e-12, rtol=1e-12)
    xc, yc = x - x.mean(axis=0), y - y.mean()
    return {
        "lambda_normalized": lam, "n_train": len(x), "alpha": official.alpha,
        "x_mean": x.mean(axis=0), "y_mean": y.mean(),
        "normal_matrix": xc.T @ xc + len(x) * lam * np.eye(2),
        "normal_rhs": xc.T @ yc, "beta": beta, "intercept": intercept,
        "official_beta": official.coef_, "official_intercept": official.intercept_,
        "max_prediction_difference": np.max(np.abs(reference - official.predict(x))),
        "rows": [{"row": i, "x1": a, "x2": b, "y": target,
                  "reference": ref, "official": pred}
                 for i, ((a, b), target, ref, pred) in
                 enumerate(zip(x, y, reference, official.predict(x)), 1)],
    }


def _ridge_scale():
    x, y, lam = np.array([[-10.], [10.]]), np.array([-1., 1.]), 1.
    scaler = StandardScaler().fit(x)
    raw = Ridge(alpha=2 * lam, solver="svd").fit(x, y)
    standard = Ridge(alpha=2 * lam, solver="svd").fit(scaler.transform(x), y)
    larger = 100 * x
    larger_scaler = StandardScaler().fit(larger)
    larger_raw = Ridge(alpha=2 * lam, solver="svd").fit(larger, y)
    larger_standard = Ridge(alpha=2 * lam, solver="svd").fit(larger_scaler.transform(larger), y)
    np.testing.assert_allclose(raw.coef_, [10 / 101], atol=1e-12)
    np.testing.assert_allclose(standard.coef_, [.5], atol=1e-12)
    np.testing.assert_allclose(standard.predict(scaler.transform(x)),
                               larger_standard.predict(larger_scaler.transform(larger)), atol=1e-12)
    return {
        "x": x.ravel(), "y": y, "training_scale": scaler.scale_, "alpha": 2.,
        "rows": [
            {"method": "raw", "original_coordinate_beta": raw.coef_[0],
             "prediction_minus": raw.predict(x)[0], "prediction_plus": raw.predict(x)[1]},
            {"method": "standardized", "original_coordinate_beta": standard.coef_[0] / scaler.scale_[0],
             "prediction_minus": standard.predict(scaler.transform(x))[0],
             "prediction_plus": standard.predict(scaler.transform(x))[1]},
            {"method": "raw after x*100", "original_coordinate_beta": larger_raw.coef_[0],
             "prediction_minus": larger_raw.predict(larger)[0], "prediction_plus": larger_raw.predict(larger)[1]},
            {"method": "standardized after x*100",
             "original_coordinate_beta": larger_standard.coef_[0] / larger_scaler.scale_[0],
             "prediction_minus": larger_standard.predict(larger_scaler.transform(larger))[0],
             "prediction_plus": larger_standard.predict(larger_scaler.transform(larger))[1]},
        ],
    }


def _ridge_geometry():
    u, v = np.array([-2., -1., 0., 1., 2.]), np.array([1., -2., 2., -2., 1.])
    x, y, lam = np.column_stack([u, u + .02 * v]), 1 + u + .1 * v, .1
    xc, yc = x - x.mean(axis=0), y - y.mean()
    left, singular, right = np.linalg.svd(xc, full_matrices=False)
    alpha = len(x) * lam
    shrink = singular**2 / (singular**2 + alpha)
    beta_svd = right.T @ ((singular / (singular**2 + alpha)) * (left.T @ yc))
    beta, intercept = _ridge_reference(x, y, lam)
    np.testing.assert_allclose(beta_svd, beta, atol=1e-12)
    ols = np.linalg.lstsq(xc, yc, rcond=None)[0]
    changed = y + .001 * v
    changed_ols = np.linalg.lstsq(xc, changed - changed.mean(), rcond=None)[0]
    changed_ridge, _ = _ridge_reference(x, changed, lam)
    return {
        "x": x, "y": y, "intercept": intercept, "alpha": alpha,
        "ols_beta": ols, "ridge_beta": beta,
        "max_svd_difference": np.max(np.abs(beta_svd - beta)),
        "rows": [{"direction": i + 1, "singular_value": d, "eigenvalue": d**2,
                  "fitted_value_shrinkage": amount, "coefficient_factor": d / (d**2 + alpha)}
                 for i, (d, amount) in enumerate(zip(singular, shrink))],
        "perturbation": [
            {"model": "OLS", "beta1": ols[0], "beta2": ols[1],
             "changed_beta1": changed_ols[0], "changed_beta2": changed_ols[1],
             "coefficient_change_norm": np.linalg.norm(changed_ols - ols)},
            {"model": "Ridge", "beta1": beta[0], "beta2": beta[1],
             "changed_beta1": changed_ridge[0], "changed_beta2": changed_ridge[1],
             "coefficient_change_norm": np.linalg.norm(changed_ridge - beta)},
        ],
    }


def _ridge_path():
    rng = np.random.default_rng(20261123)
    raw = rng.normal(size=(112, 8))
    raw[:, 1] = raw[:, 0] + .08 * rng.normal(size=len(raw))
    y = .3 + .7 * raw[:, 0] - .4 * raw[:, 3] + .65 * rng.normal(size=len(raw))
    train, valid = raw[:32], raw[32:]
    scaler = StandardScaler().fit(train)
    train, valid = scaler.transform(train), scaler.transform(valid)
    lambdas = np.logspace(-5, 2, 35)
    coefficients, rows = [], []
    for lam in lambdas:
        beta, intercept = _ridge_reference(train, y[:32], lam)
        coefficients.append(beta)
        rows.append({"lambda_normalized": lam, "alpha": 32 * lam,
                     "train_mse": np.mean((y[:32] - intercept - train @ beta)**2),
                     "validation_mse": np.mean((y[32:] - intercept - valid @ beta)**2),
                     "coefficient_norm": np.linalg.norm(beta)})
    best = min(rows, key=lambda row: row["validation_mse"])
    return {
        "seed": 20261123, "n_train": 32, "n_validation": 80, "n_features": 8,
        "lambdas": lambdas, "coefficients": coefficients, "rows": rows,
        "illustration_minimum": best, "protocol_grid_used": False,
        "preprocessing": "training-only standardization; clipping omitted to isolate this mechanism",
        "interpretation": "One synthetic realization; neither a measured bias-variance decomposition nor a research winner",
    }


def _stump_candidates(x, y):
    """Exhaustive one-dimensional squared-error split reference, not LightGBM."""
    parent_sse = float(np.sum((y - y.mean())**2))
    thresholds = (np.unique(x)[:-1] + np.unique(x)[1:]) / 2
    rows = []
    for threshold in thresholds:
        left, right = y[x <= threshold], y[x > threshold]
        left_sse, right_sse = np.sum((left - left.mean())**2), np.sum((right - right.mean())**2)
        rows.append({"threshold": threshold, "left_count": len(left), "right_count": len(right),
                     "left_mean": left.mean(), "right_mean": right.mean(),
                     "left_sse": left_sse, "right_sse": right_sse,
                     "total_sse": left_sse + right_sse,
                     "gain": parent_sse - left_sse - right_sse})
    winner = min(rows, key=lambda row: (row["total_sse"], row["threshold"]))
    return rows, winner, parent_sse


def _stump_split():
    x, y = np.arange(1., 7.), np.array([1., 1., 2., 4., 4., 5.])
    rows, winner, parent_sse = _stump_candidates(x, y)
    assert winner["threshold"] == 3.5
    np.testing.assert_allclose(winner["total_sse"], 4 / 3, atol=1e-12)
    return {"x": x, "y": y, "parent_mean": y.mean(), "parent_sse": parent_sse,
            "rows": rows, "winner": winner,
            "predictions": np.where(x <= winner["threshold"], winner["left_mean"], winner["right_mean"])}


def _boosting_step():
    x, y = np.arange(1., 7.), np.array([1., 1., 2., 4., 4., 5.])
    initial = np.full(len(y), y.mean())
    residual = y - initial
    _, winner, _ = _stump_candidates(x, residual)
    increment = np.where(x <= winner["threshold"], winner["left_mean"], winner["right_mean"])
    eta = .2
    updated = initial + eta * increment
    np.testing.assert_allclose(increment, [-1.5] * 3 + [1.5] * 3, atol=1e-12)
    rates = [{"learning_rate": rate, "mse": np.mean((y - initial - rate * increment)**2)}
             for rate in (0., .2, 1., 2., 2.5)]
    leaves = []
    for name, selected in (("left", x <= winner["threshold"]), ("right", x > winner["threshold"])):
        gradient_sum, hessian_sum = np.sum(initial[selected] - y[selected]), int(selected.sum())
        leaves.append({"leaf": name, "gradient_sum": gradient_sum, "hessian_sum": hessian_sum,
                       "weight_lambda0": -gradient_sum / hessian_sum,
                       "weight_lambda1": -gradient_sum / (hessian_sum + 1.)})
    return {
        "x": x, "y": y, "initial": initial, "increment": increment,
        "updated": updated, "learning_rate": eta, "threshold": winner["threshold"],
        "initial_mse": np.mean((y - initial)**2), "updated_mse": np.mean((y - updated)**2),
        "rows": [{"x": a, "y": target, "f0": old, "gradient": old - target,
                  "negative_gradient": target - old, "h1": correction, "f1": new}
                 for a, target, old, correction, new in zip(x, y, initial, increment, updated)],
        "rate_sensitivity": rates, "leaf_statistics": leaves,
        "loss_convention": "one-half squared loss for gradient/Hessian; reported error is MSE",
    }


def _official_candidates():
    rng = np.random.default_rng(20260303)
    names = FEATURE_GROUPS["F1"]
    values = rng.normal(size=(320, len(names)))
    labels = .01 * (1.3 * values[:, 0] - .6 * values[:, 1]
                    + .8 * (values[:, 2] > 0) + .15 * rng.normal(size=len(values)))
    features = pd.DataFrame(values, columns=names)
    train, valid = features.iloc[:240].copy(), features.iloc[240:].copy()
    y = pd.Series(labels[:240], index=train.index, name="label")
    preprocessing = FoldPreprocessor.fit(train, names)
    predictions, reports, caught, weekly = {}, [], None, []
    # Two assigned synthetic cross-sections demonstrate the weekly API, not a time study.
    evaluation_rows = pd.DataFrame({
        "row_id": [f"SYNTHETIC-V{i:03}" for i in range(len(valid))],
        "signal_session": np.repeat(pd.to_datetime(["2020-01-03", "2020-01-10"]), 40),
        "eligible": True, "ranking_eligible": True, "label": labels[240:],
    })
    for model, index in (("ridge", 5), ("lightgbm", 0)):
        candidate = candidate_grid(model)[index]
        fitted = fit_model(model, candidate["parameters"], preprocessing.transform(train, model=model), y)
        x_valid = preprocessing.transform(valid, model=model)
        predictions[model] = fitted.predict(x_valid)
        evaluated = evaluate_predictions(evaluation_rows, predictions[model])
        evaluated["signal_session"] = evaluated["signal_session"].dt.strftime("%Y-%m-%d")
        weekly.extend({"model": model, **row} for row in evaluated.to_dict("records"))
        reports.append({"model": model, "candidate_id": candidate["candidate_id"],
                        "train_rows": fitted.n_train, "validation_rows": len(valid),
                        "illustration_mse": np.mean((predictions[model] - labels[240:])**2),
                        "library_version": fitted.library_version,
                        "parameters": candidate["parameters"], "effective_params": fitted.effective_params})
        if model == "ridge":
            try:
                fitted.predict(x_valid[list(reversed(names))])
            except ValueError as exc:
                caught = str(exc)
    assert caught is not None
    return {
        "feature_names": names, "n_fits_executed": 2, "n_fits_per_model": 1,
        "preprocessor": preprocessing.to_dict(), "reports": reports, "weekly_metrics": weekly,
        "wrong_feature_order_error": caught,
        "rows": [{"row": i + 240, "target": target, "ridge": r, "lightgbm": l}
                 for i, (target, r, l) in enumerate(zip(labels[240:], predictions["ridge"], predictions["lightgbm"]))],
        "interpretation": "Artificial feature matrix under F1 names, not an OHLCV-derived stock panel; MSE is an interface illustration",
    }


def _validation_budget():
    plan = validation_plan()
    counts = Counter((trial["model"], trial["feature_group"]) for trial in plan)
    candidates = {(trial["model"], trial["feature_group"], trial["candidate_id"]) for trial in plan}
    return {
        "model_count": 2, "feature_group_count": 3, "candidates_per_specification": 8,
        "fold_count": 4, "candidate_count": len(candidates), "planned_fits": len(plan),
        "executed_fits": 0, "final_refits_included": False,
        "rows": [{"specification": ("R" if model == "ridge" else "L") + group[1:],
                  "model": model, "feature_group": group, "features": len(FEATURE_GROUPS[group]),
                  "candidates": 8, "folds": 4, "planned_fits": count}
                 for (model, group), count in counts.items()],
        "sample_tasks": [{"trial_id": t["trial_id"], "candidate_id": t["candidate_id"],
                          "validation_year": t["validation_year"]} for t in plan[:8]],
        "task_ids": [t["trial_id"] for t in plan],
    }


def _selection_rules():
    grid = candidate_grid("ridge")
    fixture = [
        (3, "valid", .1000000, "four completed folds"),
        (4, "valid", .0999994, "within 1e-6 of global best"),
        (5, "valid", .0999988, "close to previous candidate, outside global-best tolerance"),
        (6, "invalid", None, "one failed fold; partial mean is not selectable"),
        (7, "invalid", None, "constant prediction in a common evaluable week"),
    ]
    candidates = [{**grid[index], "status": status, "mean_rank_ic": score, "reason": reason}
                  for index, status, score, reason in fixture]
    winner = select_candidate("ridge", candidates)
    assert winner["candidate_id"] == grid[4]["candidate_id"]
    best = max(c["mean_rank_ic"] for c in candidates if c["status"] == "valid")
    light_candidates = [{**c, "status": "valid", "mean_rank_ic": .2} for c in candidate_grid("lightgbm")]
    light_winner = select_candidate("lightgbm", light_candidates)
    week = pd.DataFrame({
        "row_id": [f"SYN-{i:02d}|2020-01-03" for i in range(40)],
        "signal_session": pd.Timestamp("2020-01-03"), "eligible": True,
        "ranking_eligible": True, "label": np.arange(40, dtype=float) / 1000,
    })
    evaluated = evaluate_predictions(week, np.zeros(40)).iloc[0]
    fold_status = []
    for candidate in candidates:
        for year in (2020, 2021, 2022, 2023):
            failed = candidate["candidate_id"] == grid[6]["candidate_id"] and year == 2021
            constant = candidate["candidate_id"] == grid[7]["candidate_id"] and year == 2022
            fold_status.append({"candidate_id": candidate["candidate_id"], "validation_year": year,
                                "task_status": "failed" if failed else "completed",
                                "display_status": "failed" if failed else "constant_prediction" if constant else "ok"})
    return {
        "rows": [{"candidate_id": c["candidate_id"], "lambda_normalized": c["parameters"]["lambda_normalized"],
                  "status": c["status"], "mean_rank_ic": c["mean_rank_ic"], "reason": c["reason"],
                  "gap_from_global_best": best - c["mean_rank_ic"] if c["status"] == "valid" else None,
                  "selected": c["candidate_id"] == winner["candidate_id"]} for c in candidates],
        "winner": winner["candidate_id"], "fold_status": fold_status,
        "all_invalid_winner": select_candidate("ridge", candidates[-2:]),
        "lightgbm_tie_winner": light_winner,
        "constant_week": {"eligible_count": int(evaluated.eligible_count), "rank_status": evaluated.rank_status,
                          "rank_ic": None, "mse": evaluated.mse,
                          "candidate_must_be_invalid": bool(evaluated.common_rank_eligible and evaluated.prediction_constant)},
        "unequal_fold_example": [{"fold": i + 1, "valid_weeks": count, "mean_ic": mean}
                                 for i, (count, mean) in enumerate(zip((1, 3, 1, 3), (.5, 0., .5, 0.)))],
        "equal_week_mean": .125, "incorrect_equal_fold_mean": .25,
        "status_source": "Artificial candidate summaries, not results of running the 192-fit search",
    }


_STEPS = {
    "ridge_solution": _ridge_solution, "ridge_scale": _ridge_scale,
    "ridge_geometry": _ridge_geometry, "ridge_path": _ridge_path,
    "stump_split": _stump_split, "boosting_step": _boosting_step,
    "official_candidates": _official_candidates, "validation_budget": _validation_budget,
    "selection_rules": _selection_rules,
}
STEPS = tuple(_STEPS)


def _json_values(value):
    if isinstance(value, dict):
        return {str(key): _json_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_values(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def run_step(step: str) -> dict:
    """Compute one repeatable synthetic lesson, with JSON-safe evidence and no files."""
    if step not in _STEPS:
        raise ValueError(f"Unknown stage3 step: {step!r}; choose from {tuple(_STEPS)}")
    result = _json_values({"stage": "stage3", "step": step, "synthetic": True,
                           "full_search_executed": False, "holdout_accessed": False,
                           **_STEPS[step]()})
    json.dumps(result, allow_nan=False)
    return result
