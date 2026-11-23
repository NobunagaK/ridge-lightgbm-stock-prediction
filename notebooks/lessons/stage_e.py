"""E's eighteen offline lessons: mechanism references and actual small five-group runs.

Every trained curve is explicitly teaching-only. Research plans may be displayed,
but neither a shortened curve nor an invented result is a formal selection.
"""

from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import rankdata, spearmanr

from stockrank.calendar import weekly_windows
from stockrank.data import sha256_file
from stockrank.features import FEATURES
from stockrank.metrics import evaluate_predictions
from stockrank.models import fit_model
from stockrank.splits import validate_panel, load_panel
from stockrank.posttraining.controls import pairwise_loss_gradient
from stockrank.posttraining.initialization import (
    Reference, fit_reference, fit_supervised_control, transformed_panel,
)
from stockrank.posttraining.optimizers import Adam, clip_gradient
from stockrank.posttraining.persistence import save_policy, load_policy, verify_policy
from stockrank.posttraining.policy import (
    LinearPolicy, gaussian_log_prob, gaussian_score_gradient, kl_value_gradient,
)
from stockrank.posttraining.policy_gradient import pg_gradient
from stockrank.posttraining.protocol import posttraining_plan
from stockrank.posttraining.rewards import Week, rank_ic, weeks_from_panel
from stockrank.posttraining.splits import split_posttraining
from stockrank.posttraining.spsa import spsa_gradient
from stockrank.posttraining.trainer import CurveConfig, load_checkpoint, read_curve_state, run_curve

STEPS = (
    "problem", "two_clocks", "partitions", "eligibility", "initialization",
    "normalization", "gaussian_ranks", "kl_gradient", "spsa_mechanism", "pg_loo",
    "adam_pairwise", "five_groups", "scale_trap", "registered_search", "ablations",
    "restoration", "statistical_contract", "resources",
)
SEED = 548708
GROUPS = ("C-FROZEN", "C-SUP", "C-RANK", "E-PG", "E-SPSA")


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(v) for v in value]
    if value is None or value is pd.NaT or value is pd.NA:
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


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(_clean(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _failure(call):
    try:
        call()
    except (ValueError, RuntimeError) as exc:
        return {"type": type(exc).__name__, "message": str(exc)}
    raise AssertionError("The invalid teaching input was unexpectedly accepted")


def _state(root):
    return _read(root / "state.json") if (root / "state.json").exists() else {"purpose": "teaching", "synthetic": True}


def _remember(root, **values):
    current = _state(root)
    current.update(values)
    _write(root / "state.json", current)


def _require(root, field, step):
    if field not in _state(root):
        raise ValueError("Run the earlier lesson step first: " + step)


def _panel(root):
    _require(root, "panel_sha256", "partitions")
    path = root / "input/panel.csv"
    if sha256_file(path) != _state(root)["panel_sha256"]:
        raise ValueError("Synthetic teaching input SHA-256 changed")
    return load_panel(path)


def _reference(root, control=False):
    path = root / "references" / ("supervised.json" if control else "reference.json")
    _require(root, path.stem + "_sha256", "initialization")
    if sha256_file(path) != _state(root)[path.stem + "_sha256"]:
        raise ValueError("Frozen teaching reference SHA-256 changed")
    return Reference.from_dict(_read(path))


def _toy_policy():
    return LinearPolicy(theta=np.array([.10, -.20]), theta0=np.array([.05, -.10]), b0=.01, d0=.5, sigma=.30)


def _toy_week():
    return Week("SYNTHETIC-mechanism", np.array([[1., -.5], [-1., 1.], [.5, .25]]), np.array([.2, -.3, .1]))


def _finite_difference(function, theta, epsilon=1e-6):
    result = np.zeros_like(theta, dtype=float)
    for j in range(len(theta)):
        displacement = np.zeros_like(theta, dtype=float)
        displacement[j] = epsilon
        result[j] = (function(theta + displacement) - function(theta - displacement)) / (2 * epsilon)
    return result


def _problem(root):
    plan = posttraining_plan()
    return {"rows": [
        {"group": "C-FROZEN", "data": "A", "objective": "supervised Ridge, then freeze", "updates": "none on B"},
        {"group": "C-SUP", "data": "full mature A+B", "objective": "supervised Ridge", "updates": "coefficients + intercept"},
        {"group": "C-RANK", "data": "A initialization then B", "objective": "pairwise logistic + KL", "updates": "15 coefficients"},
        {"group": "E-PG", "data": "A initialization then B", "objective": "Gaussian expected Rank IC - KL", "updates": "15 coefficients, PG + LOO"},
        {"group": "E-SPSA", "data": "A initialization then B", "objective": "same random ranking objective", "updates": "15 coefficients, SPSA"},
    ], "planned_curves": plan["curve_count"], "planned_nodes": plan["validation_nodes"],
        "executed_curves": 0, "sigma": plan["sigma"], "formal_reward_limit": plan["training_reward_call_limit"],
        "interpretation": "Plan inspection only. This notebook's later limited curves are teaching, not research winners."}


def _two_clocks(root):
    window = weekly_windows("2020-08-28", "2020-09-22")
    row = window.loc[window.signal_session.eq(pd.Timestamp("2020-09-04"))].iloc[0]
    events = [
        {"clock": "market", "event": name, "time": row[column]}
        for name, column in (("signal known", "signal_time"), ("entry", "entry_time"), ("label matures at exit", "exit_time"))
    ]
    next_signal = window.loc[window.signal_session.eq(pd.Timestamp("2020-09-11")), "signal_time"].iloc[0]
    assert next_signal < row.exit_time
    return {"rows": events, "next_signal": next_signal,
            "optimization": [{"iteration": n, "reused_market_week": "SYNTHETIC 2020-09-04",
                              "new_market_observations": 0} for n in range(4)],
            "interpretation": "Reusing B in optimizer iterations does not create independent market observations."}


def _make_panel():
    calendar = weekly_windows("2015-01-01", "2024-01-01")
    normal = calendar.loc[calendar.entry_session.dt.year.between(2016, 2023)]
    normal = normal.groupby(normal.entry_session.dt.year).head(8)
    boundaries = calendar.loc[calendar.signal_session.isin(pd.to_datetime([
        "2015-12-24", "2017-12-22", "2019-12-27", "2023-12-22"]))]
    calendar = pd.concat([normal, boundaries]).drop_duplicates("signal_session").sort_values("signal_session")
    rng, pieces = np.random.default_rng(SEED), []
    for item in calendar.to_dict("records"):
        frame = pd.DataFrame({key: [value] * 50 for key, value in item.items()})
        frame["ticker"] = [f"SYN{i:03}" for i in range(50)]
        for name in FEATURES:
            frame[name] = rng.normal(size=50)
        # Deliberate relationship change is disclosed, never inferred from real dates.
        weight = .002 if item["entry_session"].year < 2018 else .007
        frame["label"] = .01 * frame.ret_1 + weight * frame.ret_5 + .001 * rng.normal(size=50)
        frame["quote_valid"] = frame["history_61_valid"] = frame["eligible"] = True
        frame["feature_time_max"] = frame.signal_time
        frame["label_maturity_time"] = frame.exit_time
        frame["label_reason"] = ""
        pieces.append(frame)
    panel = pd.concat(pieces, ignore_index=True)
    late = panel.exit_session.ge(pd.Timestamp("2024-01-01"))
    missing = panel.signal_session.eq(pd.Timestamp("2020-01-03")) & panel.ticker.eq("SYN000")
    panel.loc[late | missing, "label"] = np.nan
    panel.loc[late, "label_reason"] = "exit_outside_development"
    panel.loc[missing, "label_reason"] = "synthetic_missing_label"
    panel["label_available"] = panel.label.notna()
    panel["label_available_time"] = panel.exit_time.where(panel.label_available)
    panel["supervised_eligible"] = panel.eligible & panel.label_available
    panel["eligible_count"], panel["ranking_eligible"] = 50, True
    return validate_panel(panel)


def _partitions(root):
    reused = "panel_sha256" in _state(root)
    if reused:
        panel = _panel(root)
    else:
        panel = _make_panel()
        path = root / "input/panel.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        panel.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
        _remember(root, panel_sha256=sha256_file(path))
    rows, examples = [], []
    for year in (2020, 2021, 2022, 2023, None):
        split = split_posttraining(panel, year)
        rows.append({"validation_year": year, "A_rows": len(split.a), "B_rows": len(split.b),
                     "V_rows": len(split.validation), "C_SUP_rows": len(split.c_sup), **split.metadata})
        if year == 2020:
            examples = split.membership.loc[split.membership.row_id.isin([
                "SYN000|2017-12-22", "SYN000|2019-12-27", "SYN000|2020-01-03"])].to_dict("records")
    return {"rows": rows, "boundary_examples": examples, "source_rows": len(panel),
            "source_weeks": panel.signal_session.nunique(), "reused": reused,
            "interpretation": "Directly invented F3 values, not OHLCV-derived market features. Final split reads no test labels."}


def _eligibility(root):
    panel = _panel(root)
    base = panel.loc[panel.signal_session.eq(pd.Timestamp("2018-01-05"))].copy()
    if base.empty:
        base = panel.groupby("signal_session", sort=True).get_group(panel.signal_session.iloc[0]).copy()
    cases, descriptions = [], []
    for name in ("50 signals, 2 known outcomes", "39 signals, 39 outcomes", "50 signals, constant target"):
        rows = base.copy()
        if name.startswith("50 signals, 2"):
            rows.loc[rows.index[2:], "label"] = np.nan
        elif name.startswith("39"):
            rows.loc[rows.index[39:], "eligible"] = False
            rows.loc[rows.index[39:], "history_61_valid"] = False
            rows.loc[rows.index[39:], list(FEATURES)] = np.nan
        else:
            rows["label"] = .01
        rows["label_available"] = rows.label.notna()
        rows["label_available_time"] = rows.exit_time.where(rows.label_available)
        rows["supervised_eligible"] = rows.eligible & rows.label_available
        rows["eligible_count"] = int(rows.eligible.sum())
        rows["ranking_eligible"] = rows.eligible_count.ge(40)
        weeks = weeks_from_panel(rows, rows[list(FEATURES)])
        active = len(weeks[0].y) if weeks else 0
        cases.append({"case": name, "N_signal": int(rows.eligible.sum()),
                      "finite_eligible_labels": int((rows.eligible & rows.label.notna()).sum()),
                      "usable_weeks": len(weeks), "N_active": active})
        descriptions.extend({"case": name, "row_id": r.row_id, "eligible": r.eligible,
                             "label_available": r.label_available} for r in rows.head(3).itertuples())
    assert [r["usable_weeks"] for r in cases] == [1, 0, 0]
    assert cases[0]["N_active"] == 2
    return {"rows": cases, "sample": descriptions,
            "interpretation": "40 applies to signal eligibility, not to the remaining labeled reward subset."}


def _initialization(root):
    split = split_posttraining(_panel(root), 2020)
    fitted_now = []
    if "reference_sha256" in _state(root):
        reference = _reference(root)
    else:
        reference = fit_reference(split)
        _write(root / "references/reference.json", reference.to_dict())
        _remember(root, reference_sha256=sha256_file(root / "references/reference.json"))
        fitted_now.append("A reference")
    if "supervised_sha256" in _state(root):
        supervised = _reference(root, True)
    else:
        supervised = fit_supervised_control(split, reference)
        _write(root / "references/supervised.json", supervised.to_dict())
        _remember(root, supervised_sha256=sha256_file(root / "references/supervised.json"))
        fitted_now.append("C-SUP")
    _remember(root, references_ready=True)
    return {"rows": [{"group": group, **ref.metadata} for group, ref in
                     (("A reference", reference), ("C-SUP", supervised))],
            "reference_selection": reference.selection, "supervised_selection": supervised.selection,
            "reused": not fitted_now, "fitted_groups_this_call": fitted_now,
            "interpretation": "Actual eight-lambda internal selections and refits on synthetic inputs; each completed reference is retained independently. No formal E selection has run."}


def _normalization(root):
    ref = _reference(root)
    split = split_posttraining(_panel(root), 2020)
    transformed = transformed_panel(split.a, ref.preprocessor)
    weeks = weeks_from_panel(split.a, transformed)
    variances = [np.var(ref.policy.predict_returns(week.x), ddof=0) for week in weeks]
    reference_d0 = np.sqrt(np.mean(variances))
    np.testing.assert_allclose(reference_d0, ref.policy.d0, rtol=1e-10, atol=1e-12)
    eligible = split.a.eligible & np.isfinite(split.a.label)
    fitted = fit_model("ridge", ref.selection["selected"]["parameters"],
                       transformed.loc[eligible], split.a.loc[eligible, "label"])
    expected = fitted.predict(transformed.loc[eligible])
    actual = ref.policy.predict_returns(transformed.loc[eligible].to_numpy())
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-8)
    # Two toy cross-sections distinguish mean variance from mean standard deviation.
    toy = [np.array([-1., 1.]), np.array([-3., 3.])]
    return {"rows": [{"week": week.key, "N_active": len(week.y), "variance_ddof0": variance}
                     for week, variance in zip(weeks, variances)],
            "d0": ref.policy.d0, "d0_recomputed": reference_d0,
            "toy_variances": [1., 9.], "toy_rms_scale": np.sqrt(5.), "wrong_mean_sd": 2.,
            "max_transfer_error": np.max(np.abs(actual - expected)),
            "degenerate_scale_failure": _failure(lambda: LinearPolicy(
                ref.policy.theta, ref.policy.theta0, ref.policy.b0, 1e-8, ref.policy.sigma)),
            "predictions": [{"official": old, "transferred": new} for old, new in zip(expected[:20], actual[:20])],
            "extra_reference_fits": 1,
            "interpretation": "One additional official Ridge fit independently checks transfer; it is a teaching check, not part of the registered research budget."}


def _gaussian_ranks(root):
    policy, week = _toy_policy(), _toy_week()
    actions = policy.scores(week.x) + policy.sigma * np.random.default_rng(801).normal(size=(8, len(week.y)))
    reward = rank_ic(actions, week.y)
    expected = np.array([spearmanr(a, week.y).statistic for a in actions])
    np.testing.assert_allclose(reward, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(rank_ic(np.array([2., 1., 3.]), np.array([1., 2., 3.])), .5,
                               atol=1e-12, rtol=1e-12)
    ties = np.array([1., 1., 3.])
    np.testing.assert_array_equal(rankdata(ties, method="average"), [1.5, 1.5, 3.])
    return {"rows": [{"action": index, "scores": values, "average_ranks": rankdata(values), "Rank_IC": r}
                     for index, (values, r) in enumerate(zip(actions, reward))],
            "mean_scores": policy.scores(week.x), "targets": week.y,
            "tie_ranks": rankdata(ties), "constant_failure": _failure(lambda: rank_ic(np.ones(3), week.y)),
            "interpretation": "Independent stock action noise is exploration, not independence of market returns or a confidence interval."}


def _kl_gradient(root):
    policy, week = _toy_policy(), _toy_week()
    value, gradient = kl_value_gradient(policy, week.x)
    finite = _finite_difference(lambda theta: kl_value_gradient(policy.with_theta(theta), week.x)[0], policy.theta)
    np.testing.assert_allclose(gradient, finite, atol=1e-8, rtol=1e-6)
    doubled, doubled_gradient = kl_value_gradient(policy, np.repeat(week.x, 2, axis=0))
    np.testing.assert_allclose([value], [doubled], atol=1e-12)
    np.testing.assert_allclose(gradient, doubled_gradient, atol=1e-12)
    rows = []
    for scale in np.linspace(0., 2., 17):
        current = policy.theta0 + scale * (policy.theta - policy.theta0)
        rows.append({"displacement_multiplier": scale, "average_KL": kl_value_gradient(policy.with_theta(current), week.x)[0]})
    return {"rows": rows, "gradient": gradient, "finite_difference": finite,
            "average_kl": value, "duplicate_stock_kl": doubled,
            "handcheck_two_stock_kl": (.3**2 + (-.3)**2) / (2 * 2 * .3**2),
            "interpretation": "KL averages stocks; Gaussian joint score sums them. Their normalizations are deliberately different."}


def _spsa_mechanism(root):
    theta, target, c = np.array([.4, -.2]), np.array([1., 1.]), .05
    directions = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    objective = lambda point: -.5 * np.sum((point - target)**2)
    rows, estimates = [], []
    for direction in directions:
        plus, minus = objective(theta + c * direction) + .123, objective(theta - c * direction) + .123
        estimate = (plus - minus) / (2 * c * direction)
        estimates.append(estimate)
        rows.append({"direction": direction, "R_plus": plus, "R_minus": minus, "estimate": estimate})
    exact = target - theta
    averaged = np.mean(estimates, axis=0)
    np.testing.assert_allclose(averaged, exact, atol=1e-12)
    policy, week = _toy_policy(), _toy_week()
    actual, stats = spsa_gradient(policy, [week], np.random.default_rng(2), np.random.default_rng(3), iteration=0)
    assert stats["reward_calls"] == 2 * 4 * 1 * 8
    return {"rows": rows, "exact_quadratic_gradient": exact, "balanced_direction_mean": averaged,
            "actual_rank_gradient": actual, "actual_rank_stats": stats,
            "first_step_size_a_010": .10 / 10**.602, "first_perturbation": c,
            "interpretation": "Balanced directions are an independent two-dimensional reference, not the random research direction stream; no monotonic convergence claim."}


def _pg_loo(root):
    policy, week, samples, batches = _toy_policy(), _toy_week(), 8, 1024
    actions = policy.scores(week.x) + policy.sigma * np.random.default_rng(814).normal(size=(samples, len(week.y)))
    rewards = rank_ic(actions, week.y)
    loo = (rewards.sum() - rewards) / (samples - 1)
    advantage = rewards - loo
    score = gaussian_score_gradient(policy, week.x, actions)
    gradient = np.mean(advantage[:, None] * score, axis=0)
    finite = _finite_difference(lambda theta: np.mean(advantage * gaussian_log_prob(policy.with_theta(theta), week.x, actions)), policy.theta)
    np.testing.assert_allclose(gradient, finite, atol=1e-8, rtol=1e-6)
    # A complete K-action batch is one independent MC unit; its LOO terms are dependent.
    action_mc = policy.scores(week.x) + policy.sigma * np.random.default_rng(815).normal(size=(batches, samples, len(week.y)))
    rewards_mc = -np.mean((action_mc - week.y)**2, axis=-1)
    scores_mc = gaussian_score_gradient(policy, week.x, action_mc.reshape(-1, len(week.y))).reshape(batches, samples, -1)
    advantages_mc = rewards_mc - (rewards_mc.sum(axis=1, keepdims=True) - rewards_mc) / (samples - 1)
    batch_gradients = np.mean(advantages_mc[..., None] * scores_mc, axis=1)
    zero_gradients = np.mean(rewards_mc[..., None] * scores_mc, axis=1)
    analytic = -2 / len(week.y) * week.x.T @ (policy.scores(week.x) - week.y)
    mean, se = batch_gradients.mean(axis=0), batch_gradients.std(axis=0, ddof=1) / np.sqrt(batches)
    assert np.all(np.abs(mean - analytic) <= 5 * se + 1e-10)
    actual, stats = pg_gradient(policy, [week], np.random.default_rng(816))
    same_objective = [{"theta": value, "ridge_objective": (1 - value)**2 + value**2,
                       "expected_regularized_negative_mse": -(1 - value)**2 - value**2 - .30**2}
                      for value in np.linspace(0., 1., 9)]
    assert max(same_objective, key=lambda row: row["expected_regularized_negative_mse"])["theta"] == .5
    result = {"rows": [{"action": i, "reward": r, "LOO": b, "advantage": a, "joint_score": s}
                       for i, (r, b, a, s) in enumerate(zip(rewards, loo, advantage, score))],
              "fixed_action_gradient": gradient, "finite_difference": finite,
              "mc": [{"coordinate": i, "analytic": expected, "estimate": estimate, "standard_error": error,
                      "absolute_error": abs(estimate - expected), "acceptance": 5 * error + 1e-10}
                     for i, (expected, estimate, error) in enumerate(zip(analytic, mean, se))],
              "independent_batches": batches, "actions_per_batch": samples,
              "batch_gradient_examples": batch_gradients[:80],
              "loo_variance": batch_gradients.var(axis=0, ddof=1),
              "zero_baseline_variance": zero_gradients.var(axis=0, ddof=1),
              "actual_rank_gradient": actual, "actual_rank_stats": stats,
              "same_objective_counterexample": same_objective,
              "interpretation": "MC checks an independent negative-MSE mechanism, not the stock Rank-IC objective; compares unclipped reward-ascent gradients before Adam/KL."}
    _write(root / "mechanisms/pg_mc.json", result)
    return result


def _adam_pairwise(root):
    theta, raw = np.array([.2, -.1]), np.array([6., 8.])
    clipped = clip_gradient(raw)
    optimizer = Adam(dimension=2, learning_rate=.001)
    updated = optimizer.step(theta, raw)
    expected = theta - .001 * clipped / (np.abs(clipped) + 1e-8)
    np.testing.assert_allclose(updated, expected, atol=1e-14, rtol=1e-12)
    policy = _toy_policy()
    week = Week("SYNTHETIC-pairs", np.array([[1., 0.], [0., 1.], [-1., -1.]]), np.array([.1, .1, -.2]))
    loss, gradient, count = pairwise_loss_gradient(policy, [week])
    finite = _finite_difference(lambda value: pairwise_loss_gradient(policy.with_theta(value), [week])[0], policy.theta)
    np.testing.assert_allclose(gradient, finite, atol=1e-8, rtol=1e-6)
    assert count == 2
    return {"rows": [{"coordinate": i, "raw_gradient": r, "clipped_gradient": g,
                      "old_theta": old, "new_theta": new, "handcheck": hand}
                     for i, (r, g, old, new, hand) in enumerate(zip(raw, clipped, theta, updated, expected))],
            "adam_state": optimizer.to_dict(), "pair_loss": loss, "pair_count": count,
            "pair_gradient": gradient, "pair_finite_difference": finite,
            "pairs": [{"i": 0, "j": 1, "used": False, "reason": "equal targets"},
                      {"i": 0, "j": 2, "used": True}, {"i": 1, "j": 2, "used": True}],
            "interpretation": "Adam minimizes a supplied loss gradient; C-RANK is a smooth surrogate, not Spearman itself."}


def _curve_config(method, *, beta=.10, baseline="loo"):
    steps = 1 if method == "E-SPSA" else 8
    return CurveConfig(method=method, learning_rate=.10 if method == "E-SPSA" else .003,
                       beta_kl=beta, max_steps=steps, checkpoints=(1,) if steps == 1 else (2, 4, 8),
                       batch_size=8, samples=8, directions=4, baseline=baseline, purpose="teaching")


def _training_weeks(root, reference):
    split = split_posttraining(_panel(root), 2020)
    return weeks_from_panel(split.b, transformed_panel(split.b, reference.preprocessor)), split


def _curve(root, name, reference, config, *, resume=None, stop_after=None):
    weeks, _ = _training_weeks(root, reference)
    if resume is None:
        resume = any((root / "curves" / name / filename).is_file()
                     for filename in ("latest.json", "interruption.json"))
    return run_curve(reference.policy, weeks, config, 11, root / "curves" / name,
                     resume=resume, stop_after=stop_after)


def _curve_policy(root, name, result):
    checkpoint = root / "curves" / name / result["checkpoints"][-1]["path"]
    return LinearPolicy.from_dict(load_checkpoint(checkpoint)["policy"])


def _complete_curves(root, category, reference, specifications):
    """Retain each finished group; a rerun continues only unfinished checkpoints."""
    results = _state(root).get(category, {}).copy()
    costs = {key: 0 for key in ("training_steps", "training_reward_calls", "training_pair_evals", "diagnostic_calls")}
    reused = True
    for name, config in specifications:
        if name in results and results[name]["status"] == "completed":
            _curve_policy(root, name, results[name])
            continue
        directory = root / "curves" / name
        before = (read_curve_state(directory)["budget"] if any(
            (directory / filename).is_file() for filename in ("latest.json", "interruption.json")) else {})
        result = _curve(root, name, reference, config)
        results[name] = result
        # Persist before starting another group: completed work survives a later interruption.
        _remember(root, **{category: results})
        for key in costs:
            costs[key] += result["budget"][key] - before.get(key, 0)
        reused = reused and not any(costs.values())
        if result["status"] != "completed":
            raise ValueError(f"Teaching curve {name} is {result['status']}; its failure is retained, not retried with another seed")
    return results, reused, costs


def _require_five_groups(root):
    results = _state(root).get("five_groups", {})
    if any(results.get(name, {}).get("status") != "completed" for name in ("C-RANK", "E-PG", "E-SPSA")):
        raise ValueError("Finish or resume the earlier lesson step first: five_groups")


def _evaluation(policy, rows, preprocessor):
    transformed = transformed_panel(rows, preprocessor)
    scores, returns = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    mask = rows.eligible.to_numpy()
    scores[mask] = policy.scores(transformed.loc[rows.eligible].to_numpy())
    returns[mask] = policy.predict_returns(transformed.loc[rows.eligible].to_numpy())
    metrics = evaluate_predictions(rows, returns)
    return {"mean_rank_ic": metrics.rank_ic.mean(), "mean_weekly_mse": metrics.mse.mean(),
            "valid_rank_weeks": int(metrics.rank_ic.notna().sum()), "prediction_rows": len(rows),
            "finite_predictions": int(np.isfinite(scores).sum())}, metrics


def _five_groups(root):
    ref, sup = _reference(root), _reference(root, True)
    _, split = _training_weeks(root, ref)
    results, reused, costs = _complete_curves(root, "five_groups", ref,
        [(method, _curve_config(method)) for method in ("C-RANK", "E-PG", "E-SPSA")])
    policies = {"C-FROZEN": (ref.policy, ref.preprocessor), "C-SUP": (sup.policy, sup.preprocessor)}
    for method, result in results.items():
        if result["status"] != "completed":
            raise ValueError("A teaching curve failed; inspect it instead of inventing a winner")
        policies[method] = (_curve_policy(root, method, result), ref.preprocessor)
    # The control probes use the exact B weeks/noise of all registered node probes.
    from stockrank.posttraining.trainer import diagnose_policy
    control_probes = _state(root).get("fixed_b_control_probes", {}).copy()
    weeks, _ = _training_weeks(root, ref)
    for group in ("C-FROZEN", "C-SUP"):
        if group not in control_probes:
            control_probes[group] = diagnose_policy(policies[group][0], weeks, step=0)
            costs["diagnostic_calls"] += control_probes[group]["diagnostic"]["diagnostic_calls"]
            _remember(root, fixed_b_control_probes=control_probes)
    probes = {group: [value["diagnostic"]] for group, value in control_probes.items()}
    for method, result in results.items():
        assert result["diagnostic_spec"] == control_probes["C-FROZEN"]["specification"]
        probes[method] = [control_probes["C-FROZEN"]["diagnostic"], *result["diagnostics"]]
    rows, weekly = [], []
    for group, (policy, processor) in policies.items():
        summary, metrics = _evaluation(policy, split.validation, processor)
        budget = results[group]["budget"] if group in results else {}
        rows.append({"group": group, **summary, "budget": budget,
                     "theta_change_norm": np.linalg.norm(policy.theta - ref.policy.theta)})
        weekly.extend({"group": group, **r} for r in metrics.to_dict("records"))
    assert results["E-PG"]["budget"]["training_reward_calls"] == results["E-SPSA"]["budget"]["training_reward_calls"] == 512
    return {"rows": rows, "weekly": weekly,
            "trajectories": {method: result["trajectory"] for method, result in results.items()},
            "fixed_b_probes": probes, "fixed_b_probe_specification": control_probes["C-FROZEN"]["specification"],
            "curve_timings": {method: result["timing"] for method, result in results.items()},
            "reused": reused, "new_training_costs": costs, "formal_selection_created": False,
            "interpretation": "Three actual short teaching curves plus two actual supervised controls; no method is required to improve."}


def _scale_trap(root):
    # Two-stock formula makes the effect identifiable without assuming real-data improvement.
    sigma, gap, intercept = .30, .15, .4
    base_x, base_theta = np.array([[-.5], [.5]]), np.array([gap])
    reference = LinearPolicy(theta=base_theta, theta0=base_theta, b0=intercept, d0=1., sigma=sigma)
    rng, rows = np.random.default_rng(830), []
    noise = rng.normal(size=(20000, 2))
    for scale in (1., 2., 5.):
        policy = reference.with_theta(scale * reference.theta0)
        means = policy.scores(base_x)
        reward = rank_ic(means + sigma * noise, np.array([0., 1.]))
        analytic = 2 * ndtr(scale * gap / (np.sqrt(2) * sigma)) - 1
        se = reward.std(ddof=1) / np.sqrt(len(reward))
        assert abs(reward.mean() - analytic) <= 5 * se + 1e-10
        rows.append({"scale": scale, "fixed_intercept": intercept, "deterministic_ic": rank_ic(means, np.array([0., 1.])),
                     "expected_noisy_ic": analytic, "mc_noisy_ic": reward.mean(), "mc_standard_error": se,
                     "score_sd": means.std(ddof=0), "average_KL": kl_value_gradient(policy, base_x)[0]})
    return {"rows": rows, "draws": len(noise), "sigma": sigma, "base_gap": gap,
            "diagnostic_reward_calls": len(noise) * 3,
            "interpretation": "Fixed intercept; only theta is scaled. The increase is proven for this aligned two-stock example, not promised for arbitrary data."}


def _registered_search(root):
    plan = posttraining_plan()
    # Clearly artificial scores illustrate global tie rules; they do not enter the runner.
    fixtures = [{"candidate": "A", "mean_ic": .1000000, "budget": 8192, "beta_kl": .01, "rate": .003},
                {"candidate": "B", "mean_ic": .0999994, "budget": 4096, "beta_kl": .10, "rate": .001},
                {"candidate": "C", "mean_ic": .0999988, "budget": 4096, "beta_kl": .10, "rate": .001}]
    best = max(r["mean_ic"] for r in fixtures)
    eligible = [r for r in fixtures if best - r["mean_ic"] <= 1e-6]
    selected = min(eligible, key=lambda r: (r["budget"], -r["beta_kl"], r["rate"]))
    assert selected["candidate"] == "B"
    return {"curve_count": plan["curve_count"], "validation_nodes": plan["validation_nodes"],
            "ablation_count": plan["ablation_count"], "final_stochastic_fits": plan["final_stochastic_fits"],
            "formal_reward_limit": plan["training_reward_call_limit"], "sample_plan": plan["curves"][:8],
            "rows": fixtures, "illustration_selection": selected, "formal_curves_executed": 0,
            "interpretation": "Registered plan is real; candidate scores are manually supplied teaching fixtures, never a completed formal validation package."}


def _diagnostic_retraining(root):
    """Use the production synthetic diagnostic pipeline, including its resume contract."""
    from stockrank.posttraining.diagnostics import diagnostic_plan, run_diagnostics, verify_diagnostics

    saved = _state(root).get("diagnostic_retraining_path")
    if saved is None:
        # A killed subprocess may not return its path. This directory belongs only
        # to this one teaching diagnostic; do not guess between multiple runs.
        candidates = sorted((root / "diagnostics").glob("*/run.json"))
        if len(candidates) > 1:
            raise ValueError("Multiple diagnostic attempts are retained; inspect them before choosing one to resume")
        if candidates:
            saved = candidates[0].parent.relative_to(root).as_posix()
            _remember(root, diagnostic_retraining_path=saved)
    path = root / saved if saved else None
    before, saved_fits_before = {}, 0

    def retained_fit_attempts(directory):
        references = [_read(p) for p in sorted((directory / "runs").glob("*/*.json"))
                      if p.name in {"reference.json", "supervised.json"}]
        return sum(ref["metadata"]["ridge_fit_count"]["attempted"] for ref in references)

    if path is not None:
        path = path.resolve()
        if not path.is_relative_to((root / "diagnostics").resolve()):
            raise ValueError("The diagnostic run must remain inside this teaching session")
        if (path / "manifest.json").is_file():
            before = _read(path / "manifest.json").get("resources", {}).get("training", {})
        saved_fits_before = retained_fit_attempts(path)
    reused = path is not None and (path / "manifest.json").is_file() and _read(path / "manifest.json")["status"] == "completed"
    if not reused:
        try:
            path = run_diagnostics(root / "diagnostics", teaching=True, scenarios=("linear",), methods=("E-PG",), resume=path)
        except BaseException as exc:
            if getattr(exc, "artifact_path", None):
                retained = Path(exc.artifact_path).resolve()
                if retained.is_relative_to((root / "diagnostics").resolve()):
                    _remember(root, diagnostic_retraining_path=retained.relative_to(root).as_posix())
            raise
        _remember(root, diagnostic_retraining_path=path.relative_to(root).as_posix())
    manifest = verify_diagnostics(path)
    plan = _read(path / "plan.json")
    if plan != diagnostic_plan(teaching=True, scenarios=("linear",), methods=("E-PG",)):
        raise ValueError("Retained diagnostics differ from this lesson's fixed plan")
    summary = _read(path / "summary.json")
    saved_fit_attempts = retained_fit_attempts(path)
    training = manifest["resources"]["training"]
    new_costs = {"diagnostic_retraining_" + key: training[key] - before.get(key, 0)
                 for key in ("training_steps", "training_reward_calls", "training_pair_evals")}
    new_costs["diagnostic_retraining_retained_ridge_fit_attempts"] = saved_fit_attempts - saved_fits_before
    return {"rows": summary, "trials": _read(path / "trials.json"), "plan": plan,
            "path": path.relative_to(root).as_posix(), "status": manifest["status"], "reused": reused,
            "new_training_costs": new_costs, "resources": manifest["resources"],
            "saved_reference_fit_attempts": saved_fit_attempts,
            "interpretation": "Three fixed seeds retrain the complete A initialization and B updates with original or within-week shuffled A+B labels; V labels are unchanged. Saved fit evidence is not a claim that failed/unknown work cost zero."}


def _ablations(root):
    _require_five_groups(root)
    ref = _reference(root)
    _, split = _training_weeks(root, ref)
    variants = (("PG-no-KL", "E-PG", 0., "loo"), ("SPSA-no-KL", "E-SPSA", 0., "loo"),
                ("PG-zero-baseline", "E-PG", .10, "zero"))
    results, reused, costs = _complete_curves(root, "ablations", ref,
        [(name, _curve_config(method, beta=beta, baseline=baseline)) for name, method, beta, baseline in variants])
    rows = []
    for name, result in results.items():
        policy = _curve_policy(root, name, result)
        summary, _ = _evaluation(policy, split.validation, ref.preprocessor)
        rows.append({"variant": name, **summary, "budget": result["budget"],
                     "theta_change_norm": np.linalg.norm(policy.theta - ref.policy.theta)})
    if not (root / "mechanisms/pg_mc.json").exists():
        raise ValueError("Run the earlier lesson step first: pg_loo")
    mc = _read(root / "mechanisms/pg_mc.json")
    rng = np.random.default_rng(840)
    signal = np.linspace(-1., 1., 50)
    score = signal.copy()
    diagnostics = []
    for name, target in (("known linear", signal), ("symmetric nonlinear", signal**2),
                         ("one fixed shuffled-label realization", rng.permutation(signal))):
        diagnostics.append({"case": name, "rank_ic": rank_ic(score, target)})
    retraining = _diagnostic_retraining(root)
    return {"rows": rows, "variance_rows": [{"coordinate": i, "LOO_batch_variance": a, "zero_batch_variance": b}
                for i, (a, b) in enumerate(zip(mc["loo_variance"], mc["zero_baseline_variance"]))],
            "signal_diagnostics": diagnostics, "formal_ablation_curves_executed": 0, "reused": reused,
            "new_training_costs": costs,
            "retraining_diagnostics": retraining,
            "interpretation": "Three teaching ablations, independent fixed-score examples, and actual three-seed original/shuffled-A+B retraining. No single shuffled IC is required to equal zero; LOO need not always reduce variance."}


def _restoration(root):
    _require_five_groups(root)
    ref = _reference(root)
    config = _curve_config("E-PG")
    state = _state(root)
    reused = "restoration" in state
    directory = root / "curves/resume-PG"
    checkpoint = (read_curve_state(directory) if any((directory / name).is_file()
                  for name in ("latest.json", "interruption.json")) else None)
    before = checkpoint["budget"] if checkpoint else {}
    if "restoration" in state:
        result = state["restoration"]
    else:
        if checkpoint is None or checkpoint["step"] < 3:
            interrupted = _curve(root, "resume-PG", ref, config, stop_after=3)
            if interrupted["status"] != "interrupted":
                raise ValueError("The interrupted teaching run failed; inspect its retained state")
            _remember(root, restoration_pause_step=interrupted["step"])
        result = _curve(root, "resume-PG", ref, config)
        if result["status"] != "completed":
            raise ValueError("The resumed teaching run failed; inspect its retained state")
        _remember(root, restoration=result)
    uninterrupted = state["five_groups"]["E-PG"]
    resumed_policy = _curve_policy(root, "resume-PG", result)
    full_policy = _curve_policy(root, "E-PG", uninterrupted)
    np.testing.assert_allclose(resumed_policy.theta, full_policy.theta, atol=1e-12, rtol=0.)
    for key in ("training_steps", "training_reward_calls", "training_pair_evals", "diagnostic_calls"):
        assert result["budget"][key] == uninterrupted["budget"][key]
    continued_state = read_curve_state(root / "curves/resume-PG")
    full_state = read_curve_state(root / "curves/E-PG")
    assert continued_state["rng_states"] == full_state["rng_states"]
    assert continued_state["adam"]["step"] == full_state["adam"]["step"]
    for key in ("m", "v"):
        np.testing.assert_allclose(continued_state["adam"][key], full_state["adam"][key], atol=1e-12, rtol=0.)
    package = root / "policies/E-PG"
    if not package.exists():
        save_policy(package, ref, full_policy, {"purpose": "teaching", "method": "E-PG", "seed": 11,
                                             "config": asdict(config), "budget": uninterrupted["budget"]})
    manifest = verify_policy(package)
    loaded = load_policy(package)
    panel = _panel(root)
    raw = panel.loc[panel.eligible, list(FEATURES)].head(12)
    expected_scores = full_policy.scores(ref.preprocessor.transform(raw, model="ridge").to_numpy())
    expected_returns = full_policy.predict_returns(ref.preprocessor.transform(raw, model="ridge").to_numpy())
    np.testing.assert_allclose(loaded.predict_scores(raw), expected_scores, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(loaded.predict_returns(raw), expected_returns, atol=1e-12, rtol=1e-12)
    rejection = _failure(lambda: loaded.predict_scores(raw[list(reversed(FEATURES))]))
    with TemporaryDirectory(prefix="damaged-policy-", dir=root) as temporary:
        copy = Path(temporary) / "copy"
        shutil.copytree(package, copy)
        candidates = [copy / name for name in manifest["files"] if name.endswith(".json")]
        target = candidates[0]
        target.chmod(0o644)
        target.write_bytes(target.read_bytes() + b"\n")
        damaged = _failure(lambda: verify_policy(copy))
    with TemporaryDirectory(prefix="version-policy-", dir=root) as temporary:
        copy = Path(temporary) / "copy"
        shutil.copytree(package, copy)
        path = copy / "manifest.json"
        changed = _read(path)
        changed["versions"]["numpy"] = "0.0.0"
        path.chmod(0o644)
        _write(path, changed)
        version_error = _failure(lambda: verify_policy(copy))
    # A new interpreter is the boundary: no trained Python object is sent to it.
    probe = root / "probe"
    probe.mkdir(exist_ok=True)
    raw.to_csv(probe / "raw.csv", index=False, float_format="%.17g")
    script = '''import json,sys
from pathlib import Path
import pandas as pd
from stockrank.features import FEATURES
from stockrank.posttraining.persistence import load_policy
from stockrank.preprocessing import FoldPreprocessor
from stockrank.models import Ridge

def forbidden(*args,**kwargs): raise AssertionError("Restoration cannot fit")
def no_network(event,args):
    if event in {"socket.connect","socket.getaddrinfo"}: raise RuntimeError("Offline teaching restore")
sys.addaudithook(no_network)
FoldPreprocessor.fit=forbidden
Ridge.fit=forbidden
p=load_policy(sys.argv[1]); x=pd.read_csv(sys.argv[2],converters={n:float for n in FEATURES})
Path(sys.argv[3]).write_text(json.dumps({"scores":p.predict_scores(x).tolist(),"returns":p.predict_returns(x).tolist()}))
'''
    subprocess.run([sys.executable, "-c", script, str(package), str(probe / "raw.csv"), str(probe / "fresh.json")],
                   check=True, capture_output=True, text=True, timeout=600)
    fresh = _read(probe / "fresh.json")
    np.testing.assert_allclose(fresh["returns"], expected_returns, atol=1e-12, rtol=1e-12)
    return {"rows": [{"probe": i, "before_save": old, "fresh_process": new} for i, (old, new) in enumerate(zip(expected_returns, fresh["returns"]))],
            "resume_max_theta_error": np.max(np.abs(resumed_policy.theta - full_policy.theta)),
            "reused": reused,
            "new_training_costs": {key: result["budget"][key] - before.get(key, 0)
                                   for key in ("training_steps", "training_reward_calls", "training_pair_evals", "diagnostic_calls")},
            "uninterrupted_budget": uninterrupted["budget"], "resumed_budget": result["budget"],
            "rng_exact": True, "adam_state_checked": True,
            "wrong_columns": rejection, "damaged_package": damaged, "wrong_version": version_error,
            "interpretation": "Same seed/config/input resumes the same logical curve. Extra interrupted work is retained in actual cost records, not a new research seed."}


def _statistical_contract(root):
    from stockrank.evaluation.bootstrap import paired_interval

    # Keep the deliberately short calendar: the production API must refuse its primary CI.
    dates = pd.to_datetime(["2020-01-03", "2020-01-10", "2020-01-17", "2020-01-31", "2020-02-07", "2020-02-14"])
    differences = np.array([[.01, .02, -.01], [.00, .01, .02], [-.02, .00, -.01],
                            [.03, .02, .01], [.01, -.01, .02], [-.01, .00, .01]])
    rows = [{"week": date, "seed11_difference": a, "seed29_difference": b, "seed47_difference": c,
             "seed_mean_difference": np.mean([a, b, c]), "continuous_segment": 0 if i < 3 else 1}
            for i, (date, (a, b, c)) in enumerate(zip(dates, differences))]
    mondays = dates - pd.to_timedelta(dates.day_of_week, unit="D")
    ordinals = ((mondays - pd.Timestamp("1970-01-05")).days // 7).to_numpy()
    intervals = {str(length): paired_interval(ordinals, differences.mean(axis=1),
        block_length=length, repetitions=5000, seed=20261109, confidence=.975) for length in (8, 4, 13)}
    mechanism = paired_interval(ordinals, differences.mean(axis=1), block_length=2,
        repetitions=500, seed=548705, confidence=.95)
    return {"rows": rows, "illustrative_week_equal_mean": differences.mean(axis=1).mean(),
            "market_weeks": len(rows), "algorithm_seeds": 3,
            "planned_primary_block_weeks": 8, "planned_resamples": 5000,
            "bootstrap_executed": True, "confidence_interval": None, "registered_intervals": intervals,
            "separate_L2_mechanism": mechanism, "actual_resampled_repetitions": mechanism["resampled_repetitions"],
            "interpretation": "The implemented Stage5 API refuses L8/L4/L13 for two length-3 segments. L2 is a separately labeled mechanism, never a replacement primary CI. Three teaching seeds are not five final seeds."}


def _resources(root):
    _require(root, "five_groups", "five_groups")
    state, rows = _state(root), []
    for category in ("five_groups", "ablations"):
        for name, result in state.get(category, {}).items():
            rows.append({"category": category, "run": name, "status": result["status"], **result["budget"]})
    if "restoration" in state:
        rows.append({"category": "resume_demonstration", "run": "resume-PG", **state["restoration"]["budget"]})
    owned = []
    for name in ("input", "references", "curves", "policies", "probe", "mechanisms", "diagnostics"):
        directory = root / name
        if directory.exists():
            owned.extend(p for p in directory.rglob("*") if p.is_file())
    if (root / "state.json").exists():
        owned.append(root / "state.json")
    ledger_path = root / "teaching_ledger.json"
    ledger = _read(ledger_path) if ledger_path.exists() else []
    if ledger_path.exists():
        owned.append(ledger_path)
    manifest = {"purpose": "synthetic_posttraining_teaching", "synthetic": True, "holdout_accessed": False,
                "formal_selection_created": False, "files": {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(owned)}}
    _write(root / "manifest.json", manifest)
    return {"rows": rows, "step_costs": ledger,
            "measurement_scope": "Actual lesson computation processes only; excludes environment installation, kernel plotting and browser downloads. Failed steps retain unknown operation counts.",
            "artifact_paths": [root.relative_to(root.parent).as_posix()],
            "artifact_files": len(owned), "artifact_bytes": sum(p.stat().st_size for p in owned),
            "formal_training_executed": False,
            "interpretation": "Teaching logical budgets and retained attempts are separate from formal 144+18 research costs. Independent MC/FD/scale diagnostics are additional computation, not free training calls."}


def _operation_counts(step, result):
    """Keep unlike units separate; do not turn diagnostics or pair work into IC calls."""
    counts = {}
    if step == "initialization":
        fitted = [row for row in result["rows"] if row["group"] in result["fitted_groups_this_call"]]
        counts["official_ridge_fit_attempts"] = sum(row["ridge_fit_count"]["attempted"] for row in fitted)
        counts["internal_validation_rank_ic_calls_known"] = sum(row["internal_validation_rank_ic_calls_known"] for row in fitted)
        counts["internal_validation_unknown_trials"] = [
            {"group": row["group"], "candidate_id": candidate} for row in fitted
            for candidate in row["internal_validation_rank_ic_calls_unknown_trials"]]
    elif step == "normalization":
        counts["official_ridge_fit_attempts"] = result["extra_reference_fits"]
    elif step == "gaussian_ranks":
        counts.update(diagnostic_rank_attempts=10, scipy_reference_correlations=8)
    elif step == "kl_gradient":
        counts["kl_value_gradient_evaluations"] = 23
    elif step == "spsa_mechanism":
        counts.update(diagnostic_rank_attempts=result["actual_rank_stats"]["reward_calls"], quadratic_evaluations=8)
    elif step == "pg_loo":
        counts.update(diagnostic_rank_attempts=8 + result["actual_rank_stats"]["reward_calls"],
                      negative_mse_action_evaluations=result["independent_batches"] * result["actions_per_batch"],
                      fixed_action_logdensity_evaluations=4 * result["actions_per_batch"])
    elif step == "adam_pairwise":
        counts.update(diagnostic_pair_evaluations=5 * result["pair_count"], illustrative_adam_updates=1)
    elif step in {"five_groups", "ablations"}:
        counts.update(result["new_training_costs"])
        counts["evaluation_weeks_processed"] = (len(result["weekly"]) if step == "five_groups" else
                                                sum(row["valid_rank_weeks"] for row in result["rows"]))
        if step == "ablations":
            counts["fixed_relationship_rank_attempts"] = 3
            counts.update(result["retraining_diagnostics"]["new_training_costs"])
            counts["diagnostic_bundle_verifications"] = 1
    elif step == "scale_trap":
        counts["diagnostic_rank_attempts"] = result["diagnostic_reward_calls"] + len(result["rows"])
    elif step == "restoration":
        counts.update(result["new_training_costs"])
    return counts


def run_step(step, *, work_dir):
    if step not in STEPS:
        raise ValueError("Unknown stage_e teaching step")
    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    try:
        result = globals()["_" + step](root)
    except BaseException as exc:
        ledger_path = root / "teaching_ledger.json"
        ledger = _read(ledger_path) if ledger_path.exists() else []
        ledger.append({"step": step, "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                       "elapsed_seconds": time.perf_counter() - start,
                       "operation_counts": None, "counts_complete": False})
        _write(ledger_path, ledger)
        raise
    if step != "resources":
        ledger_path = root / "teaching_ledger.json"
        ledger = _read(ledger_path) if ledger_path.exists() else []
        ledger.append({"step": step, "status": "completed", "elapsed_seconds": time.perf_counter() - start,
                       "operation_counts": _operation_counts(step, result),
                       "scope": "named operation units only; not a FLOP or peak-memory measurement"})
        _write(ledger_path, ledger)
    return _clean({"stage": "stage_e", "step": step, "synthetic": True, "holdout_accessed": False,
                   "purpose": "teaching", **result})
