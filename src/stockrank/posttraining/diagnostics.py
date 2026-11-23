"""Offline simulated retraining diagnostics, independent of research selection.

All scenarios share synthetic features and observation masks. The negative
control permutes eligible, mature A+B labels within weeks, then refits both
supervised initializations and trains on B; validation labels never change.
"""

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from stockrank.calendar import weekly_windows
from stockrank.data import sha256_file
from stockrank.features import FEATURES
from stockrank.posttraining.artifacts import (
    bound_path, clean, finish_manifest, new_directory, provenance, read_json, verify_manifest, write_csv, write_json,
)
from stockrank.posttraining.initialization import (
    Reference, fit_reference, fit_supervised_control, transformed_panel, verify_reference,
)
from stockrank.posttraining.ledger import begin_event, end_event, read_ledger
from stockrank.posttraining.persistence import load_policy, save_policy
from stockrank.posttraining.policy import LinearPolicy
from stockrank.posttraining.protocol import CONTROLS, DEVELOPMENT_SEEDS, METHODS, configurations, steps
from stockrank.posttraining.rewards import weeks_from_panel
from stockrank.posttraining.runner import _fit_with_accounting, _predictions, _read_predictions, _weekly
from stockrank.posttraining.splits import split_posttraining
from stockrank.posttraining.trainer import CurveConfig, curve_input_fingerprint, read_curve_state, run_curve
from stockrank.splits import load_panel, validate_panel


SCENARIOS = ("linear", "nonlinear", "regime_shift")
CONDITIONS = ("original", "shuffled_A_B")
VALIDATION_YEAR = 2022
SYNTHETIC_SEED = 548708
_PURPOSE = "posttraining_simulated_diagnostics"


def _subset(values, allowed, name):
    if (not isinstance(values, (tuple, list)) or not values or len(set(values)) != len(values)
            or any(value not in allowed for value in values)):
        raise ValueError(f"Invalid diagnostic {name}")
    return tuple(value for value in allowed if value in values)


def diagnostic_plan(*, teaching=False, scenarios=SCENARIOS, methods=METHODS):
    """Fixed diagnostic settings; neither outcomes nor a search choose these settings."""
    if type(teaching) is not bool:
        raise ValueError("teaching must be a boolean")
    scenarios, methods = _subset(scenarios, SCENARIOS, "scenarios"), _subset(methods, METHODS, "methods")
    configs = {}
    for method in methods:
        choice = configurations(method)[1]  # Low rate, stronger registered KL=0.10.
        count = steps(method, teaching=teaching)[0]
        configs[method] = CurveConfig(method, choice["learning_rate"], .10, count, (count,),
                                      purpose="teaching").to_dict()
    trials = [{"trial_id": f"{scenario}-{condition}-{seed}-{method}",
               "group_id": f"{scenario}-{condition}-{seed}", "scenario": scenario,
               "condition": condition, "seed": seed, "method": method}
              for scenario in scenarios for condition in CONDITIONS for seed in DEVELOPMENT_SEEDS
              for method in (*CONTROLS, *methods)]
    groups = len(scenarios) * len(CONDITIONS) * len(DEVELOPMENT_SEEDS)
    random_methods = sum(method in {"E-PG", "E-SPSA"} for method in methods)
    return {"schema_version": 1, "purpose": _PURPOSE, "synthetic": True, "simulated": True,
            "teaching": teaching, "budget_mode": "teaching" if teaching else "registered_first_node",
            "scenarios": list(scenarios), "methods": list(methods), "seeds": list(DEVELOPMENT_SEEDS),
            "conditions": list(CONDITIONS), "validation_year": VALIDATION_YEAR,
            "synthetic_seed": SYNTHETIC_SEED, "shuffle_scope": "eligible_finite_mature_A_and_B_within_week",
            "validation_labels": "original_unchanged", "configs": configs, "trials": trials,
            "trial_count": len(trials), "curve_count": groups * len(methods),
            "ridge_fit_limit": groups * 18,
            "training_reward_call_limit": groups * random_methods * (512 if teaching else 4096),
            "selection_created": False, "holdout_accessed": False}


def synthetic_panel(scenario):
    """Known noisy relationships in an audited timing/schema fixture, not market data."""
    if scenario not in SCENARIOS:
        raise ValueError("Unknown synthetic relationship")
    windows = weekly_windows("2015-01-01", "2024-01-01")
    windows = windows.loc[windows.entry_session.dt.year.between(2016, 2023)]
    selected = windows.groupby(windows.entry_session.dt.year, sort=True).head(8)
    rng, pieces = np.random.default_rng(SYNTHETIC_SEED), []
    for window in selected.to_dict("records"):
        frame = pd.DataFrame({key: [value] * 50 for key, value in window.items()})
        frame["ticker"] = [f"SYN{i:03}" for i in range(50)]
        for name in FEATURES:
            values = rng.normal(size=50)
            frame[name] = np.abs(values) if name.startswith("vol_") else values
        independent_noise = .008 * rng.normal(size=50)
        if scenario == "nonlinear":
            signal = .025 * (frame.ret_1 ** 2 - 1) + .01 * frame.ret_5
        else:
            sign = -1 if scenario == "regime_shift" and window["entry_session"].year >= 2020 else 1
            signal = sign * .02 * frame.ret_1 + .01 * frame.ret_5
        frame["label"] = signal + independent_noise
        frame["quote_valid"] = frame["history_61_valid"] = frame["eligible"] = True
        frame["feature_time_max"] = frame.signal_time
        frame["label_maturity_time"] = frame.exit_time
        frame["label_reason"] = ""
        pieces.append(frame)
    panel = pd.concat(pieces, ignore_index=True)
    missing = panel.signal_session.eq(pd.Timestamp("2020-01-03")) & panel.ticker.eq("SYN000")
    invalid = panel.signal_session.eq(pd.Timestamp("2022-01-07")) & panel.ticker.eq("SYN049")
    panel.loc[missing, "label"] = np.nan
    panel.loc[missing, "label_reason"] = "synthetic_missing_label"
    panel.loc[invalid, "ret_60"] = np.nan
    panel.loc[invalid, "eligible"] = False
    panel["label_available"] = panel.label.notna()
    panel["label_available_time"] = panel.exit_time.where(panel.label_available)
    panel["supervised_eligible"] = panel.eligible & panel.label_available
    panel["eligible_count"] = panel.groupby("signal_session").eligible.transform("sum")
    panel["ranking_eligible"] = panel.eligible_count.ge(40)
    return validate_panel(panel)


def shuffled_training_panel(panel, seed):
    """Permute only available training labels; never fill missing outcomes or touch V."""
    if seed not in DEVELOPMENT_SEEDS or type(seed) is not int:
        raise ValueError("Diagnostic shuffle requires a registered development seed")
    source = validate_panel(panel)
    result = source.copy(deep=True)
    start, cutoff = pd.Timestamp("2016-01-01", tz="America/New_York"), pd.Timestamp("2022-01-01", tz="America/New_York")
    allowed = (source.eligible & source.label_available & source.entry_time.ge(start)
               & source.entry_time.lt(cutoff) & source.label_maturity_time.lt(cutoff))
    rng = np.random.default_rng(np.random.SeedSequence([SYNTHETIC_SEED, seed, 120]))
    for positions in source.groupby("signal_session", sort=True).indices.values():
        selected = positions[allowed.iloc[positions].to_numpy()]
        result.loc[result.index[selected], "label"] = rng.permutation(source.label.iloc[selected].to_numpy(copy=True))
    return validate_panel(result)


def _frame_digest(frame):
    return sha256(frame.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()).hexdigest()


def _evaluation(root, record, rows, reference, policy):
    folder = root / "results" / record["trial_id"]
    event = begin_event(root, "diagnostic", record["trial_id"])
    try:
        predictions = _predictions(rows, reference, policy)
        weekly = _weekly(rows, predictions)
    except BaseException as exc:
        end_event(root, event, None, {"outcome": "failed", "error_type": type(exc).__name__})
        raise
    common = weekly.common_rank_eligible
    valid = bool(common.any() and np.isfinite(weekly.loc[common, "rank_ic"]).all())
    end_event(root, event, int(weekly.rank_status.eq("ok").sum()), {"outcome": "evaluated", "synthetic": True})
    write_csv(folder / "predictions.csv", predictions)
    write_json(folder / "weekly.json", clean(weekly.to_dict("records")))
    return {"status": "completed" if valid else "invalid", "evaluation_valid": valid,
            "mean_rank_ic": float(weekly.loc[common, "rank_ic"].mean()) if valid else None,
            "mean_weekly_mse": clean(weekly.mse.mean()), "mean_weekly_mae": clean(weekly.mae.mean()),
            "common_weeks": int(common.sum()),
            "predictions_path": (folder / "predictions.csv").relative_to(root).as_posix(),
            "weekly_path": (folder / "weekly.json").relative_to(root).as_posix()}


def _summaries(plan, records):
    summaries = []
    for scenario in plan["scenarios"]:
        for condition in CONDITIONS:
            for method in (*CONTROLS, *plan["methods"]):
                rows = [r for r in records if (r["scenario"], r["condition"], r["method"]) == (scenario, condition, method)]
                valid = [r for r in rows if r["status"] == "completed" and r.get("evaluation_valid") is True]
                complete = len(valid) == len(DEVELOPMENT_SEEDS)
                summaries.append({"scenario": scenario, "condition": condition, "method": method,
                                  "required_seeds": list(DEVELOPMENT_SEEDS), "valid_seed_count": len(valid),
                                  "mean_rank_ic": float(np.mean([r["mean_rank_ic"] for r in valid])) if complete else None,
                                  "mean_weekly_mse": float(np.mean([r["mean_weekly_mse"] for r in valid])) if complete else None,
                                  "all_seeds_valid": complete, "trial_ids": [r["trial_id"] for r in rows],
                                  "seed_results": [{k: r.get(k) for k in ("seed", "status", "mean_rank_ic", "mean_weekly_mse", "error")} for r in rows]})
    return summaries


def _resources(root, records):
    summary = {key: value for key, value in read_ledger(root).items() if key != "events"}
    summary["training"] = {key: sum(r.get("budget", {}).get(key, 0) for r in records)
                           for key in ("training_steps", "training_reward_calls", "training_pair_evals", "actual_reward_calls", "actual_pair_evals")}
    unknown = sum(r.get("budget", {}).get("retry_overhead", {}).get("unknown_events", 0) for r in records)
    summary["training_unknown_events"] = unknown
    summary["training_actual_costs_complete"] = all(
        r.get("budget", {}).get("actual_costs_complete", True)
        and r.get("training_status", r["status"]) != "running"
        and not r.get("checkpoint_error") for r in records)
    summary["all_calls_known"] = summary["all_calls_known"] and unknown == 0 and summary["training_actual_costs_complete"]
    summary["curve_diagnostic_rank_ic_calls_known"] = sum(r.get("budget", {}).get("diagnostic_calls", 0) for r in records)
    summary["diagnostic_rank_ic_calls_known"] += summary["curve_diagnostic_rank_ic_calls_known"]
    summary["curve_phase_seconds_known"] = {
        key: sum(r.get("curve_timing", {}).get(key, 0.) for r in records)
        for key in ("training_seconds", "diagnostic_seconds")}
    return summary


def _sync_budgets(root, records):
    for record in records:
        path = root / "curves" / record["trial_id"]
        if not any((path / name).exists() for name in ("latest.json", "interruption.json")):
            continue
        try:
            saved = read_curve_state(path, replay_only=True)
            if record.get("cost_generation", -1) > saved.get("generation", 0):
                continue  # A storage failure may leave a newer in-memory cost receipt.
            record.update(budget=saved["budget"], training_status=saved["status"],
                          curve_timing=saved.get("timing", {}), cost_generation=saved.get("generation", 0))
            if record["status"] in {"running", "pending"}:
                record["status"] = "pending_evaluation" if saved["status"] == "completed" else saved["status"]
        except (ValueError, OSError) as exc:
            record.update(status="failed", checkpoint_error={"type": type(exc).__name__, "message": str(exc)})


def _header(root, plan):
    header = read_json(root / "run.json")
    expected = {"plan.json", *(f"scenarios/{name}/panel.csv" for name in plan["scenarios"])}
    if (header.get("plan") != plan or set(header.get("immutable_files", {})) != expected
            or any(sha256_file(root / name) != digest for name, digest in header["immutable_files"].items())):
        raise ValueError("Diagnostic immutable inputs or plan changed")
    return header


def _curve(record, policy, weeks, config, path):
    try:
        return run_curve(policy, weeks, config, record["seed"], path,
                         resume=any((path / name).exists() for name in ("latest.json", "interruption.json")))
    except BaseException as exc:
        state = getattr(exc, "curve_state", None)
        if state is not None:
            record.update(budget=state["budget"], training_status=state["status"],
                          curve_timing=state.get("timing", {}), cost_generation=state.get("generation", 0))
            if getattr(exc, "curve_state_durable", True) is False:
                record["unpublished_cost_receipt"] = True
        raise


def run_diagnostics(output_dir="artifacts/posttraining_diagnostics", *, teaching=False,
                    scenarios=SCENARIOS, methods=METHODS, resume=None):
    """Run paired simulated retraining; retained interrupted runs can resume exactly."""
    plan = diagnostic_plan(teaching=teaching, scenarios=scenarios, methods=methods)
    if resume is None:
        root = new_directory(output_dir)
        write_json(root / "plan.json", plan)
        for scenario in plan["scenarios"]:
            write_csv(root / "scenarios" / scenario / "panel.csv", synthetic_panel(scenario))
        immutable = {p.relative_to(root).as_posix(): sha256_file(p) for p in root.rglob("*") if p.is_file()}
        write_json(root / "run.json", {"plan": plan, "provenance": provenance(), "immutable_files": immutable})
        records = [{**row, "status": "pending"} for row in plan["trials"]]
    else:
        root = Path(resume).resolve()
        header = _header(root, plan)
        if header.get("provenance") != provenance():
            raise ValueError("Diagnostic resume needs identical plan, sources and environment")
        if (root / "manifest.json").exists() and read_json(root / "manifest.json")["status"] == "completed":
            verify_diagnostics(root)
            return root
        records = read_json(root / "trials.json")
        if (len(records) != len(plan["trials"])
                or [{k: r.get(k) for k in expected} for r, expected in zip(records, plan["trials"])] != plan["trials"]):
            raise ValueError("Diagnostic trial identities changed")
        if any(r.get("unpublished_cost_receipt") for r in records):
            raise ValueError("Cannot resume known paid work without its recoverable curve state")
    run_provenance = _header(root, plan)["provenance"]
    write_json(root / "trials.json", records)
    interrupted = None
    attempt = begin_event(root, "retry", "diagnostic_runner_attempt")
    try:
        for scenario in plan["scenarios"]:
            original = load_panel(root / "scenarios" / scenario / "panel.csv")
            original_validation = split_posttraining(original, VALIDATION_YEAR).validation
            for condition in CONDITIONS:
                for seed in DEVELOPMENT_SEEDS:
                    group = f"{scenario}-{condition}-{seed}"
                    active = [r for r in records if r["group_id"] == group]
                    if all(r["status"] in {"completed", "invalid", "failed"} for r in active):
                        continue
                    folder = root / "runs" / group
                    panel = original if condition == "original" else shuffled_training_panel(original, seed)
                    write_csv(folder / "panel.csv", panel)
                    split = split_posttraining(panel, VALIDATION_YEAR)
                    if _frame_digest(split.validation) != _frame_digest(original_validation):
                        raise ValueError("Training-label permutation changed validation rows or outcomes")
                    write_csv(folder / "membership.csv", split.membership)
                    write_json(folder / "split.json", clean(split.metadata))
                    try:
                        ref_path, sup_path = folder / "reference.json", folder / "supervised.json"
                        if ref_path.exists():
                            reference = Reference.from_dict(read_json(ref_path))
                            verify_reference(reference, split, role="A_reference")
                        else:
                            reference = _fit_with_accounting(root, group + ":A", lambda: fit_reference(split))
                            write_json(ref_path, reference.to_dict())
                        if sup_path.exists():
                            supervised = Reference.from_dict(read_json(sup_path))
                            verify_reference(supervised, split, role="C_SUP", a_reference=reference)
                        else:
                            supervised = _fit_with_accounting(root, group + ":C-SUP", lambda: fit_supervised_control(split, reference))
                            write_json(sup_path, supervised.to_dict())
                        weeks = weeks_from_panel(split.b, transformed_panel(split.b, reference.preprocessor))
                    except (ValueError, RuntimeError, FloatingPointError, OSError) as exc:
                        for row in active:
                            if row["status"] not in {"completed", "invalid", "failed"}:
                                row.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
                        if hasattr(exc, "selection"):
                            write_json(folder / "failed_internal_selection.json", exc.selection)
                        write_json(root / "trials.json", records)
                        continue
                    for record in active:
                        if record["status"] in {"completed", "invalid", "failed"}:
                            continue
                        record["status"] = "running"
                        write_json(root / "trials.json", records)
                        method = record["method"]
                        selected_reference = supervised if method == "C-SUP" else reference
                        policy = selected_reference.policy
                        config = None
                        accounting = {"training_steps": 0, "training_reward_calls": 0, "training_pair_evals": 0}
                        try:
                            if method in METHODS:
                                config = CurveConfig.from_dict(plan["configs"][method])
                                curve = root / "curves" / record["trial_id"]
                                result = _curve(record, policy, weeks, config, curve)
                                accounting = result["budget"]
                                record["budget"] = accounting
                                if result["status"] != "completed":
                                    raise ValueError("Diagnostic curve failed; retain the seed rather than replace it")
                                policy = LinearPolicy.from_dict(read_curve_state(curve)["policy"])
                            destination = root / "policies" / record["trial_id"]
                            metadata = {"purpose": "teaching", "method": method,
                                        "seed": seed if method in METHODS else None,
                                        "diagnostic_seed": seed, "scenario": scenario, "condition": condition,
                                        "diagnostic": True, "synthetic": True, "simulated": True,
                                        "budget_mode": plan["budget_mode"], "config": config.to_dict() if config else None,
                                        "budget": accounting, "holdout_accessed": False}
                            if destination.exists():
                                saved = load_policy(destination)
                                if saved.metadata != metadata or saved.policy.to_dict() != policy.to_dict():
                                    raise ValueError("Retained diagnostic policy disagrees with its completed curve")
                            else:
                                save_policy(destination, selected_reference, policy, metadata)
                            record.update(budget=accounting, policy_path=destination.relative_to(root).as_posix(),
                                          **_evaluation(root, record, split.validation, selected_reference, policy))
                        except (ValueError, RuntimeError, FloatingPointError, OSError) as exc:
                            record.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
                        write_json(root / "trials.json", records)
    except KeyboardInterrupt as exc:
        interrupted = exc
    finally:
        _sync_budgets(root, records)
        write_json(root / "trials.json", records)
        write_json(root / "summary.json", clean(_summaries(plan, records)))
        end_event(root, attempt, 0, {"outcome": "interrupted" if interrupted else "reported"})
        complete = all(row["status"] in {"completed", "invalid"} for row in records)
        finish_manifest(root, _PURPOSE, "interrupted" if interrupted else "completed" if complete else "failed",
                        mode="teaching", synthetic=True, simulated=True, budget_mode=plan["budget_mode"],
                        selection_created=False, provenance=run_provenance, resources=_resources(root, records))
    if interrupted is not None:
        interrupted.artifact_path = str(root)
        print(f"Interrupted simulated diagnostics retained at: {root}", file=sys.stderr)
        raise interrupted
    return root


def verify_diagnostics(path):
    """Replay data transformations and frozen validation outputs without fitting."""
    root = Path(path).resolve()
    manifest = verify_manifest(root, _PURPOSE)
    plan = read_json(root / "plan.json")
    expected_plan = diagnostic_plan(teaching=plan.get("teaching"), scenarios=plan.get("scenarios"), methods=plan.get("methods"))
    if (plan != expected_plan or manifest.get("synthetic") is not True or manifest.get("simulated") is not True
            or manifest.get("selection_created") is not False or manifest.get("budget_mode") != plan["budget_mode"]
            or manifest["mode"] != "teaching" or _header(root, plan).get("provenance") != manifest.get("provenance")):
        raise ValueError("Diagnostic identity, simulation label or fixed protocol changed")
    records = read_json(root / "trials.json")
    if len(records) != len(plan["trials"]) or any(
            any(row.get(key) != value for key, value in expected.items()) for row, expected in zip(records, plan["trials"])):
        raise ValueError("Diagnostic trial/seed inventory differs from its plan")
    cache = {}
    for scenario in plan["scenarios"]:
        source = root / "scenarios" / scenario / "panel.csv"
        if sha256_file(source) != _frame_digest(synthetic_panel(scenario)):
            raise ValueError("Synthetic scenario differs from its registered generator")
        original = load_panel(source)
        for condition in CONDITIONS:
            for seed in DEVELOPMENT_SEEDS:
                group = f"{scenario}-{condition}-{seed}"
                folder = root / "runs" / group
                if not (folder / "panel.csv").exists():
                    continue
                expected = original if condition == "original" else shuffled_training_panel(original, seed)
                if sha256_file(folder / "panel.csv") != _frame_digest(expected):
                    raise ValueError("Diagnostic shuffle changed features, masks, validation or label multiset")
                split = split_posttraining(expected, VALIDATION_YEAR)
                if (read_json(folder / "split.json") != clean(split.metadata)
                        or sha256_file(folder / "membership.csv") != _frame_digest(split.membership)):
                    raise ValueError("Diagnostic split differs from retained inputs")
                reference = supervised = None
                if (folder / "reference.json").exists():
                    reference = Reference.from_dict(read_json(folder / "reference.json"))
                    verify_reference(reference, split, role="A_reference")
                if (folder / "supervised.json").exists():
                    supervised = Reference.from_dict(read_json(folder / "supervised.json"))
                    verify_reference(supervised, split, role="C_SUP", a_reference=reference)
                weeks = weeks_from_panel(split.b, transformed_panel(split.b, reference.preprocessor)) if reference else ()
                cache[group] = split, reference, supervised, weeks
    for row in records:
        if row["status"] not in {"pending", "running", "interrupted", "pending_evaluation", "completed", "invalid", "failed"}:
            raise ValueError("Unknown diagnostic trial status")
        directory = root / "curves" / row["trial_id"]
        state = None
        if any((directory / name).exists() for name in ("latest.json", "interruption.json")):
            state = read_curve_state(directory, replay_only=True)
            source_hashes = manifest["provenance"]["source_sha256"]
            if not state["source_hashes"] or any(source_hashes.get("posttraining/" + name) != digest
                    for name, digest in state["source_hashes"].items()):
                raise ValueError("Diagnostic curve sources differ from its retained run")
            split, reference, supervised, weeks = cache[row["group_id"]]
            if (row["method"] not in plan["methods"] or reference is None
                    or state["seed"] != row["seed"] or state["config"] != plan["configs"][row["method"]]
                    or state["initial_policy"] != reference.policy.to_dict()
                    or state["input_fingerprint"] != curve_input_fingerprint(
                        reference.policy, weeks, CurveConfig.from_dict(state["config"]))):
                raise ValueError("Diagnostic curve differs from its A reference, B rows, seed or configuration")
            if row.get("unpublished_cost_receipt"):
                if (manifest["status"] == "completed" or row.get("cost_generation", -1) <= state.get("generation", 0)
                        or any(row.get("budget", {}).get(key, -1) < state["budget"].get(key, 0)
                               for key in ("actual_reward_calls", "actual_pair_evals", "diagnostic_calls"))):
                    raise ValueError("Invalid diagnostic unpublished cost receipt")
            elif (row.get("budget") != state["budget"] or row.get("training_status") != state["status"]
                    or row.get("curve_timing") != state.get("timing", {})):
                raise ValueError("Diagnostic budget, seed or training configuration differs")
        if row["status"] not in {"completed", "invalid"}:
            continue
        split, reference, supervised, weeks = cache[row["group_id"]]
        if (row.get("policy_path") != "policies/" + row["trial_id"]
                or row.get("predictions_path") != f"results/{row['trial_id']}/predictions.csv"
                or row.get("weekly_path") != f"results/{row['trial_id']}/weekly.json"):
            raise ValueError("Diagnostic result path is outside its own trial")
        loaded = load_policy(root / row["policy_path"])
        expected_reference = supervised if row["method"] == "C-SUP" else reference
        if expected_reference is None or loaded.reference.to_dict() != expected_reference.to_dict():
            raise ValueError("Diagnostic policy does not retain its group's verified reference")
        if row["method"] in METHODS and (state is None or state["status"] != "completed"
                or loaded.policy.to_dict() != state["policy"]):
            raise ValueError("Diagnostic policy differs from its completed training curve")
        metadata = loaded.metadata
        if any(metadata.get(key) != value for key, value in {
                "diagnostic_seed": row["seed"], "scenario": row["scenario"], "condition": row["condition"],
                "method": row["method"], "diagnostic": True, "synthetic": True, "simulated": True,
                "budget_mode": plan["budget_mode"], "budget": row["budget"], "purpose": "teaching",
                "seed": row["seed"] if row["method"] in METHODS else None,
                "config": plan["configs"].get(row["method"]), "holdout_accessed": False}.items()):
            raise ValueError("Diagnostic policy provenance differs from its trial")
        reference = loaded.reference
        predictions = _read_predictions(bound_path(root, row["predictions_path"], manifest=manifest))
        expected = _predictions(split.validation, reference, loaded.policy)
        if predictions.row_id.tolist() != expected.row_id.tolist() or any(
                not np.allclose(predictions[name], expected[name], atol=1e-12, rtol=1e-12, equal_nan=True)
                for name in ("score_norm", "y_pred_return")):
            raise ValueError("Diagnostic predictions differ from the frozen policy")
        weekly = _weekly(split.validation, predictions)
        if clean(weekly.to_dict("records")) != read_json(bound_path(root, row["weekly_path"], manifest=manifest)):
            raise ValueError("Diagnostic metrics differ from unchanged validation labels")
        common = weekly.common_rank_eligible
        valid = bool(common.any() and np.isfinite(weekly.loc[common, "rank_ic"]).all())
        if (row.get("evaluation_valid") is not valid or row["status"] != ("completed" if valid else "invalid")
                or row.get("mean_rank_ic") != (float(weekly.loc[common, "rank_ic"].mean()) if valid else None)
                or row.get("mean_weekly_mse") != clean(weekly.mse.mean())
                or row.get("mean_weekly_mae") != clean(weekly.mae.mean())
                or row.get("common_weeks") != int(common.sum())):
            raise ValueError("Diagnostic eligibility or summary differs from complete weekly evidence")
    if (read_json(root / "summary.json") != clean(_summaries(plan, records))
            or manifest.get("resources") != _resources(root, records)):
        raise ValueError("Diagnostic summary or cost ledger changed")
    if manifest["status"] == "completed" and any(r["status"] not in {"completed", "invalid"} for r in records):
        raise ValueError("A completed diagnostic must retain all required outcomes")
    return manifest
