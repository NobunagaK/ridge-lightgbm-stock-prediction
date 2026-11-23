"""Complete registered development search, auditable selection and final A/B fitting.

No entry here acquires prices or opens a test-period panel. Teaching reductions
retain all candidate identities but cannot be relabelled as research selections.
"""

from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from stockrank.data import sha256_file
from stockrank.features import FEATURE_GROUPS
from stockrank.metrics import build_evaluation_mask, evaluate_predictions
from stockrank.posttraining.artifacts import (
    bound_path, clean, finish_manifest, new_directory, panel_input, provenance, read_json,
    read_panel_copy, verify_manifest, write_csv, write_json,
)
from stockrank.posttraining.initialization import (
    Reference, fit_reference, fit_supervised_control, transformed_panel,
)
from stockrank.posttraining.ledger import begin_event, end_event, read_ledger
from stockrank.posttraining.persistence import load_policy, save_policy, verify_policy
from stockrank.posttraining.policy import LinearPolicy
from stockrank.posttraining.protocol import (
    CONTROLS, DEVELOPMENT_SEEDS, FINAL_SEEDS, METHODS, TIE_TOLERANCE, YEARS,
    ablation_plan, budget, configurations, posttraining_plan, steps,
)
from stockrank.posttraining.rewards import weeks_from_panel
from stockrank.posttraining.splits import split_posttraining
from stockrank.posttraining.trainer import CurveConfig, load_checkpoint, run_curve


def _config(row, purpose):
    return CurveConfig(method=row["method"], learning_rate=row["learning_rate"],
                       beta_kl=row["beta_kl"], max_steps=row["max_steps"],
                       checkpoints=tuple(row["checkpoints"]),
                       baseline=row.get("baseline", "loo"), purpose=purpose)


def _predictions(rows, reference, policy):
    x = transformed_panel(rows, reference.preprocessor)
    eligible = rows.eligible.to_numpy(dtype=bool)
    scores = np.full(len(rows), np.nan)
    returns = scores.copy()
    values = x.loc[rows.eligible].to_numpy(dtype=np.float64)
    if eligible.any():
        scores[eligible] = policy.scores(values)
        returns[eligible] = policy.predict_returns(values)
    return pd.DataFrame({"row_id": rows.row_id.to_numpy(),
                         "score_norm": scores, "y_pred_return": returns})


def _read_predictions(path):
    # Python's float parser round-trips the stored 17-digit values; pandas' old
    # float_precision switch is deprecated in the locked release.
    return pd.read_csv(path, converters={name: lambda value: float(value or "nan")
                                        for name in ("score_norm", "y_pred_return")})


def _weekly(rows, predictions):
    """IC uses normalized scores; both error metrics use original return units."""
    if predictions.row_id.tolist() != rows.row_id.tolist():
        raise ValueError("Post-training predictions lost row order")
    result = evaluate_predictions(rows, predictions.score_norm.to_numpy())
    mask = build_evaluation_mask(rows)
    errors = predictions.y_pred_return.to_numpy() - rows.label.to_numpy(dtype=float)
    for i, (_, positions) in enumerate(rows.groupby("signal_session", sort=True).indices.items()):
        positions = positions[mask.iloc[positions].mse_eligible.to_numpy()]
        values = errors[positions]
        result.loc[i, "mse"] = float(np.mean(values**2)) if len(values) else np.nan
        result.loc[i, "mae"] = float(np.mean(np.abs(values))) if len(values) else np.nan
        if len(values) and not np.isfinite(result.loc[i, ["mse", "mae"]].to_numpy(dtype=float)).all():
            raise ValueError("Nonfinite return-unit errors")
    return result


def _node(root, relative, rows, reference, policy, step):
    folder = root / relative
    folder.mkdir(parents=True, exist_ok=True)
    event = begin_event(root, "validation", relative)
    try:
        predictions = _predictions(rows, reference, policy)
        weekly = _weekly(rows, predictions)
    except BaseException as exc:
        end_event(root, event, None, {"outcome": "failed", "error_type": type(exc).__name__})
        raise
    common = weekly.common_rank_eligible
    end_event(root, event, int(common.sum()), {"outcome": "evaluated", "step": step})
    valid = bool(common.any() and np.isfinite(weekly.loc[common, "rank_ic"]).all())
    write_csv(folder / "predictions.csv", predictions)
    write_json(folder / "weekly.json", clean(weekly.to_dict("records")))
    return {"step": step, "status": "valid" if valid else "invalid",
            "reason": None if valid else "no_common_weeks_or_constant_prediction",
            "predictions_path": (Path(relative) / "predictions.csv").as_posix(),
            "weekly_path": (Path(relative) / "weekly.json").as_posix(),
            "validation_rank_ic_calls": int(common.sum())}, weekly


def _fit_with_accounting(root, identity, operation):
    event = begin_event(root, "internal_validation", identity)
    try:
        reference = operation()
    except BaseException as exc:
        end_event(root, event, None, {"outcome": "failed", "error_type": type(exc).__name__})
        raise
    end_event(root, event, reference.metadata.get("internal_validation_rank_ic_calls"),
              {"outcome": "fitted", "ridge_fit_count": reference.metadata.get("ridge_fit_count"),
               "known_calls": reference.metadata.get("internal_validation_rank_ic_calls_known")})
    return reference


def _resources(root, records):
    ledger = read_ledger(root)
    summary = {key: value for key, value in ledger.items() if key != "events"}
    summary["training"] = {key: sum(r.get("budget", {}).get(key, 0) for r in records)
                           for key in ("training_steps", "training_reward_calls", "training_pair_evals",
                                       "actual_reward_calls", "actual_pair_evals")}
    summary["training_unknown_events"] = sum(r.get("budget", {}).get("retry_overhead", {}).get(
        "unknown_events", 0) for r in records)
    return summary


def _sync_curve_costs(root, records, directory, *, identity_key="trial_id"):
    """Include work committed by a curve even when it raised before returning."""
    for record in records:
        path = root / directory / record[identity_key] / "latest.json"
        if not path.exists():
            continue
        try:
            state = load_checkpoint(path)
            record["budget"] = state["budget"]
            record["training_status"] = state["status"]
            record["curve_checkpoints"] = state["checkpoints"]
            if record["status"] in {"pending", "running", "evaluating"}:
                record["status"] = ("trained_pending_evaluation" if state["status"] == "completed"
                                    else state["status"])
        except (ValueError, OSError) as exc:
            record.update(status="failed", checkpoint_error=_record_error(exc))


def summarize_candidates(plan, records, weekly_tables):
    """Pool weeks after averaging seeds; never discard a failed fold/seed/node."""
    by_id = {row["trial_id"]: row for row in records}
    expected_ids = {row["trial_id"] for row in plan["curves"]}
    if len(by_id) != len(records) or set(by_id) != expected_ids:
        raise ValueError("Trial identities do not match the complete registered plan")
    for expected in plan["curves"]:
        actual = by_id[expected["trial_id"]]
        if any(actual.get(key) != value for key, value in expected.items()):
            raise ValueError("Trial settings differ from its registered configuration")
        nodes = actual.get("nodes", [])
        if (len({node["step"] for node in nodes}) != len(nodes)
                or any(node["step"] not in expected["checkpoints"] for node in nodes)):
            raise ValueError("Unexpected or duplicate candidate checkpoint")
    summaries, winners = [], {}
    teaching = plan["purpose"] == "teaching"
    for method in METHODS:
        candidates = []
        for configuration in configurations(method):
            for step in steps(method, teaching=teaching):
                reasons, per_week = [], {}
                for year in YEARS:
                    expected_weeks = None
                    for seed in DEVELOPMENT_SEEDS:
                        identity = f"{configuration['configuration']}-{year}-{seed}"
                        trial = by_id[identity]
                        node = next((n for n in trial.get("nodes", []) if n["step"] == step), None)
                        table = weekly_tables.get((identity, step))
                        if node is None or node["status"] != "valid" or table is None:
                            reasons.append(f"incomplete_or_invalid:{year}:{seed}")
                            continue
                        common = table.loc[table.common_rank_eligible]
                        keys = tuple(str(pd.Timestamp(k).date()) for k in common.signal_session)
                        if not keys or not np.isfinite(common.rank_ic.to_numpy(dtype=float)).all():
                            reasons.append(f"invalid_common_weeks:{year}:{seed}")
                            continue
                        if expected_weeks is not None and keys != expected_weeks:
                            reasons.append(f"unequal_common_weeks:{year}:{seed}")
                        expected_weeks = keys
                        for key, value in zip(keys, common.rank_ic):
                            per_week.setdefault((year, key), {})[seed] = float(value)
                if any(set(values) != set(DEVELOPMENT_SEEDS) for values in per_week.values()):
                    reasons.append("incomplete_seed_pairs")
                if not per_week:
                    reasons.append("no_common_weeks")
                row = {**configuration, "step": step, "budget_coordinate": budget(method, step),
                       "status": "invalid" if reasons else "valid", "reasons": reasons,
                       "mean_rank_ic": None if reasons else float(np.mean([
                           np.mean(list(values.values())) for values in per_week.values()])),
                       "common_week_count": len(per_week)}
                candidates.append(row)
                summaries.append(row)
        valid = [r for r in candidates if r["status"] == "valid"]
        if valid:
            best = max(r["mean_rank_ic"] for r in valid)
            tied = [r for r in valid if best - r["mean_rank_ic"] <= TIE_TOLERANCE]
            winners[method] = min(tied, key=lambda r: (
                r["budget_coordinate"], -r["beta_kl"], r["learning_rate"]))
    return summaries, {"schema_version": 1, "purpose": plan["purpose"],
                       "status": "completed" if len(winners) == len(METHODS) else "failed",
                       "selected": winners, "tie_tolerance": TIE_TOLERANCE,
                       "holdout_accessed": False, "joint_protocol_frozen": False}


def _record_error(exc):
    return {"type": type(exc).__name__, "message": str(exc)}


def _check_checkpoint(state, reference, row, step, purpose):
    policy = LinearPolicy.from_dict(state["policy"])
    if (state["step"] != step or state["seed"] != row["seed"]
            or state["config"] != _config(row, purpose).to_dict()
            or state["initial_policy"] != reference.policy.to_dict()
            or not np.array_equal(policy.theta0, reference.policy.theta0)
            or policy.b0 != reference.policy.b0 or policy.d0 != reference.policy.d0):
        raise ValueError("Checkpoint identity or frozen reference differs from its registered trial")
    expected = step * (512 if row["method"] == "E-SPSA" else 64)
    if state["budget"]["training_reward_calls"] != (0 if row["method"] == "C-RANK" else expected):
        raise ValueError("Checkpoint reward budget differs from registered updates")
    return policy


def run_posttraining(panel_path, output_dir="artifacts/posttraining", *, teaching=False, resume=None):
    """Execute all registered development curves and selected-budget ablations."""
    panel, source_manifest = panel_input(panel_path)
    if teaching and source_manifest.get("synthetic") is not True:
        raise ValueError("Reduced teaching runs require an explicitly synthetic source artifact")
    plan = posttraining_plan(teaching=teaching)
    source = Path(panel_path).resolve()
    if Path(output_dir).resolve().is_relative_to(source):
        raise ValueError("Output must be outside the source panel")
    if resume is not None:
        root = Path(resume).resolve()
        header = read_json(root / "run.json")
        if (read_json(root / "plan.json") != plan
                or sha256_file(root / "inputs/panel.csv") != sha256_file(source / "panel.csv")
                or sha256_file(root / "inputs/source_panel_manifest.json") != sha256_file(source / "manifest.json")
                or header.get("provenance") != provenance()
                or header.get("purpose") != "posttraining_development"
                or header.get("mode") != plan["purpose"]
                or any(sha256_file(root / relative) != expected
                       for relative, expected in header.get("immutable_files", {}).items())
                or set(header.get("immutable_files", {})) != {
                    "plan.json", "inputs/panel.csv", "inputs/source_panel_manifest.json"}):
            raise ValueError("Resume requires the same protocol, source, code and environment")
        # A terminal inventory may be stale after a hard process exit. The stable
        # header binds immutable inputs; each curve independently checks its state.
        manifest = read_json(root / "manifest.json") if (root / "manifest.json").exists() else {}
        if manifest.get("status") == "completed":
            verify_posttraining(root)
            return root
    else:
        root = new_directory(output_dir)
        (root / "inputs").mkdir()
        for name in ("panel.csv", "manifest.json"):
            target = "source_panel_manifest.json" if name == "manifest.json" else name
            shutil.copyfile(source / name, root / "inputs" / target)
        write_json(root / "plan.json", plan)
        write_json(root / "run.json", {
            "schema_version": 1, "purpose": "posttraining_development", "mode": plan["purpose"],
            "provenance": provenance(), "holdout_accessed": False,
            "immutable_files": {name: sha256_file(root / name) for name in (
                "plan.json", "inputs/panel.csv", "inputs/source_panel_manifest.json")}})
    records = [{**row, "status": "pending", "nodes": []} for row in plan["curves"]]
    if resume is not None and (root / "trials.json").exists():
        records = read_json(root / "trials.json")
        if [{k: r[k] for k in plan["curves"][i]} for i, r in enumerate(records)] != plan["curves"]:
            raise ValueError("Saved trial list changed during resume")
    weekly_tables, references, splits, weeks_by_year = {}, {}, {}, {}
    ablations, errors = [], {}
    started, interrupted = time.perf_counter(), None
    selection = {"status": "failed", "selected": {}, "purpose": plan["purpose"]}
    summaries = []
    write_json(root / "trials.json", records)
    attempt_event = begin_event(root, "retry", "development_runner_attempt")
    try:
        for year in YEARS:
            folder = root / "folds" / str(year)
            folder.mkdir(parents=True, exist_ok=True)
            split = split_posttraining(panel, year)
            splits[year] = split
            write_csv(folder / "membership.csv", split.membership)
            write_json(folder / "split.json", clean(split.metadata))
            try:
                if resume is not None and (folder / "reference.json").exists():
                    reference = Reference.from_dict(read_json(folder / "reference.json"))
                else:
                    reference = _fit_with_accounting(root, f"{year}:A", lambda: fit_reference(split))
                    write_json(folder / "reference.json", reference.to_dict())
                if resume is not None and (folder / "supervised.json").exists():
                    control = Reference.from_dict(read_json(folder / "supervised.json"))
                else:
                    control = _fit_with_accounting(root, f"{year}:C-SUP",
                                                   lambda: fit_supervised_control(split, reference))
                    write_json(folder / "supervised.json", control.to_dict())
                references[year] = reference
                weeks_by_year[year] = weeks_from_panel(split.b, transformed_panel(split.b, reference.preprocessor))
                if len(weeks_by_year[year]) < 8:
                    raise ValueError("At least eight valid B weeks are required for sampling without replacement")
                for method, fitted in (("C-FROZEN", reference), ("C-SUP", control)):
                    _node(root, f"folds/{year}/{method}", split.validation, fitted, fitted.policy, 0)
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                errors[str(year)] = _record_error(exc)
                if hasattr(exc, "selection"):
                    write_json(folder / "failed_internal_selection.json", exc.selection)
        for record in records:
            year, identity = record["validation_year"], record["trial_id"]
            if str(year) in errors:
                record.update(status="failed", error=errors[str(year)])
                continue
            reference, split = references[year], splits[year]
            path = root / "curves" / identity
            if record["status"] != "completed" and record["status"] != "failed":
                record["status"] = "running"
                write_json(root / "trials.json", records)
                result = run_curve(reference.policy, weeks_by_year[year], _config(record, plan["purpose"]),
                                   record["seed"], path, resume=(path / "latest.json").exists())
                record["status"] = result["status"]
                record["budget"] = result["budget"]
                record["curve_checkpoints"] = result["checkpoints"]
            record["nodes"] = []
            for point in record.get("curve_checkpoints", []):
                step = point["step"]
                if step not in record["checkpoints"]:
                    continue
                state = load_checkpoint(path / point["path"])
                policy = _check_checkpoint(state, reference, record, step, plan["purpose"])
                try:
                    node, table = _node(root, f"curves/{identity}/validation/{step}",
                                        split.validation, reference, policy, step)
                    node["checkpoint_path"] = (path / point["path"]).relative_to(root).as_posix()
                    weekly_tables[(identity, step)] = table
                except (ValueError, FloatingPointError) as exc:
                    node = {"step": step, "status": "invalid", "error": _record_error(exc)}
                record["nodes"].append(node)
            write_json(root / "trials.json", records)
        summaries, selection = summarize_candidates(plan, records, weekly_tables)
        write_json(root / "candidate_summary.json", summaries)
        write_json(root / "selection.json", selection)
        ablations = ablation_plan(selection["selected"])
        write_json(root / "ablations.json", ablations)
        for record in ablations:
            if record["status"] == "blocked_no_winner":
                continue
            year, identity = record["validation_year"], record["trial_id"]
            reference, split = references[year], splits[year]
            path = root / "ablations" / identity
            result = run_curve(reference.policy, weeks_by_year[year],
                               _config(record, "teaching" if teaching else "ablation"),
                               record["seed"], path, resume=(path / "latest.json").exists())
            record.update(status="evaluating", budget=result["budget"], nodes=[])
            try:
                for point in result["checkpoints"]:
                    if point["step"] != record["max_steps"]:
                        continue
                    state = load_checkpoint(path / point["path"])
                    policy = _check_checkpoint(state, reference, record, point["step"],
                                               "teaching" if teaching else "ablation")
                    node, _ = _node(root, f"ablations/{identity}/validation", split.validation,
                                    reference, policy, point["step"])
                    node["checkpoint_path"] = (path / point["path"]).relative_to(root).as_posix()
                    record["nodes"].append(node)
                record["status"] = ("completed" if result["status"] == "completed" and
                                    len(record["nodes"]) == 1 else "failed")
            except (ValueError, OSError, RuntimeError, FloatingPointError) as exc:
                record.update(status="failed", error=_record_error(exc))
            write_json(root / "ablations.json", ablations)
    except KeyboardInterrupt as exc:
        interrupted = exc
    except (ValueError, OSError, RuntimeError, FloatingPointError) as exc:
        errors["run"] = _record_error(exc)
    finally:
        _sync_curve_costs(root, records, "curves")
        _sync_curve_costs(root, ablations, "ablations")
        summaries, selection = summarize_candidates(plan, records, weekly_tables)
        end_event(root, attempt_event, 0, {"outcome": "interrupted" if interrupted else "reported",
                                         "training_costs": "recorded_by_curve_ledgers"})
        write_json(root / "trials.json", records)
        write_json(root / "candidate_summary.json", summaries)
        write_json(root / "selection.json", selection)
        write_json(root / "ablations.json", ablations)
        write_json(root / "failures.json", errors)
        complete = (selection["status"] == "completed" and len(ablations) == 18 and not errors
                    and all(r["status"] == "completed" and len(r.get("nodes", [])) == 1 for r in ablations))
        resources = _resources(root, records + ablations)
        finish_manifest(root, "posttraining_development",
                        "interrupted" if interrupted else "completed" if complete else "failed",
                        mode=plan["purpose"], synthetic=source_manifest.get("synthetic") is True,
                        provenance=provenance(), elapsed_seconds=time.perf_counter() - started,
                        resources=resources,
                        validation_rank_ic_calls=(resources["validation_rank_ic_calls_known"]
                                                  if resources["all_calls_known"] else None),
                        joint_protocol_frozen=False, final_models_fitted=False)
    if interrupted:
        raise interrupted
    return root


def _verify_node(root, node, rows, reference, policy):
    predictions = _read_predictions(bound_path(root, node["predictions_path"]))
    expected = _predictions(rows, reference, policy)
    if predictions.row_id.tolist() != expected.row_id.tolist():
        raise ValueError("Saved prediction keys differ from the complete validation panel")
    for field in ("score_norm", "y_pred_return"):
        if not np.allclose(predictions[field], expected[field], atol=1e-12, rtol=1e-12, equal_nan=True):
            raise ValueError("Saved predictions differ from restored checkpoint")
    table = _weekly(rows, predictions)
    stored = read_json(bound_path(root, node["weekly_path"]))
    actual = clean(table.to_dict("records"))
    if actual != stored:
        raise ValueError("Saved weekly metrics differ from recomputed predictions")
    common = table.common_rank_eligible
    valid = bool(common.any() and np.isfinite(table.loc[common, "rank_ic"]).all())
    if node["status"] != ("valid" if valid else "invalid"):
        raise ValueError("Candidate-node eligibility disagrees with recomputed metrics")
    return table


def verify_posttraining(path):
    """Reconstruct the complete selection from checkpoint predictions, without fit."""
    root = Path(path).resolve()
    manifest = verify_manifest(root, "posttraining_development")
    bound_path(root, "cost_ledger.json")
    plan = read_json(root / "plan.json")
    if plan != posttraining_plan(teaching=manifest.get("mode") == "teaching"):
        raise ValueError("Development plan differs from the registered grid")
    if plan["purpose"] == "teaching" and manifest.get("synthetic") is not True:
        raise ValueError("Teaching results must remain explicitly synthetic")
    panel = read_panel_copy(root)
    records, tables, cache = read_json(root / "trials.json"), {}, {}
    for row in records:
        year = row["validation_year"]
        latest = root / "curves" / row["trial_id"] / "latest.json"
        if latest.exists():
            state = load_checkpoint(bound_path(root, latest.relative_to(root).as_posix()))
            if (row.get("budget") != state["budget"]
                    or row.get("curve_checkpoints") != state["checkpoints"]
                    or state["seed"] != row["seed"]
                    or state["config"] != _config(row, plan["purpose"]).to_dict()):
                raise ValueError("Trial accounting or configuration differs from its curve checkpoint")
        elif row.get("budget") or row.get("nodes"):
            raise ValueError("A trial with work must retain its latest curve checkpoint")
        if row.get("nodes") and year not in cache:
            split = split_posttraining(panel, year)
            folder = root / "folds" / str(year)
            if read_json(folder / "split.json") != clean(split.metadata):
                raise ValueError("Saved split semantics differ from current implementation")
            if (folder / "membership.csv").read_text() != split.membership.to_csv(
                    index=False, float_format="%.17g", lineterminator="\n"):
                raise ValueError("Saved membership differs from source-panel boundaries")
            reference = Reference.from_dict(read_json(folder / "reference.json"))
            cache[year] = (split, reference)
            for method, control in (("C-FROZEN", reference), ("C-SUP", Reference.from_dict(
                    read_json(folder / "supervised.json")))):
                prefix = f"folds/{year}/{method}"
                actual_predictions = _read_predictions(bound_path(root, prefix + "/predictions.csv"))
                actual_weekly = _weekly(split.validation, actual_predictions)
                common = actual_weekly.common_rank_eligible
                valid = bool(common.any() and np.isfinite(actual_weekly.loc[common, "rank_ic"]).all())
                _verify_node(root, {"predictions_path": prefix + "/predictions.csv",
                                    "weekly_path": prefix + "/weekly.json",
                                    "status": "valid" if valid else "invalid"},
                             split.validation, control, control.policy)
        for node in row.get("nodes", []):
            if "predictions_path" not in node:
                if node["status"] == "valid":
                    raise ValueError("Valid node has no retained predictions")
                continue
            split, reference = cache[year]
            state = load_checkpoint(bound_path(root, node["checkpoint_path"]))
            policy = _check_checkpoint(state, reference, row, node["step"], plan["purpose"])
            tables[(row["trial_id"], node["step"])] = _verify_node(
                root, node, split.validation, reference, policy)
    summary, selection = summarize_candidates(plan, records, tables)
    # An interrupted run may not yet have reached selection; it remains auditable,
    # but can never supply a final-fit winner.
    if manifest["status"] != "interrupted":
        if read_json(root / "candidate_summary.json") != summary or read_json(root / "selection.json") != selection:
            raise ValueError("Selection differs from all-fold, all-seed candidate reconstruction")
    if manifest["status"] == "completed":
        ablations = read_json(root / "ablations.json")
        expected = ablation_plan(selection["selected"])
        if len(ablations) != 18 or selection["status"] != "completed":
            raise ValueError("Incomplete completed development artifact")
        for row, planned in zip(ablations, expected):
            if any(row[k] != value for k, value in planned.items() if k != "status"):
                raise ValueError("Ablation changed a selected setting or budget")
            if row["status"] != "completed" or len(row.get("nodes", [])) != 1:
                raise ValueError("Missing required ablation endpoint")
            split, reference = cache[row["validation_year"]]
            node = row["nodes"][0]
            policy = _check_checkpoint(load_checkpoint(bound_path(root, node["checkpoint_path"])),
                                       reference, row, node["step"],
                                       "teaching" if plan["purpose"] == "teaching" else "ablation")
            _verify_node(root, node, split.validation, reference, policy)
    if manifest.get("resources") != _resources(root, records + read_json(root / "ablations.json")):
        raise ValueError("Retained resource accounting differs from its ledger")
    return manifest


def fit_final_posttraining(validation_path, output_dir="artifacts/posttraining_final"):
    """Fit final A/B development data; this grants no access to the test period."""
    source = Path(validation_path).resolve()
    verified = verify_posttraining(source)
    if verified["status"] != "completed":
        raise ValueError("Final post-training requires complete verified development selection and ablations")
    if Path(output_dir).resolve().is_relative_to(source):
        raise ValueError("Final outputs must be outside the development input")
    selection = read_json(source / "selection.json")
    if set(selection["selected"]) != set(METHODS):
        raise ValueError("All three methods need globally selected configurations")
    panel = read_panel_copy(source)
    split = split_posttraining(panel, None)
    root = new_directory(output_dir)
    (root / "inputs").mkdir()
    for name in ("panel.csv", "source_panel_manifest.json"):
        shutil.copyfile(source / "inputs" / name, root / "inputs" / name)
    shutil.copyfile(source / "selection.json", root / "inputs/selection.json")
    shutil.copyfile(source / "manifest.json", root / "inputs/source_validation_manifest.json")
    write_csv(root / "membership.csv", split.membership)
    write_json(root / "split.json", clean(split.metadata))
    models = [{"model_id": method, "method": method, "seed": None, "status": "pending"}
              for method in CONTROLS]
    models += [{"model_id": f"{method}-{seed}", "method": method, "seed": seed, "status": "pending"}
               for method in METHODS for seed in FINAL_SEEDS]
    write_json(root / "models.json", models)
    interrupted = None
    try:
        reference = _fit_with_accounting(root, "final:A", lambda: fit_reference(split))
        supervised = _fit_with_accounting(root, "final:C-SUP", lambda: fit_supervised_control(split, reference))
        write_json(root / "reference.json", reference.to_dict())
        write_json(root / "supervised.json", supervised.to_dict())
        weeks = weeks_from_panel(split.b, transformed_panel(split.b, reference.preprocessor))
        for record in models:
            method, identity = record["method"], record["model_id"]
            record["status"] = "running"
            write_json(root / "models.json", models)
            try:
                active_reference = supervised if method == "C-SUP" else reference
                policy = active_reference.policy
                config = None
                accounting = {"training_steps": 0, "training_reward_calls": 0, "training_pair_evals": 0}
                if method in METHODS:
                    chosen = selection["selected"][method]
                    row = {**chosen, "max_steps": chosen["step"], "checkpoints": [chosen["step"]],
                           "seed": record["seed"]}
                    config = _config(row, selection["purpose"])
                    curve = root / "curves" / identity
                    result = run_curve(reference.policy, weeks, config, record["seed"], curve)
                    accounting = result["budget"]
                    record["budget"] = accounting
                    if result["status"] != "completed":
                        raise ValueError("Final seed failed; it must not be replaced by another seed")
                    point = next(p for p in result["checkpoints"] if p["step"] == chosen["step"])
                    policy = _check_checkpoint(load_checkpoint(curve / point["path"]), reference,
                                               row, chosen["step"], selection["purpose"])
                metadata = {"purpose": selection["purpose"], "method": method, "seed": record["seed"],
                            "config": config.to_dict() if config else None, "budget": accounting,
                            "source_selection_sha256": sha256_file(source / "selection.json"),
                            "validation_year": None, "holdout_accessed": False,
                            "joint_protocol_frozen": False}
                path = save_policy(root / "models" / identity, active_reference, policy, metadata)
                raw = split.c_sup.loc[split.c_sup.eligible, list(FEATURE_GROUPS["F3"])]
                transformed = active_reference.preprocessor.transform(raw, model="ridge").to_numpy()
                expected = policy.predict_returns(transformed)
                restored = load_policy(path).predict_returns(raw)
                if not np.allclose(restored, expected, atol=1e-12, rtol=1e-12):
                    raise ValueError("Final policy roundtrip exceeds same-environment tolerance")
                record.update(status="completed", path=Path(path).relative_to(root).as_posix(),
                              budget=accounting, max_abs_error=float(np.max(np.abs(expected - restored))) if len(raw) else 0.)
            except (ValueError, RuntimeError, FloatingPointError, OSError) as exc:
                record.update(status="failed", error=_record_error(exc))
            write_json(root / "models.json", models)
    except KeyboardInterrupt as exc:
        interrupted = exc
    except (ValueError, RuntimeError, FloatingPointError, OSError) as exc:
        write_json(root / "failure.json", _record_error(exc))
        if hasattr(exc, "selection"):
            write_json(root / "failed_internal_selection.json", exc.selection)
    finally:
        _sync_curve_costs(root, models, "curves", identity_key="model_id")
        write_json(root / "models.json", models)
        complete = all(row["status"] == "completed" for row in models)
        finish_manifest(root, "posttraining_final",
                        "interrupted" if interrupted else "completed" if complete else "failed",
                        mode=selection["purpose"], synthetic=verified["synthetic"], provenance=provenance(),
                        source_validation_manifest_sha256=sha256_file(source / "manifest.json"),
                        source_selection_sha256=sha256_file(source / "selection.json"),
                        final_models_fitted=complete, joint_protocol_frozen=False,
                        resources=_resources(root, models))
        if complete:
            for path in root.rglob("*"):
                if path.is_file():
                    path.chmod(0o444)
    if interrupted:
        raise interrupted
    return root


def verify_final_posttraining(path):
    root = Path(path).resolve()
    manifest = verify_manifest(root, "posttraining_final")
    bound_path(root, "cost_ledger.json")
    if sha256_file(root / "inputs/source_validation_manifest.json") != manifest.get("source_validation_manifest_sha256"):
        raise ValueError("Source validation manifest binding differs")
    if sha256_file(root / "inputs/selection.json") != manifest.get("source_selection_sha256"):
        raise ValueError("Final selection binding differs")
    source = read_json(root / "inputs/source_validation_manifest.json")
    selection = read_json(root / "inputs/selection.json")
    if (source.get("purpose") != "posttraining_development" or source.get("status") != "completed"
            or source.get("files", {}).get("selection.json") != manifest["source_selection_sha256"]
            or selection.get("status") != "completed" or set(selection.get("selected", {})) != set(METHODS)
            or source.get("mode") != manifest.get("mode") or selection.get("purpose") != manifest.get("mode")):
        raise ValueError("Final package does not bind a complete matching development selection")
    for relative in ("inputs/panel.csv", "inputs/source_panel_manifest.json"):
        if source.get("files", {}).get(relative) != sha256_file(root / relative):
            raise ValueError("Final input panel is not the verified development selection's source")
    split = split_posttraining(read_panel_copy(root), None)
    if clean(split.metadata) != read_json(root / "split.json"):
        raise ValueError("Final A/B split disagrees with recorded source")
    if (root / "membership.csv").read_text() != split.membership.to_csv(
            index=False, float_format="%.17g", lineterminator="\n"):
        raise ValueError("Final membership differs from the complete development source")
    models = read_json(root / "models.json")
    expected = {(m, None) for m in CONTROLS} | {(m, s) for m in METHODS for s in FINAL_SEEDS}
    if len(models) != 17 or {(r["method"], r["seed"]) for r in models} != expected:
        raise ValueError("Final package needs two deterministic controls and all fifteen random fits")
    if manifest.get("resources") != _resources(root, models):
        raise ValueError("Final resource accounting differs from retained ledger")
    if manifest["status"] == "completed":
        if manifest.get("final_models_fitted") is not True or any(r["status"] != "completed" for r in models):
            raise ValueError("Incomplete final-model package")
        references = {"A": Reference.from_dict(read_json(root / "reference.json")),
                      "C-SUP": Reference.from_dict(read_json(root / "supervised.json"))}
        if references["A"].preprocessor.to_dict() != references["C-SUP"].preprocessor.to_dict():
            raise ValueError("Final supervised control changed the frozen A preprocessing")
        for record in models:
            relative = record["path"]
            expected_path = "models/" + record["model_id"]
            if relative != expected_path or record["model_id"] != (
                    record["method"] if record["seed"] is None else f"{record['method']}-{record['seed']}"):
                raise ValueError("Final predictor path differs from its registered identity")
            verify_policy(root / relative)
            # Model metadata is retained inside the versioned policy package.
            restored = load_policy(root / record["path"])
            metadata = restored.metadata
            if (metadata["method"] != record["method"] or metadata["seed"] != record["seed"]
                    or metadata["purpose"] != manifest["mode"]
                    or metadata["budget"] != record["budget"]
                    or metadata["source_selection_sha256"] != manifest["source_selection_sha256"]
                    or restored.reference.to_dict() != references[
                        "C-SUP" if record["method"] == "C-SUP" else "A"].to_dict()):
                raise ValueError("Final policy identity differs from complete model inventory")
            if record["method"] in METHODS:
                selected = selection["selected"][record["method"]]
                config = metadata["config"]
                if any(config[k] != selected[k] for k in ("method", "learning_rate", "beta_kl")) or config["max_steps"] != selected["step"]:
                    raise ValueError("Final policy does not use the globally selected settings")
    return manifest


PREDICTION_COLUMNS = ["row_id", "signal_session", "ticker", "specification", "seed",
                      "score_norm", "y_pred_return", "eligible", "status"]


def predict_posttraining(models_path, panel_path, output_dir="artifacts/posttraining_predictions"):
    """Restore the seventeen frozen predictors on a development-only input panel."""
    source = Path(models_path).resolve()
    verified = verify_final_posttraining(source)
    if verified["status"] != "completed":
        raise ValueError("Frozen inference requires a complete final post-training package")
    panel, panel_manifest = panel_input(panel_path)
    for protected in (source, Path(panel_path).resolve()):
        if Path(output_dir).resolve().is_relative_to(protected):
            raise ValueError("Prediction output must be outside input artifacts")
    frames, models = [], read_json(source / "models.json")
    eligible = panel.eligible.to_numpy(dtype=bool)
    raw = panel.loc[panel.eligible, list(FEATURE_GROUPS["F3"])]
    for item in models:
        fitted = load_policy(source / item["path"])
        scores, returns = np.full(len(panel), np.nan), np.full(len(panel), np.nan)
        scores[eligible] = fitted.predict_scores(raw)
        returns[eligible] = fitted.predict_returns(raw)
        frames.append(pd.DataFrame({"row_id": panel.row_id, "signal_session": panel.signal_session,
                                    "ticker": panel.ticker, "specification": item["method"], "seed": item["seed"],
                                    "score_norm": scores, "y_pred_return": returns, "eligible": eligible,
                                    "status": np.where(eligible, "ok", "signal_ineligible")}))
    root = new_directory(output_dir)
    (root / "inputs").mkdir()
    for name, target in (("panel.csv", "panel.csv"), ("manifest.json", "source_panel_manifest.json")):
        shutil.copyfile(Path(panel_path) / name, root / "inputs" / target)
    # Retain the small immutable predictors so verification works in a new checkout.
    for item in models:
        shutil.copytree(source / item["path"], root / "models" / item["model_id"])
    write_json(root / "models.json", models)
    shutil.copyfile(source / "manifest.json", root / "inputs/source_models_manifest.json")
    write_csv(root / "predictions.csv", pd.concat(frames, ignore_index=True)[PREDICTION_COLUMNS])
    write_json(root / "policies.json", {"rank_ic": "score_norm", "mse": "y_pred_return",
                                       "mae": "y_pred_return", "deterministic_seed": None,
                                       "ensemble": False, "metrics_computed": False})
    finish_manifest(root, "posttraining_predictions", "completed", mode=verified["mode"],
                    synthetic=panel_manifest.get("synthetic") is True, models_fitted=False,
                    metrics_computed=False, panel_rows=len(panel), prediction_rows=len(panel) * 17,
                    source_models_manifest_sha256=sha256_file(source / "manifest.json"))
    for path in root.rglob("*"):
        if path.is_file():
            path.chmod(0o444)
    return root


def verify_posttraining_predictions(path):
    root = Path(path).resolve()
    manifest = verify_manifest(root, "posttraining_predictions")
    if (manifest.get("status") != "completed" or manifest.get("models_fitted") is not False
            or manifest.get("metrics_computed") is not False):
        raise ValueError("Expected a completed frozen-prediction package")
    if sha256_file(root / "inputs/source_models_manifest.json") != manifest.get("source_models_manifest_sha256"):
        raise ValueError("Prediction source model manifest binding differs")
    source = read_json(root / "inputs/source_models_manifest.json")
    if (source.get("purpose") != "posttraining_final" or source.get("status") != "completed"
            or source.get("mode") != manifest.get("mode") or source.get("holdout_accessed") is not False):
        raise ValueError("Predictions must bind a complete final model package of the same mode")
    expected_policy = {"rank_ic": "score_norm", "mse": "y_pred_return", "mae": "y_pred_return",
                       "deterministic_seed": None, "ensemble": False, "metrics_computed": False}
    if read_json(root / "policies.json") != expected_policy:
        raise ValueError("Prediction metric units or deterministic seed policy differ")
    panel = read_panel_copy(root)
    models = read_json(root / "models.json")
    expected_ids = {(m, None) for m in CONTROLS} | {(m, s) for m in METHODS for s in FINAL_SEEDS}
    if len(models) != 17 or {(r["method"], r["seed"]) for r in models} != expected_ids:
        raise ValueError("Prediction methods/seeds differ from the final inventory")
    if source.get("files", {}).get("models.json") != sha256_file(root / "models.json"):
        raise ValueError("Prediction inventory differs from its final model source")
    frame = _read_predictions(root / "predictions.csv")
    if list(frame) != PREDICTION_COLUMNS or len(frame) != len(panel) * len(models):
        raise ValueError("Invalid extension prediction schema or row count")
    if manifest.get("panel_rows") != len(panel) or manifest.get("prediction_rows") != len(frame):
        raise ValueError("Prediction row accounting differs from retained inputs")
    eligible = panel.eligible.to_numpy(dtype=bool)
    raw = panel.loc[panel.eligible, list(FEATURE_GROUPS["F3"])]
    for i, item in enumerate(models):
        part = frame.iloc[i * len(panel):(i + 1) * len(panel)]
        identity = item["method"] if item["seed"] is None else f"{item['method']}-{item['seed']}"
        if item["model_id"] != identity or item["path"] != "models/" + identity:
            raise ValueError("Prediction model path differs from its registered identity")
        model_root = root / "models" / item["model_id"]
        for member in model_root.rglob("*"):
            if member.is_file() and source.get("files", {}).get(member.relative_to(root).as_posix()) != sha256_file(member):
                raise ValueError("Copied predictor differs from its bound final model source")
        fitted = load_policy(model_root)
        if (fitted.metadata["method"] != item["method"] or fitted.metadata["seed"] != item["seed"]
                or fitted.metadata["purpose"] != manifest["mode"]):
            raise ValueError("Copied predictor identity differs from its output specification")
        seed_ok = part.seed.isna().all() if item["seed"] is None else part.seed.eq(item["seed"]).all()
        if (part.row_id.tolist() != panel.row_id.tolist() or part.ticker.tolist() != panel.ticker.tolist()
                or not np.array_equal(pd.to_datetime(part.signal_session).to_numpy(), panel.signal_session.to_numpy())
                or not part.specification.eq(item["method"]).all() or not seed_ok
                or not np.array_equal(part.eligible.to_numpy(), eligible)
                or not np.array_equal(part.status.to_numpy(), np.where(eligible, "ok", "signal_ineligible"))):
            raise ValueError("Prediction identifiers or eligibility differ from the retained panel")
        for field, values in (("score_norm", fitted.predict_scores(raw)),
                              ("y_pred_return", fitted.predict_returns(raw))):
            observed = part[field].to_numpy(dtype=float)
            if (not np.isnan(observed[~eligible]).all()
                    or not np.allclose(observed[eligible], values, atol=1e-12, rtol=1e-12)):
                raise ValueError("Frozen predictions differ from restored policies")
    return manifest
