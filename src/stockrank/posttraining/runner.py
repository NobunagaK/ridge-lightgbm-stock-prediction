"""Complete registered development search, auditable selection and final A/B fitting.

No entry here acquires prices or opens a test-period panel. Teaching reductions
retain all candidate identities but cannot be relabelled as research selections.
"""

from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from stockrank.data import sha256_file
from stockrank.features import FEATURE_GROUPS
from stockrank.metrics import evaluate_predictions
from stockrank.posttraining.artifacts import (
    bound_path, clean, finish_manifest, new_directory, panel_input, provenance, read_json,
    copy_panel_inputs, copy_retained_panel_inputs, panel_copy_provenance, read_panel_copy,
    verify_manifest, write_csv, write_json,
)
from stockrank.posttraining.initialization import (
    Reference, fit_reference, fit_supervised_control, transformed_panel, verify_reference,
)
from stockrank.posttraining.ledger import begin_event, end_event, read_ledger
from stockrank.posttraining.measurement import RunMeasurement, runtime_summary
from stockrank.posttraining.persistence import load_policy, save_policy, verify_policy
from stockrank.posttraining.policy import LinearPolicy
from stockrank.posttraining.protocol import (
    CONTROLS, DEVELOPMENT_SEEDS, FINAL_SEEDS, METHODS, TIE_TOLERANCE, YEARS,
    ablation_plan, budget, configurations, posttraining_plan, steps,
)
from stockrank.posttraining.rewards import weeks_from_panel
from stockrank.posttraining.splits import split_posttraining
from stockrank.posttraining.trainer import (
    CurveConfig, curve_input_fingerprint, load_checkpoint, read_curve_state, run_curve,
)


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
    return evaluate_predictions(rows, predictions.score_norm.to_numpy(),
                                return_predictions=predictions.y_pred_return.to_numpy())


def _evaluation(weekly):
    common = weekly.loc[weekly.common_rank_eligible]
    bad = common.loc[~np.isfinite(common.rank_ic.to_numpy(dtype=float))]
    reasons = {str(k): int(v) for k, v in bad.rank_status.value_counts().items()}
    if common.empty:
        reasons["no_common_weeks"] = 1
    return {"status": "invalid" if reasons else "valid", "common_weeks": len(common),
            "invalid_common_weeks": len(bad), "reasons": reasons}


def _require_origin(mode, source):
    if mode not in {"teaching", "research"} or source.get("synthetic") is not (mode == "teaching"):
        raise ValueError("Teaching requires synthetic provenance and research requires verified market provenance")


def _input_paths(root):
    paths = ["inputs/panel.csv", "inputs/source_panel_manifest.json"]
    if (root / "inputs/source_snapshot_manifest.json").exists():
        paths.append("inputs/source_snapshot_manifest.json")
    return paths


def _references(folder, split):
    """Bind retained coefficients and their selection records before using either role."""
    reference = supervised = None
    if (folder / "reference.json").exists():
        reference = Reference.from_dict(read_json(folder / "reference.json"))
        verify_reference(reference, split, role="A_reference")
    if (folder / "supervised.json").exists():
        if reference is None:
            raise ValueError("Retained C-SUP requires its A reference")
        supervised = Reference.from_dict(read_json(folder / "supervised.json"))
        verify_reference(supervised, split, role="C_SUP", a_reference=reference)
    return reference, supervised


def _verify_split(folder, split, *, legacy=False):
    metadata = read_json(folder / "split.json")
    expected = clean(split.metadata)
    membership = split.membership
    if legacy:
        prefixes = ("a_internal_train_", "a_internal_validation_",
                    "c_sup_internal_train_", "c_sup_internal_validation_")
        expected = {k: v for k, v in expected.items() if not k.startswith(prefixes) or k.endswith("_year")}
        membership = membership[[c for c in membership if not c.startswith(prefixes)]]
    if metadata != expected or (folder / "membership.csv").read_text() != membership.to_csv(
            index=False, float_format="%.17g", lineterminator="\n"):
        raise ValueError("Saved split membership or boundaries differ from source panel")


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
    calls = int(weekly.rank_status.eq("ok").sum())
    end_event(root, event, calls, {"outcome": "evaluated", "step": step})
    evaluation = _evaluation(weekly)
    valid = evaluation["status"] == "valid"
    write_csv(folder / "predictions.csv", predictions)
    write_json(folder / "weekly.json", clean(weekly.to_dict("records")))
    return {"step": step, "status": evaluation["status"], "evaluation": evaluation,
            "reason": None if valid else "no_common_weeks_or_constant_prediction",
            "predictions_path": (Path(relative) / "predictions.csv").as_posix(),
            "weekly_path": (Path(relative) / "weekly.json").as_posix(),
            "validation_rank_ic_calls": calls}, weekly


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


def _ablation_status(training_status, nodes):
    if training_status != "completed" or len(nodes) != 1:
        return "failed"
    return "completed" if nodes[0]["status"] == "valid" else "invalid_evaluation"


def _accounted_curve(record, *args, **kwargs):
    try:
        return run_curve(*args, **kwargs)
    except BaseException as exc:
        state = getattr(exc, "curve_state", None)
        if state is not None:
            record.update(budget=state["budget"], curve_checkpoints=state["checkpoints"],
                          curve_timing=state.get("timing", {}), training_status=state["status"],
                          cost_generation=state.get("generation", 0))
            if getattr(exc, "curve_state_durable", True) is False:
                record["unpublished_cost_receipt"] = True
        raise


def _resources(root, records, *, legacy=False):
    ledger = read_ledger(root)
    summary = {key: value for key, value in ledger.items() if key != "events"}
    summary["training"] = {key: sum(r.get("budget", {}).get(key, 0) for r in records)
                           for key in ("training_steps", "training_reward_calls", "training_pair_evals",
                                       "actual_reward_calls", "actual_pair_evals")}
    summary["training_unknown_events"] = sum(r.get("budget", {}).get("retry_overhead", {}).get(
        "unknown_events", 0) for r in records)
    if not legacy:
        summary["ledger_calls_known"] = summary["all_calls_known"]
        summary["training_actual_costs_complete"] = all(
            r.get("budget", {}).get("actual_costs_complete", True)
            and r.get("training_status", r.get("status")) != "running"
            and not r.get("checkpoint_error") for r in records)
        summary["all_calls_known"] &= summary["training_actual_costs_complete"]
        curve_diagnostic = sum(r.get("budget", {}).get("diagnostic_calls", 0) for r in records)
        summary["curve_diagnostic_rank_ic_calls_known"] = curve_diagnostic
        summary["diagnostic_rank_ic_calls_known"] += curve_diagnostic
        summary["curve_phase_seconds_known"] = {
            k: sum(r.get("curve_timing", {}).get(k, 0.) for r in records)
            for k in ("training_seconds", "diagnostic_seconds")}
    return summary


def _verify_resources(root, records, manifest):
    if manifest.get("resources") != _resources(root, records, legacy=manifest.get("review_version") != 2):
        raise ValueError("Resource accounting differs from retained ledger")


def _verify_runtime(root, manifest):
    if manifest.get("review_version") == 2:
        runtime = runtime_summary(root)
        if (not runtime["attempt_count"] or manifest.get("runtime") != runtime
                or manifest.get("elapsed_seconds") != runtime["elapsed_seconds"]):
            raise ValueError("Runtime summary differs from retained attempt measurements")


def _sync_curve_costs(root, records, directory, *, identity_key="trial_id"):
    """Include work committed by a curve even when it raised before returning."""
    for record in records:
        path = root / directory / record[identity_key] / "latest.json"
        if not path.exists() and not (path.parent / "interruption.json").exists():
            continue
        try:
            state = read_curve_state(path.parent)
            if record.get("cost_generation", -1) > state.get("generation", 0):
                record["status"] = record["training_status"]
                continue
            record["curve_timing"] = state.get("timing", {})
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


def run_posttraining(panel_path, output_dir="artifacts/posttraining", *, teaching=False, resume=None,
                     source_snapshot=None):
    """Execute all registered development curves and selected-budget ablations."""
    timing = RunMeasurement()
    panel, source_manifest = timing.call("data_loading", panel_input, panel_path, source_snapshot=source_snapshot)
    _require_origin("teaching" if teaching else "research", source_manifest)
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
                or panel_copy_provenance(root) != source_manifest
                or set(header.get("immutable_files", {})) != {"plan.json", *_input_paths(root)}):
            raise ValueError("Resume requires the same protocol, source, code and environment")
        # A terminal inventory may be stale after a hard process exit. The stable
        # header binds immutable inputs; each curve independently checks its state.
        manifest = read_json(root / "manifest.json") if (root / "manifest.json").exists() else {}
        if manifest.get("status") == "completed":
            verify_posttraining(root)
            return root
    else:
        root = new_directory(output_dir)
        copy_panel_inputs(source, root / "inputs", source_snapshot=source_snapshot)
        write_json(root / "plan.json", plan)
        write_json(root / "run.json", {
            "schema_version": 1, "review_version": 2, "purpose": "posttraining_development", "mode": plan["purpose"],
            "provenance": provenance(), "holdout_accessed": False,
            "immutable_files": {name: sha256_file(root / name) for name in ["plan.json", *_input_paths(root)]}})
    records = [{**row, "status": "pending", "nodes": []} for row in plan["curves"]]
    if resume is not None and (root / "trials.json").exists():
        records = read_json(root / "trials.json")
        if [{k: r[k] for k in plan["curves"][i]} for i, r in enumerate(records)] != plan["curves"]:
            raise ValueError("Saved trial list changed during resume")
    weekly_tables, references, splits, weeks_by_year = {}, {}, {}, {}
    ablations, errors = [], {}
    retained = {}
    if resume is not None:
        for year in YEARS:
            folder = root / "folds" / str(year)
            if folder.exists():
                split = timing.call("data_preparation", split_posttraining, panel, year)
                retained[year] = (split, *_references(folder, split))
    if resume is not None:
        ablations = read_json(root / "ablations.json") if (root / "ablations.json").exists() else []
        if any(r.get("unpublished_cost_receipt") for r in records + ablations):
            raise ValueError("Cannot resume past known paid work without its recoverable curve state")
    timing.attach(root)
    interrupted = None
    selection = {"status": "failed", "selected": {}, "purpose": plan["purpose"]}
    summaries = []
    write_json(root / "trials.json", records)
    attempt_event = begin_event(root, "retry", "development_runner_attempt")
    try:
        for year in YEARS:
            folder = root / "folds" / str(year)
            folder.mkdir(parents=True, exist_ok=True)
            if year in retained:
                split, reference, control = retained[year]
            else:
                split = timing.call("data_preparation", split_posttraining, panel, year)
                reference = control = None
            splits[year] = split
            write_csv(folder / "membership.csv", split.membership)
            write_json(folder / "split.json", clean(split.metadata))
            try:
                if reference is None:
                    reference = timing.call("initialization", _fit_with_accounting, root, f"{year}:A",
                                            lambda: fit_reference(split))
                    write_json(folder / "reference.json", reference.to_dict())
                if control is None:
                    control = timing.call("initialization", _fit_with_accounting, root, f"{year}:C-SUP",
                                          lambda: fit_supervised_control(split, reference))
                    write_json(folder / "supervised.json", control.to_dict())
                references[year] = reference
                weeks_by_year[year] = weeks_from_panel(split.b, transformed_panel(split.b, reference.preprocessor))
                if len(weeks_by_year[year]) < 8:
                    raise ValueError("At least eight valid B weeks are required for sampling without replacement")
                for method, fitted in (("C-FROZEN", reference), ("C-SUP", control)):
                    timing.call("validation", _node, root, f"folds/{year}/{method}", split.validation, fitted, fitted.policy, 0)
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
                result = timing.call(
                    "curve_execution", _accounted_curve, record, reference.policy, weeks_by_year[year],
                    _config(record, plan["purpose"]), record["seed"], path,
                    resume=any((path / n).exists() for n in ("latest.json", "interruption.json")))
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
                    node, table = timing.call("validation", _node, root, f"curves/{identity}/validation/{step}",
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
        planned_ablations = ablation_plan(selection["selected"])
        if ablations:
            if (len(ablations) != len(planned_ablations) or any(
                    any(saved.get(key) != value for key, value in planned.items() if key != "status")
                    for saved, planned in zip(ablations, planned_ablations))):
                raise ValueError("Resumed ablation settings differ from retained paid work")
        else:
            ablations = planned_ablations
        write_json(root / "ablations.json", ablations)
        for record in ablations:
            if record["status"] == "blocked_no_winner":
                continue
            year, identity = record["validation_year"], record["trial_id"]
            reference, split = references[year], splits[year]
            path = root / "ablations" / identity
            record["status"] = "running"
            result = timing.call("curve_execution", _accounted_curve, record, reference.policy, weeks_by_year[year],
                               _config(record, "teaching" if teaching else "ablation"),
                               record["seed"], path, resume=any((path / n).exists() for n in ("latest.json", "interruption.json")))
            record.update(status="evaluating", training_status=result["status"], budget=result["budget"], nodes=[])
            try:
                for point in result["checkpoints"]:
                    if point["step"] != record["max_steps"]:
                        continue
                    state = load_checkpoint(path / point["path"])
                    policy = _check_checkpoint(state, reference, record, point["step"],
                                               "teaching" if teaching else "ablation")
                    node, _ = timing.call("validation", _node, root, f"ablations/{identity}/validation", split.validation,
                                    reference, policy, point["step"])
                    node["checkpoint_path"] = (path / point["path"]).relative_to(root).as_posix()
                    record["nodes"].append(node)
                record["status"] = _ablation_status(result["status"], record["nodes"])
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
                    and all(r["status"] in {"completed", "invalid_evaluation"} and len(r.get("nodes", [])) == 1
                            for r in ablations))
        resources = _resources(root, records + ablations)
        status = "interrupted" if interrupted else "completed" if complete else "failed"
        timing.save(status)
        runtime = runtime_summary(root)
        finish_manifest(root, "posttraining_development", status, review_version=2,
                        mode=plan["purpose"], synthetic=source_manifest.get("synthetic") is True,
                        provenance=provenance(), elapsed_seconds=runtime["elapsed_seconds"], runtime=runtime,
                        ablations_invalid_evaluation=sum(r["status"] == "invalid_evaluation" for r in ablations),
                        resources=resources,
                        validation_rank_ic_calls=(resources["validation_rank_ic_calls_known"]
                                                  if not any(resources["unknown_events_by_kind"][k]
                                                             for k in ("internal_validation", "validation")) else None),
                        joint_protocol_frozen=False, final_models_fitted=False)
    if interrupted:
        raise interrupted
    return root


def _verify_node(root, node, rows, reference, policy, *, detailed=False, manifest=None):
    predictions = _read_predictions(bound_path(root, node["predictions_path"], manifest=manifest))
    expected = _predictions(rows, reference, policy)
    if predictions.row_id.tolist() != expected.row_id.tolist():
        raise ValueError("Saved prediction keys differ from the complete validation panel")
    for field in ("score_norm", "y_pred_return"):
        if not np.allclose(predictions[field], expected[field], atol=1e-12, rtol=1e-12, equal_nan=True):
            raise ValueError("Saved predictions differ from restored checkpoint")
    table = _weekly(rows, predictions)
    stored = read_json(bound_path(root, node["weekly_path"], manifest=manifest))
    actual = clean(table.to_dict("records"))
    if actual != stored:
        raise ValueError("Saved weekly metrics differ from recomputed predictions")
    common = table.common_rank_eligible
    valid = bool(common.any() and np.isfinite(table.loc[common, "rank_ic"]).all())
    if detailed and (node.get("evaluation") != _evaluation(table)
                     or node.get("validation_rank_ic_calls") != int(table.rank_status.eq("ok").sum())):
        raise ValueError("Recorded evaluation reasons or validation calls differ from the weekly evidence")
    if node["status"] != ("valid" if valid else "invalid"):
        raise ValueError("Candidate-node eligibility disagrees with recomputed metrics")
    return table


def _bind_checkpoint_source(state, manifest):
    hashes = manifest["provenance"]["source_sha256"]
    if not state.get("source_hashes") or any(hashes.get("posttraining/" + name) != digest
            for name, digest in state["source_hashes"].items()):
        raise ValueError("Checkpoint source differs from its owning run")


def _replay_checkpoint(root, path, manifest):
    state = load_checkpoint(bound_path(root, path, manifest=manifest), replay_only=True)
    _bind_checkpoint_source(state, manifest)
    return state


def _verify_curve_record(state, row, manifest, purpose):
    _bind_checkpoint_source(state, manifest)
    if (row.get("budget") != state["budget"]
            or row.get("curve_checkpoints") != state["checkpoints"]
            or state["seed"] != row["seed"]
            or state["config"] != _config(row, purpose).to_dict()
            or (manifest.get("review_version") == 2 and
                (row.get("training_status") != state["status"] or row.get("curve_timing") != state["timing"]))):
        raise ValueError("Trial accounting or configuration differs from its curve checkpoint")


def _verify_fold_binding(state, row, purpose, cache):
    _, reference, weeks = cache[row["validation_year"]]
    if (reference is None or state["initial_policy"] != reference.policy.to_dict()
            or state["input_fingerprint"] != curve_input_fingerprint(reference.policy, weeks, _config(row, purpose))):
        raise ValueError("Curve state does not match its A reference or training B weeks")


def _endpoint_path(directory, row, node):
    expected = f"{directory}/{row['trial_id']}/checkpoints/step_{node['step']:06d}.json"
    if node["checkpoint_path"] != expected:
        raise ValueError("Evaluation references a checkpoint outside its registered curve")
    return expected


def verify_posttraining(path):
    """Reconstruct the complete selection from checkpoint predictions, without fit."""
    root = Path(path).resolve()
    manifest = verify_manifest(root, "posttraining_development")
    bound_path(root, "cost_ledger.json", manifest=manifest)
    plan = read_json(root / "plan.json")
    if plan != posttraining_plan(teaching=manifest.get("mode") == "teaching"):
        raise ValueError("Development plan differs from the registered grid")
    if plan["purpose"] == "teaching" and manifest.get("synthetic") is not True:
        raise ValueError("Teaching results must remain explicitly synthetic")
    panel = read_panel_copy(root)
    current = manifest.get("review_version") == 2
    header = read_json(root / "run.json")
    if (header.get("provenance") != manifest.get("provenance")
            or header.get("mode") != manifest["mode"]
            or header.get("review_version") != manifest.get("review_version")
            or set(header["immutable_files"]) != {"plan.json", *_input_paths(root)}
            or any(manifest["files"].get(k) != v for k, v in header["immutable_files"].items())):
        raise ValueError("Retained run header differs from its immutable inputs or provenance")
    if current:
        _require_origin(manifest["mode"], panel_copy_provenance(root))
        if manifest.get("synthetic") is not (manifest["mode"] == "teaching"):
            raise ValueError("Manifest origin differs from verified panel provenance")
    _verify_runtime(root, manifest)
    records, tables, cache = read_json(root / "trials.json"), {}, {}
    for year in YEARS:
        folder = root / "folds" / str(year)
        if not (folder / "split.json").exists():
            if manifest["status"] == "completed":
                raise ValueError("Completed experiment is missing a fold")
            continue
        split = split_posttraining(panel, year)
        _verify_split(folder, split, legacy=not current)
        reference, supervised = _references(folder, split)
        weeks = (weeks_from_panel(split.b, transformed_panel(split.b, reference.preprocessor))
                 if reference is not None else ())
        cache[year] = (split, reference, weeks)
        for method, control in (("C-FROZEN", reference), ("C-SUP", supervised)):
            prefix = f"folds/{year}/{method}"
            if manifest["status"] != "completed" and not (root / prefix / "weekly.json").exists():
                continue
            if control is None:
                raise ValueError("Control predictions require the retained reference")
            predictions = _read_predictions(bound_path(root, prefix + "/predictions.csv", manifest=manifest))
            status = _evaluation(_weekly(split.validation, predictions))["status"]
            _verify_node(root, {"predictions_path": prefix + "/predictions.csv",
                                "weekly_path": prefix + "/weekly.json", "status": status},
                         split.validation, control, control.policy, manifest=manifest)
    for row in records:
        year = row["validation_year"]
        latest_fingerprint = None
        directory = root / "curves" / row["trial_id"]
        if any((directory / n).exists() for n in ("latest.json", "interruption.json")):
            state = read_curve_state(directory, replay_only=True)
            _verify_fold_binding(state, row, plan["purpose"], cache)
            latest_fingerprint = state["input_fingerprint"]
            if row.get("unpublished_cost_receipt"):
                if manifest["status"] == "completed" or row["cost_generation"] <= state.get("generation", 0):
                    raise ValueError("Invalid unpublished work receipt")
            else:
                _verify_curve_record(state, row, manifest, plan["purpose"])
        elif (row.get("budget") or row.get("nodes")) and not (
                row.get("unpublished_cost_receipt") and manifest["status"] != "completed"):
            raise ValueError("A trial with work must retain its latest curve checkpoint")
        for node in row.get("nodes", []):
            if "predictions_path" not in node:
                if node["status"] == "valid":
                    raise ValueError("Valid node has no retained predictions")
                continue
            split, reference, _ = cache[year]
            state = _replay_checkpoint(root, _endpoint_path("curves", row, node), manifest)
            if state["input_fingerprint"] != latest_fingerprint:
                raise ValueError("Checkpoint uses different inputs from its registered curve")
            policy = _check_checkpoint(state, reference, row, node["step"], plan["purpose"])
            tables[(row["trial_id"], node["step"])] = _verify_node(
                root, node, split.validation, reference, policy, detailed=current, manifest=manifest)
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
            if len(row.get("nodes", [])) != 1 or row["nodes"][0]["step"] != row["max_steps"]:
                raise ValueError("Missing required ablation endpoint")
            split, reference, _ = cache[row["validation_year"]]
            node = row["nodes"][0]
            purpose = "teaching" if plan["purpose"] == "teaching" else "ablation"
            latest = read_curve_state(root / "ablations" / row["trial_id"], replay_only=True)
            _verify_curve_record(latest, row, manifest, purpose)
            if latest["status"] != "completed" or row["status"] != _ablation_status(latest["status"], [node]):
                raise ValueError("Ablation outcome disagrees with training or validation evidence")
            _verify_fold_binding(latest, row, purpose, cache)
            state = _replay_checkpoint(root, _endpoint_path("ablations", row, node), manifest)
            if state["input_fingerprint"] != latest["input_fingerprint"]:
                raise ValueError("Ablation endpoint uses different inputs from its curve")
            policy = _check_checkpoint(state, reference, row, node["step"], purpose)
            _verify_node(root, node, split.validation, reference, policy, detailed=current, manifest=manifest)
        if current and manifest.get("ablations_invalid_evaluation") != sum(
                r["status"] == "invalid_evaluation" for r in ablations):
            raise ValueError("Ablation summary differs from individual outcomes")
    _verify_resources(root, records + read_json(root / "ablations.json"), manifest)
    return manifest


def fit_final_posttraining(validation_path, output_dir="artifacts/posttraining_final"):
    """Fit final A/B development data; this grants no access to the test period."""
    timing = RunMeasurement()
    source = Path(validation_path).resolve()
    verified = timing.call("source_verification", verify_posttraining, source)
    if verified["status"] != "completed":
        raise ValueError("Final post-training requires complete verified development selection and ablations")
    if Path(output_dir).resolve().is_relative_to(source):
        raise ValueError("Final outputs must be outside the development input")
    selection = read_json(source / "selection.json")
    if set(selection["selected"]) != set(METHODS):
        raise ValueError("All three methods need globally selected configurations")
    _require_origin(selection["purpose"], panel_copy_provenance(source))
    panel = timing.call("data_loading", read_panel_copy, source)
    split = timing.call("data_preparation", split_posttraining, panel, None)
    root = new_directory(output_dir)
    timing.attach(root)
    timing.call("data_copy", copy_retained_panel_inputs, source, root / "inputs")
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
        reference = timing.call("initialization", _fit_with_accounting, root, "final:A",
                                lambda: fit_reference(split))
        verify_reference(reference, split, role="A_reference")
        write_json(root / "reference.json", reference.to_dict())
        supervised = timing.call("initialization", _fit_with_accounting, root, "final:C-SUP",
                                 lambda: fit_supervised_control(split, reference))
        verify_reference(supervised, split, role="C_SUP", a_reference=reference)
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
                    result = timing.call("curve_execution", _accounted_curve, record, reference.policy, weeks, config, record["seed"], curve)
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
                path = timing.call("persistence", save_policy, root / "models" / identity,
                                   active_reference, policy, metadata)
                raw = split.c_sup.loc[split.c_sup.eligible, list(FEATURE_GROUPS["F3"])]
                transformed = active_reference.preprocessor.transform(raw, model="ridge").to_numpy()
                expected = policy.predict_returns(transformed)
                restored = timing.call("prediction_roundtrip", lambda: load_policy(path).predict_returns(raw))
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
        status = "interrupted" if interrupted else "completed" if complete else "failed"
        timing.save(status)
        runtime = runtime_summary(root)
        finish_manifest(root, "posttraining_final", status, review_version=2,
                        mode=selection["purpose"], synthetic=verified["synthetic"], provenance=provenance(),
                        elapsed_seconds=runtime["elapsed_seconds"], runtime=runtime,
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
    from stockrank.posttraining.trainer import curve_input_fingerprint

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
    current = manifest.get("review_version") == 2
    if current:
        _require_origin(manifest["mode"], panel_copy_provenance(root))
        if manifest.get("synthetic") is not (manifest["mode"] == "teaching"):
            raise ValueError("Final manifest origin differs from its retained panel")
    _verify_runtime(root, manifest)
    for relative in _input_paths(root):
        if source.get("files", {}).get(relative) != sha256_file(root / relative):
            raise ValueError("Final input panel is not the verified development selection's source")
    split = split_posttraining(read_panel_copy(root), None)
    _verify_split(root, split, legacy=not current)
    reference, supervised = _references(root, split)
    weeks = (weeks_from_panel(split.b, transformed_panel(split.b, reference.preprocessor))
             if reference is not None else None)
    models = read_json(root / "models.json")
    expected = {(m, None) for m in CONTROLS} | {(m, s) for m in METHODS for s in FINAL_SEEDS}
    if len(models) != 17 or {(r["method"], r["seed"]) for r in models} != expected:
        raise ValueError("Final package needs two deterministic controls and all fifteen random fits")
    _verify_resources(root, models, manifest)
    states = {}
    for record in models:
        identity = record["method"] if record["seed"] is None else f"{record['method']}-{record['seed']}"
        if record.get("model_id") != identity:
            raise ValueError("Final model identity differs from its registered method and seed")
        if record["method"] not in METHODS:
            continue
        directory = root / "curves" / identity
        if any((directory / name).exists() for name in ("latest.json", "interruption.json")):
            state = read_curve_state(directory, replay_only=True)
            selected = selection["selected"][record["method"]]
            registered = {**record, **selected, "seed": record["seed"],
                          "max_steps": selected["step"], "checkpoints": [selected["step"]]}
            if record.get("unpublished_cost_receipt"):
                if (manifest["status"] == "completed" or record["status"] == "completed"
                        or record.get("cost_generation", -1) <= state.get("generation", 0)):
                    raise ValueError("Invalid unpublished final work receipt")
                _bind_checkpoint_source(state, manifest)
            else:
                _verify_curve_record(state, registered, manifest, manifest["mode"])
            if reference is None:
                raise ValueError("A final curve must retain its source A reference")
            if (state["input_fingerprint"] != curve_input_fingerprint(
                    reference.policy, weeks, _config(registered, manifest["mode"]))
                    or state["week_keys"] != [week.key for week in weeks]):
                raise ValueError("Final curve input fingerprint differs from the actual B samples")
            _check_checkpoint(state, reference, registered, state["step"], manifest["mode"])
            states[identity] = (state, registered)
        elif (record.get("budget") or record["status"] == "completed") and not (
                record.get("unpublished_cost_receipt") and manifest["status"] != "completed"
                and record["status"] != "completed"):
            raise ValueError("A final model with training work must retain its curve state")
    if manifest["status"] == "completed":
        if (manifest.get("final_models_fitted") is not True or any(r["status"] != "completed" for r in models)
                or reference is None or supervised is None):
            raise ValueError("Incomplete final-model package")
        references = {"A": reference, "C-SUP": supervised}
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
                state, registered = states[record["model_id"]]
                if (state["status"] != "completed" or state["step"] != selected["step"]
                        or metadata["config"] != _config(registered, manifest["mode"]).to_dict()
                        or restored.policy.to_dict() != state["policy"]):
                    raise ValueError("Final policy differs from its completed selected-budget curve")
                endpoint = next((point for point in state["checkpoints"]
                                 if point["step"] == selected["step"]), None)
                if endpoint is None:
                    raise ValueError("Final curve has no registered selected-budget checkpoint")
                saved = _replay_checkpoint(root, "curves/" + record["model_id"] + "/" + endpoint["path"], manifest)
                saved_policy = _check_checkpoint(saved, reference, registered, selected["step"], manifest["mode"])
                if saved_policy.to_dict() != restored.policy.to_dict():
                    raise ValueError("Final policy differs from its retained candidate checkpoint")
    return manifest


PREDICTION_COLUMNS = ["row_id", "signal_session", "ticker", "specification", "seed",
                      "score_norm", "y_pred_return", "eligible", "status"]


def predict_posttraining(models_path, panel_path, output_dir="artifacts/posttraining_predictions", *,
                         source_snapshot=None):
    """Restore the seventeen frozen predictors on a development-only input panel."""
    timing = RunMeasurement()
    source = Path(models_path).resolve()
    verified = timing.call("source_verification", verify_final_posttraining, source)
    if verified["status"] != "completed":
        raise ValueError("Frozen inference requires a complete final post-training package")
    panel, panel_manifest = timing.call("data_loading", panel_input, panel_path, source_snapshot=source_snapshot)
    _require_origin(verified["mode"], panel_manifest)
    for protected in (source, Path(panel_path).resolve()):
        if Path(output_dir).resolve().is_relative_to(protected):
            raise ValueError("Prediction output must be outside input artifacts")
    frames, models = [], read_json(source / "models.json")
    eligible = panel.eligible.to_numpy(dtype=bool)
    raw = panel.loc[panel.eligible, list(FEATURE_GROUPS["F3"])]
    for item in models:
        fitted = timing.call("model_loading", load_policy, source / item["path"])
        scores, returns = np.full(len(panel), np.nan), np.full(len(panel), np.nan)
        scores[eligible] = timing.call("prediction", fitted.predict_scores, raw)
        returns[eligible] = timing.call("prediction", fitted.predict_returns, raw)
        frames.append(pd.DataFrame({"row_id": panel.row_id, "signal_session": panel.signal_session,
                                    "ticker": panel.ticker, "specification": item["method"], "seed": item["seed"],
                                    "score_norm": scores, "y_pred_return": returns, "eligible": eligible,
                                    "status": np.where(eligible, "ok", "signal_ineligible")}))
    root = new_directory(output_dir)
    timing.attach(root)
    timing.call("data_copy", copy_panel_inputs, panel_path, root / "inputs", source_snapshot=source_snapshot)
    # Retain the small immutable predictors so verification works in a new checkout.
    for item in models:
        shutil.copytree(source / item["path"], root / "models" / item["model_id"])
    write_json(root / "models.json", models)
    shutil.copyfile(source / "manifest.json", root / "inputs/source_models_manifest.json")
    write_csv(root / "predictions.csv", pd.concat(frames, ignore_index=True)[PREDICTION_COLUMNS])
    write_json(root / "policies.json", {"rank_ic": "score_norm", "mse": "y_pred_return",
                                       "mae": "y_pred_return", "deterministic_seed": None,
                                       "ensemble": False, "metrics_computed": False})
    timing.save("completed")
    runtime = runtime_summary(root)
    finish_manifest(root, "posttraining_predictions", "completed", review_version=2, mode=verified["mode"],
                    runtime=runtime, elapsed_seconds=runtime["elapsed_seconds"],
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
    if manifest.get("review_version") == 2:
        _require_origin(manifest["mode"], panel_copy_provenance(root))
        if manifest.get("synthetic") is not (manifest["mode"] == "teaching"):
            raise ValueError("Prediction origin differs from its retained panel")
    _verify_runtime(root, manifest)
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
                or fitted.metadata["purpose"] != manifest["mode"]
                or fitted.metadata["budget"] != item["budget"]):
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
