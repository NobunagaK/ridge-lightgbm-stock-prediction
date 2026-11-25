"""Compare measured forwards and independently fitted runs against a fixed study."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from stockrank.posttraining.artifacts import clean, read_json, write_csv, write_json
from .bundle import manifest_hash, publish
from .freeze import _producer_record, require_complete_execution_identity


PARTS = ("freeze", "binding", "holdout", "test")
FAMILIES = ("mainline", "extension")
ROW_KEYS = ["specification", "seed", "row_id"]
GROUP = ["specification", "seed", "signal_session"]
RETURN_ATOL, RETURN_RTOL = 1e-6, 1e-4
IDENTITY_FIELDS = ("source_sha256", "git_commit", "lock_sha256", "python", "dependencies")


def load_descriptor(path):
    """Resolve a portable JSON map relative to its own directory."""
    path = Path(path)
    data = read_json(path)
    if not isinstance(data, dict) or set(data) != set(PARTS):
        raise ValueError("Run descriptor requires freeze, binding, holdout and test paths")
    if not all(isinstance(value, str) and value.strip() for value in data.values()):
        raise ValueError("Run descriptor values must be nonempty paths")
    return {key: (path.parent / value).resolve() for key, value in data.items()}


def _read_run(run):
    from .evaluate import verify_test_evidence

    if not isinstance(run, dict) or set(run) != set(PARTS):
        raise ValueError("Expected a full reproduction run descriptor")
    paths = {key: Path(run[key]).resolve() for key in PARTS}
    verify_test_evidence(*(paths[key] for key in PARTS))
    headers = {key: read_json(path / "manifest.json") for key, path in paths.items()}
    protocol = yaml.safe_load((paths["freeze"] / "frozen_protocol.yaml").read_text(encoding="utf-8"))
    return paths, headers, protocol


def _compatible(left, right, mode):
    for key in ("rules_sha256", "development_panel_sha256", "development_snapshot_manifest_sha256",
                "universe_sha256", "origin"):
        if not left["freeze"].get(key) or left["freeze"][key] != right["freeze"].get(key):
            raise ValueError(f"Different frozen research inputs or rules: {key}")
    if left["holdout"]["source_snapshot_manifest_sha256"] != right["holdout"]["source_snapshot_manifest_sha256"]:
        raise ValueError("Reproduction must use the same acquired test snapshot")
    for family in FAMILIES:
        key = family + "_models_manifest_sha256"
        same_weights_package = left["binding"][key] == right["binding"][key]
        if mode == "reload" and not same_weights_package:
            raise ValueError("Reload requires the same frozen model bytes and binding")
        if mode == "retrain":
            name = "inputs/" + family + "_validation/manifest.json"
            if (same_weights_package or left["freeze"]["files"][name] == right["freeze"]["files"][name]):
                raise ValueError("Independent retraining requires separately produced validation and model packages")


def _identity_differences(left, right, *, declared_only=False):
    """Compare version identities separately from expected hardware differences."""
    result = []
    for field in IDENTITY_FIELDS:
        before, after = left.get(field), right.get(field)
        if declared_only and field not in left:
            continue
        if field in {"source_sha256", "dependencies"} and isinstance(before, dict) and isinstance(after, dict):
            names = set(before) if declared_only else set(before) | set(after)
            for name in sorted(names):
                if before.get(name) != after.get(name):
                    result.append({"field": field + "." + name,
                                   "recorded": before.get(name), "compared": after.get(name)})
        elif before != after:
            result.append({"field": field, "recorded": before, "compared": after})
    return result


def _environment_audit(left, right, receiving, *, allow_version_drift):
    """Retain both archived identities and the machine that actually computes."""
    if type(allow_version_drift) is not bool:
        raise ValueError("allow_version_drift must be a boolean")
    producers = {"reference": left["freeze"].get("producer"),
                 "candidate": right["freeze"].get("producer"), "receiving": receiving}
    incomplete = {}
    for name, record in producers.items():
        try:
            require_complete_execution_identity(record)
        except ValueError as error:
            incomplete[name] = str(error)
    # Evidence verification already rejects malformed archives. A missing
    # legacy identity is retained as unknown, never as proof of version equality.
    differences = {name: _identity_differences(producers[a] or {}, producers[b] or {})
                   for name, a, b in (("reference_candidate", "reference", "candidate"),
                                      ("reference_receiving", "reference", "receiving"),
                                      ("candidate_receiving", "candidate", "receiving"))}
    archived = {}
    for side, headers in (("reference", left), ("candidate", right)):
        archived[side] = {name: header["producer"] for name, header in headers.items()
                          if isinstance(header.get("producer"), dict)}
        for kind in ("binding", "test"):
            try:
                require_complete_execution_identity(headers[kind].get("producer"))
            except ValueError as error:
                incomplete[side + "_" + kind] = str(error)
        for kind, record in archived[side].items():
            if kind == "freeze":
                continue
            # Test producers may record fewer dependencies than the joint
            # freeze. Check every identity they actually declare without
            # pretending that absent observations were measured.
            differences[side + "_" + kind + "_receiving"] = _identity_differences(
                record, receiving, declared_only=True)
    same = not incomplete and not any(differences.values())
    if not same and not allow_version_drift:
        fields = sorted({row["field"] for rows in differences.values() for row in rows})
        detail = "; ".join([*(name + ": " + error for name, error in incomplete.items()), *fields])
        raise ValueError("Same-version reproduction requires complete matching archived and receiving "
                         "execution identities: " + detail + ". Use --allow-version-drift only for an "
                         "explicit executable diagnostic; verify_test_evidence remains available for "
                         "read-only archive integrity and parent-link checks.")
    return {"policy": "version_diagnostic" if allow_version_drift else "same_version_required",
            "identity_fields": list(IDENTITY_FIELDS), "same_version_identities": same,
            "same_version_reproduction": same and not allow_version_drift,
            "incomplete_identities": incomplete, "differences": differences,
            "archived_producers": archived,
            "hardware_observations_are_version_requirements": False}


def _read_numeric_csv(path, numeric_columns):
    def restore(value):
        return float(value) if value else np.nan
    return pd.read_csv(path, converters={name: restore for name in numeric_columns})


def _ranked(frame, panel):
    """Ranks follow the execution tie break. Incomplete baskets keep an undefined rank."""
    columns = [*ROW_KEYS, "eligible", "score_norm", "y_pred_return"]
    values = frame[columns].merge(panel[["row_id", "ticker", "signal_session"]], on="row_id",
                                  how="left", validate="many_to_one").copy()
    if values.ticker.isna().any() or values.duplicated(ROW_KEYS).any():
        raise ValueError("Unexpected forecast row identity")
    # A deterministic method has no seed. CSV reloading and in-memory
    # prediction infer different types for an entirely missing seed column.
    values["seed"] = pd.array(values.seed, dtype="Int64")
    values["signal_session"] = pd.to_datetime(values.signal_session).dt.strftime("%Y-%m-%d")
    values["rank"] = np.nan
    values["top"] = False
    valid = values.loc[values.eligible & values.specification.ne("B0")].copy()
    valid["score_norm"] = valid.score_norm.where(np.isfinite(valid.score_norm))
    groups = valid.groupby(GROUP, dropna=False)
    valid["n"] = groups.row_id.transform("size")
    valid = valid.loc[valid.n.ge(40) & valid.n.eq(groups.score_norm.transform("count"))]
    valid = valid.sort_values(["score_norm", "ticker"], ascending=[False, True], kind="stable")
    rank = valid.groupby(GROUP, dropna=False).cumcount() + 1
    values.loc[valid.index, "rank"] = rank
    values.loc[valid.index, "top"] = rank.le((valid.n + 4) // 5)
    return values


def _forward_diff(reference, candidate, panel):
    left, right = (_ranked(frame, panel) for frame in (reference, candidate))
    result = left.merge(right, on=[*ROW_KEYS, "ticker", "signal_session"], how="outer",
                        suffixes=("_ref", "_new"), validate="one_to_one", indicator=True)
    if not result._merge.eq("both").all() or not result.eligible_ref.eq(result.eligible_new).all():
        raise ValueError("Prediction row keys, signal universe or eligibility differ")
    result = result.drop(columns=["_merge", "eligible_new"]).rename(columns={"eligible_ref": "eligible"})
    for field in ("score_norm", "y_pred_return"):
        result[field + "_delta"] = result[field + "_new"] - result[field + "_ref"]
    old, new = result.y_pred_return_ref, result.y_pred_return_new
    applicable = result.eligible & result.specification.ne("B1")
    comparable = applicable & np.isfinite(old) & np.isfinite(new)
    result["return_applicable"] = applicable
    result["return_missingness_changed"] = applicable & (np.isfinite(new) != np.isfinite(old))
    result["return_within_tolerance"] = pd.array(
        np.isclose(new, old, atol=RETURN_ATOL, rtol=RETURN_RTOL), dtype="boolean")
    result.loc[~comparable, "return_within_tolerance"] = pd.NA
    a, b = result.rank_ref, result.rank_new
    result["rank_changed"] = ~(a.eq(b) | (a.isna() & b.isna()))
    result["top_changed"] = result.top_ref.ne(result.top_new)
    # The score gap at the displaced rank explains how large a tie was broken.
    ranked = result.loc[a.notna(), [*GROUP, "rank_ref", "score_norm_ref"]].rename(
        columns={"rank_ref": "rank_new", "score_norm_ref": "former_occupant_score"})
    result = result.merge(ranked, on=[*GROUP, "rank_new"], how="left", validate="many_to_one")
    result["displaced_score_gap"] = (result.score_norm_ref - result.former_occupant_score).abs().where(result.rank_changed)
    return result.drop(columns="former_occupant_score").sort_values(ROW_KEYS, na_position="first")


def _metric_differences(reference, candidate):
    """Retain both values and missingness, including unestimable intervals and failed accounts."""
    metrics, nav = [], []
    for family in FAMILIES:
        old_root, new_root = (root / family for root in (reference, candidate))
        for filename, keys, fields in (
            ("evaluation/weekly_metrics.csv", ["specification", "seed", "signal_session"], ["rank_ic", "mse", "mae"]),
            ("backtest/daily_nav.csv", ["segment", "specification", "seed", "cost_bps", "session", "event"], ["nav"]),
        ):
            frames = [_read_numeric_csv(root / filename, fields) for root in (old_root, new_root)]
            present = [field for field in fields if field in frames[0] and field in frames[1]]
            merged = frames[0][keys + present].merge(frames[1][keys + present], on=keys, how="outer",
                validate="one_to_one", suffixes=("_ref", "_new"), indicator="availability")
            merged.insert(0, "family", family)
            for field in present:
                merged[field + "_delta"] = merged[field + "_new"] - merged[field + "_ref"]
            (nav if filename.endswith("daily_nav.csv") else metrics).append(merged)
    return pd.concat(metrics, ignore_index=True), pd.concat(nav, ignore_index=True)


def _interval_differences(reference, candidate):
    rows = []
    for family in FAMILIES:
        a, b = (read_json(root / family / "evaluation/bootstrap_results.json")["comparisons"] for root in (reference, candidate))
        for comparison, blocks in a.items():
            for length, first in blocks.items():
                second = b[comparison][length]
                row = dict(family=family, comparison=comparison, block_weeks=length)
                for field in ("status", "point_estimate", "lower", "upper", "resampling_indices_sha256"):
                    row[field + "_ref"] = first.get(field)
                    row[field + "_new"] = second.get(field)
                rows.append(row)
    return rows


def _account_differences(reference, candidate):
    keys = ["segment", "specification", "seed", "cost_bps"]
    fields = ["status", "reason", "cumulative_return", "cagr", "max_drawdown", "mean_traded_fraction"]
    reports = []
    for family in FAMILIES:
        sides = []
        for root in (reference, candidate):
            records = read_json(root / family / "backtest/summary.json")["accounts"]
            sides.append(pd.DataFrame.from_records(records, columns=keys + fields))
        merged = sides[0].merge(sides[1], on=keys, how="outer", validate="one_to_one",
                                suffixes=("_ref", "_new"), indicator="availability")
        for field in fields[2:]:
            merged[field + "_delta"] = merged[field + "_new"] - merged[field + "_ref"]
        merged.insert(0, "family", family)
        reports.append(merged)
    return pd.concat(reports, ignore_index=True)


def _conclusions(header):
    return {family: {item["comparison"]: {
                "confirmation_status": item["confirmation_status"],
                "observed_criteria": item["observed_criteria"],
                "improvement_claim_authorized": item["improvement_claim_authorized"]}
            for item in record["primary_comparisons"]}
            for family, record in header["families"].items()}


def _runtime(paths, producer):
    durations = {}
    for family in FAMILIES:
        for key, path in (("validation", paths["freeze"] / "inputs" / (family + "_validation")),
                          ("final_fit", paths["binding"] / "models" / family)):
            header = read_json(path / "manifest.json")
            durations[family + "_" + key] = header.get("elapsed_seconds")
    return {"producer": producer, "elapsed_seconds": durations}


def compare_reproduction(reference, candidate, output_dir, *, mode, allow_version_drift=False):
    """Compare the same model on a receiving machine or compare two independent research runs."""
    from .evaluate import predict_fixed, verify_test
    from .holdout import load_holdout_panel

    if mode not in {"reload", "retrain"}:
        raise ValueError("Choose reload or retrain comparison")
    ref, a, first_protocol = _read_run(reference)
    new, b, next_protocol = _read_run(candidate)
    if any(Path(output_dir).resolve().is_relative_to(path) for run in (ref, new) for path in run.values()):
        raise ValueError("Comparison output must be outside the retained evidence")
    _compatible(a, b, mode)
    if mode == "reload" and any(manifest_hash(ref[key]) != manifest_hash(new[key])
                                for key in ("freeze", "binding", "holdout")):
        raise ValueError("Reload requires the original frozen study, model binding and test panel")
    receiving = _producer_record()
    environment = _environment_audit(a, b, receiving, allow_version_drift=allow_version_drift)
    panel = load_holdout_panel(new["holdout"])
    try:
        if mode == "reload":
            # Recompute on this host, even when both descriptors point to the same copied package.
            forwards = predict_fixed(new["binding"], panel)
        else:
            verify_test(*(new[key] for key in PARTS))
            forwards = {f: _read_numeric_csv(new["test"] / f / "predictions.csv", ("score_norm", "y_pred_return"))
                        for f in FAMILIES}
    except (ValueError, RuntimeError) as error:
        if not allow_version_drift:
            raise
        raise ValueError("Version diagnostic could not execute the existing model loaders or semantic "
                         "replay; no comparison was published. Use verify_test_evidence for read-only "
                         "archive integrity and parent-link checks. Original error: " + str(error)) from error

    def build(out):
        totals = {}
        for family in FAMILIES:
            original = _read_numeric_csv(ref["test"] / family / "predictions.csv", ("score_norm", "y_pred_return"))
            diff = _forward_diff(original, forwards[family], panel)
            write_csv(out / family / "prediction_diff.csv", diff)
            totals[family] = dict(rows=len(diff), eligible_rows=int(diff.eligible.sum()),
                comparable_returns=int(diff.return_within_tolerance.count()),
                unavailable_applicable_returns=int((diff.return_applicable & diff.return_within_tolerance.isna()).sum()),
                changed_return_availability=int(diff.return_missingness_changed.sum()),
                returns_outside_tolerance=int((~diff.return_within_tolerance).sum()),
                changed_ranks=int(diff.rank_changed.sum()), changed_top_memberships=int(diff.top_changed.sum()),
                max_abs_return_difference=clean(diff.y_pred_return_delta.abs().max()),
                max_abs_score_difference=clean(diff.score_norm_delta.abs().max()))
        selections = [{"family": family, "specification": name, "reference": choice,
                       "candidate": next_protocol["selected"][family][name],
                       "same": choice == next_protocol["selected"][family][name]}
                      for family, choices in first_protocol["selected"].items() for name, choice in choices.items()]
        summary = dict(mode=mode, origin=a["freeze"]["origin"], independent_holdout_count=1,
                       reference={k: manifest_hash(p) for k, p in ref.items()},
                       candidate={k: manifest_hash(p) for k, p in new.items()}, forward=totals,
                       reference_contact=a["freeze"]["holdout_access_status"],
                       candidate_contact=b["freeze"]["holdout_access_status"],
                       selections=selections, reference_runtime=_runtime(ref, a["freeze"]["producer"]),
                       candidate_runtime=_runtime(new, b["freeze"]["producer"]),
                       receiving_environment=receiving, environment_comparison=environment,
                       same_version_reproduction=environment["same_version_reproduction"],
                       forward_comparison={"atol": RETURN_ATOL, "rtol": RETURN_RTOL, "unit": "return"},
                       interpretation=("cross_version_diagnostic_" if allow_version_drift else "")
                                      + ("same_checkpoint_local_forward" if mode == "reload"
                                         else "independent_retraining_on_the_same_market_history"))
        if mode == "retrain":
            weekly, nav = _metric_differences(ref["test"], new["test"])
            write_csv(out / "weekly_metric_differences.csv", weekly)
            write_csv(out / "nav_differences.csv", nav)
            write_csv(out / "account_differences.csv", _account_differences(ref["test"], new["test"]))
            summary["conclusions"] = {"reference": _conclusions(a["test"]), "candidate": _conclusions(b["test"])}
            write_json(out / "interval_differences.json", _interval_differences(ref["test"], new["test"]))
            summary["reference_interpretation"] = a["test"].get("formal_interpretation_authorized")
            summary["candidate_interpretation"] = b["test"].get("formal_interpretation_authorized")
        if _identity_differences(receiving, _producer_record()):
            raise ValueError("Receiving execution identity changed during reproduction comparison")
        write_json(out / "reproduction_diff.json", clean(summary))
        return {key: summary[key] for key in ("mode", "origin", "reference", "candidate", "interpretation",
                                            "same_version_reproduction")}

    return publish(output_dir, "reproduction_comparison", build)
