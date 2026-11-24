"""Shared weekly statistics; public development reports never authorize holdout.

The calendar is independent of observed predictions. Missing weeks and seeds
remain visible, and inference resamples paired weekly statistics, never stocks
or an ensemble made by averaging their predictions.
"""

import json

import numpy as np
import pandas as pd

from stockrank.metrics import build_evaluation_mask, evaluate_predictions
from stockrank.posttraining.protocol import CONTROLS, DEVELOPMENT_SEEDS, FINAL_SEEDS, METHODS

from .bootstrap import paired_interval


MAIN_SPECIFICATIONS = ("R1", "R2", "R3", "L1", "L2", "L3", "B0", "B1")
_PREDICTION_COLUMNS = {"row_id", "specification", "seed", "score_norm", "y_pred_return", "eligible", "status"}


def _finite(value):
    return float(value) if value is not None and np.isfinite(value) else None


def _mean(values):
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if not len(finite):
        return None
    scale = np.max(np.abs(finite))
    return float(np.mean(finite / scale) * scale) if scale else 0.


def _seed(value):
    if pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError("Prediction seeds must be registered integers or missing for deterministic models")
    if not np.isfinite(value) or int(value) != value:
        raise ValueError("Prediction seeds must be finite integers")
    return int(value)


def _metrics(specification):
    if specification == "B0":
        return ("mse",)
    if specification == "B1":
        return ("rank_ic",)
    return ("rank_ic", "mse") if specification in MAIN_SPECIFICATIONS else ("rank_ic", "mse", "mae")


def _inputs(family, panel, predictions, calendar, purpose, *, _authorized_test=False):
    final_test = _authorized_test is True and purpose == "final_test"
    if (family not in {"mainline", "posttraining"}
            or purpose not in ({"final_test"} if final_test else {"development_validation", "in_sample"})):
        raise ValueError("Expected mainline/posttraining and development_validation/in_sample; holdout is not authorized")
    if (not isinstance(calendar, pd.DataFrame) or not calendar.columns.is_unique
            or not {"signal_session", "entry_year"}.issubset(calendar) or calendar.empty):
        raise ValueError("An independent nonempty calendar with signal_session and entry_year is required")
    dates = pd.to_datetime(calendar.signal_session, errors="raise")
    if (dates.dt.tz is not None or dates.isna().any() or not dates.eq(dates.dt.normalize()).all()
            or dates.duplicated().any()):
        raise ValueError("Calendar sessions must be unique naive dates")
    years = calendar.entry_year
    first_year = 2024 if final_test else 2016 if purpose == "in_sample" else 2020
    last_year = 2025 if final_test else 2023
    if (not pd.api.types.is_numeric_dtype(years) or pd.api.types.is_bool_dtype(years)
            or not np.isfinite(years).all() or not years.eq(np.floor(years)).all()
            or not years.between(first_year, last_year).all()):
        raise ValueError("Calendar entry years must stay inside the registered interval")
    result = pd.DataFrame({"signal_session": dates.to_numpy(), "entry_year": years.to_numpy(dtype=int)})
    legal_year = result.signal_session.dt.year.eq(result.entry_year) | (
        result.signal_session.dt.year.eq(result.entry_year - 1) & result.signal_session.dt.month.eq(12))
    if result.signal_session.dt.year.gt(last_year).any() or not legal_year.all():
        raise ValueError("Calendar signals must stay inside the registered interval and match their entry year")
    monday = result.signal_session - pd.to_timedelta(result.signal_session.dt.day_of_week, unit="D")
    result["week_ordinal"] = (monday - pd.Timestamp("1970-01-05")).dt.days // 7
    if result.week_ordinal.duplicated().any():
        raise ValueError("Multiple calendar signals in one week")
    result = result.sort_values("signal_session").reset_index(drop=True)
    result["calendar_position"] = np.arange(len(result))
    if not isinstance(panel, pd.DataFrame) or not panel.columns.is_unique or "signal_session" not in panel:
        raise ValueError("A complete source panel is required")
    source = panel.copy(deep=True)
    source["signal_session"] = pd.to_datetime(source.signal_session, errors="raise")
    if source.signal_session.dt.year.gt(last_year).any() or not source.signal_session.isin(result.signal_session).all():
        raise ValueError("Source signals are outside the requested calendar or registered interval")
    for time_field in ("exit_time", "exit_session", "label_maturity_time", "label_available_time"):
        if time_field in source:
            times = pd.to_datetime(source[time_field], utc=True, errors="raise")
            available = np.isfinite(source.label.to_numpy(dtype=float))
            cutoff_year = last_year + 1
            cutoff = (pd.Timestamp(f"{cutoff_year}-01-01", tz="UTC") if time_field.endswith("session") else
                      pd.Timestamp(f"{cutoff_year}-01-01", tz="America/New_York").tz_convert("UTC"))
            if (available & times.ge(cutoff).to_numpy()).any():
                raise ValueError("Labels cannot use exit prices beyond their registered interval")
    if "entry_time" in source:
        entry = pd.to_datetime(source.entry_time, utc=True, errors="raise").dt.tz_convert("America/New_York")
        if entry.dt.year.gt(last_year).any() or (final_test and entry.dt.year.lt(first_year).any()):
            raise ValueError("Entries are outside the registered evaluation interval")
        source_years = entry.dt.year
    elif "entry_session" in source:
        source_years = pd.to_datetime(source.entry_session, errors="raise").dt.year
        if source_years.gt(last_year).any() or (final_test and source_years.lt(first_year).any()):
            raise ValueError("Entries are outside the registered evaluation interval")
    else:
        source_years = None
    if source_years is not None:
        expected_year = source.signal_session.map(result.set_index("signal_session").entry_year)
        if (expected_year.notna() & source_years.ne(expected_year)).any():
            raise ValueError("Calendar entry-year assignment differs from source entry dates")
    source = source.reset_index(drop=True)
    if source.empty:
        # Keep the empty calendar visible, but validate the source schema as well.
        source_mask = build_evaluation_mask(source)
    else:
        source_mask = build_evaluation_mask(source)
    if (not isinstance(predictions, pd.DataFrame) or not predictions.columns.is_unique
            or not _PREDICTION_COLUMNS.issubset(predictions)):
        raise ValueError("Predictions do not follow the normalized evaluation schema")
    observed = predictions.copy(deep=True)
    if not observed.row_id.isin(source.row_id).all():
        raise ValueError("Prediction row IDs are outside the evaluation source panel")
    observed["_seed"] = pd.Series([_seed(value) for value in observed.seed], index=observed.index, dtype=object)
    seeds = DEVELOPMENT_SEEDS if purpose == "development_validation" else FINAL_SEEDS
    roster = ([(name, None) for name in MAIN_SPECIFICATIONS] if family == "mainline" else
              [(name, None) for name in CONTROLS] + [(name, seed) for name in METHODS for seed in seeds])
    actual = list(zip(observed.specification, observed["_seed"]))
    if any(identity not in roster for identity in actual):
        raise ValueError("Unregistered specification/seed in evaluation predictions")
    if observed.duplicated(["row_id", "specification", "_seed"]).any():
        raise ValueError("Duplicate prediction row/specification/seed")
    if not observed.eligible.map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError("Prediction eligibility must be boolean")
    expected_eligible = observed.row_id.map(source.set_index("row_id").eligible)
    if not observed.eligible.eq(expected_eligible).all():
        raise ValueError("Prediction eligibility differs from the original source panel")
    if not observed.status.map(lambda value: isinstance(value, str) and bool(value)).all():
        raise ValueError("Prediction status must contain explicit reasons")
    for name in ("score_norm", "y_pred_return"):
        if (not pd.api.types.is_numeric_dtype(observed[name]) or pd.api.types.is_bool_dtype(observed[name])
                or pd.api.types.is_complex_dtype(observed[name])):
            raise ValueError("Predictions must be real-valued numbers or missing")
    return source, observed, result, roster, seeds, source_mask


def _empty_week(calendar, specification, seed, source=None):
    count = 0 if source is None else len(source)
    eligible = np.zeros(0, dtype=bool) if source is None else source.eligible.to_numpy(dtype=bool)
    labels = np.zeros(0) if source is None else source.label.to_numpy(dtype=float)
    labeled = eligible & np.isfinite(labels)
    reason = "no_source_rows" if source is None else "unavailable_prediction"
    return {"signal_session": calendar.signal_session, "entry_year": int(calendar.entry_year),
            "week_ordinal": int(calendar.week_ordinal), "specification": specification, "seed": seed,
            "source_count": count, "eligible_count": int(eligible.sum()), "labeled_count": int(labeled.sum()),
            "missing_label_count": int((eligible & ~np.isfinite(labels)).sum()), "missing_label_reasons": "{}",
            "common_rank_eligible": False, "prediction_constant": False,
            "data_rank_status": "no_source_rows" if source is None else "unassessed",
            "rank_ic": np.nan, "mse": np.nan, "mae": np.nan,
            "rank_status": reason if "rank_ic" in _metrics(specification) else "not_applicable",
            "mse_status": reason if "mse" in _metrics(specification) else "not_applicable",
            "mae_status": reason if "mae" in _metrics(specification) else "not_applicable",
            "prediction_status": reason, "prediction_failure_count": 0,
            "prediction_failure_reasons": "{}", "score_std": np.nan, "score_mean": np.nan,
            "rolling_ic_13": np.nan}


def _weekly(source, observed, calendar, roster, source_mask):
    source_by_week = {date: rows.reset_index(drop=True) for date, rows in source.groupby("signal_session", sort=True)}
    masks = {date: source_mask.loc[rows.index] for date, rows in source.groupby("signal_session", sort=True)}
    output = []
    for specification, seed in roster:
        wanted = observed["_seed"].isna() if seed is None else observed["_seed"].eq(seed)
        part = observed.loc[observed.specification.eq(specification) & wanted].set_index("row_id")
        for window in calendar.itertuples(index=False):
            rows = source_by_week.get(window.signal_session)
            record = _empty_week(window, specification, seed, rows)
            if rows is None:
                output.append(record)
                continue
            metrics = _metrics(specification)
            aligned = part.reindex(rows.row_id)
            eligible = rows.eligible.to_numpy(dtype=bool)
            score = aligned.score_norm.to_numpy(dtype=float, copy=True)
            returns = aligned.y_pred_return.to_numpy(dtype=float, copy=True)
            failure_reasons = aligned.status.fillna("missing_prediction").to_numpy(dtype=object, copy=True)
            failed = eligible & (failure_reasons != "ok")
            nonfinite = np.zeros(len(rows), dtype=bool)
            if "rank_ic" in metrics:
                nonfinite |= ~np.isfinite(score)
            if "mse" in metrics or "mae" in metrics:
                nonfinite |= ~np.isfinite(returns)
            bad_finite = eligible & nonfinite & ~failed
            failure_reasons[bad_finite] = "nonfinite_prediction"
            failed |= bad_finite
            mask = masks[window.signal_session]
            record["common_rank_eligible"] = bool(mask.evaluation_eligible.any())
            record["data_rank_status"] = mask.week_status.iloc[0]
            record["missing_label_reasons"] = json.dumps({str(k): int(v) for k, v in
                rows.loc[eligible & ~np.isfinite(rows.label), "label_reason"].value_counts().items()}, sort_keys=True) if "label_reason" in rows else "{}"
            if failed.any():
                counts = pd.Series(failure_reasons[failed]).value_counts()
                record.update(prediction_status="invalid_prediction", prediction_failure_count=int(failed.sum()),
                              prediction_failure_reasons=json.dumps({str(k): int(v) for k, v in counts.items()}, sort_keys=True))
                for metric, key in (("rank_ic", "rank_status"), ("mse", "mse_status"), ("mae", "mae_status")):
                    if metric in metrics:
                        record[key] = "invalid_prediction"
            else:
                score[~eligible], returns[~eligible] = np.nan, np.nan
                try:
                    table = evaluate_predictions(rows, score, return_predictions=returns, allowed_metrics=metrics)
                    record.update(table.iloc[0].to_dict())
                    record.update(prediction_status="ok", mae_status=("ok" if record["labeled_count"] else "no_available_labels")
                                  if "mae" in metrics else "not_applicable")
                except ValueError as exc:
                    if "overflow" not in str(exc).lower():
                        raise
                    record.update(prediction_status="metric_overflow", prediction_failure_reasons=json.dumps({"metric_overflow": str(exc)}))
                    if "rank_ic" in metrics:
                        record.update(evaluate_predictions(rows, score, allowed_metrics=("rank_ic",)).iloc[0].to_dict())
                    for metric, key in (("mse", "mse_status"), ("mae", "mae_status")):
                        if metric in metrics:
                            try:
                                recovered = evaluate_predictions(rows, score, return_predictions=returns,
                                                                 allowed_metrics=(metric,)).iloc[0]
                                record[metric] = recovered[metric]
                                record[key] = "ok" if record["labeled_count"] else "no_available_labels"
                            except ValueError as numeric_error:
                                if "overflow" not in str(numeric_error).lower():
                                    raise
                                record[key] = "metric_overflow"
                if "rank_ic" in metrics and eligible.any():
                    with np.errstate(over="ignore", invalid="ignore"):
                        active = score[eligible]
                        scale = np.max(np.abs(active))
                        record["score_std"] = float(np.std(active / scale, ddof=0) * scale) if scale else 0.
                        record["score_mean"] = float(np.mean(active / scale) * scale) if scale else 0.
            output.append(record)
    return pd.DataFrame(output)


def _rolling(frame):
    # Reindex the actual calendar week axis so absent weeks cannot become neighbors.
    result = frame.copy()
    for _, positions in result.groupby(["specification", "seed"], dropna=False, sort=False).indices.items():
        part = result.iloc[positions].set_index("week_ordinal")
        axis = pd.RangeIndex(int(part.index.min()), int(part.index.max()) + 1)
        rolling = part.rank_ic.reindex(axis).rolling(13, min_periods=13).mean()
        result.loc[result.index[positions], "rolling_ic_13"] = rolling.reindex(part.index).to_numpy()
    return result


def _aggregate_methods(weekly, calendar, roster):
    records = []
    for specification in dict.fromkeys(name for name, _ in roster):
        subset = weekly.loc[weekly.specification.eq(specification)]
        seed_count = sum(name == specification for name, _ in roster)
        for window in calendar.itertuples(index=False):
            rows = subset.loc[subset.week_ordinal.eq(window.week_ordinal)]
            item = {"specification": specification, "seed": None, "signal_session": window.signal_session,
                    "entry_year": int(window.entry_year), "week_ordinal": int(window.week_ordinal),
                    "seed_count": seed_count, "rolling_ic_13": np.nan}
            for metric in ("rank_ic", "mse", "mae"):
                values = rows[metric].to_numpy(dtype=float)
                item[metric] = _mean(values) if len(values) == seed_count and np.isfinite(values).all() else np.nan
            records.append(item)
    return _rolling(pd.DataFrame(records))


def _descriptive(rows):
    ic = rows.rank_ic.to_numpy(dtype=float)
    valid = ic[np.isfinite(ic)]
    return {"expected_weeks": len(rows), "defined_rank_weeks": len(valid),
            "mean_rank_ic": _mean(ic), "rank_ic_std": float(valid.std(ddof=1)) if len(valid) > 1 else None,
            "mse_weeks": int(np.isfinite(rows.mse).sum()), "mean_weekly_mse": _mean(rows.mse),
            "mae_weeks": int(np.isfinite(rows.mae).sum()), "mean_weekly_mae": _mean(rows.mae),
            "ic_distribution": {str(q): float(np.quantile(valid, q, method="linear")) if len(valid) else None
                                for q in (.05, .25, .5, .75, .95)}}


def _method_summary(weekly, method_weekly, calendar, roster):
    summaries = []
    for specification in dict.fromkeys(name for name, _ in roster):
        rows = method_weekly.loc[method_weekly.specification.eq(specification)]
        raw = weekly.loc[weekly.specification.eq(specification)]
        summaries.append({"specification": specification, "allowed_metrics": list(_metrics(specification)),
                          "seed_aggregation": "mean_of_seed_metrics_not_prediction_ensemble",
                          "required_seed_count": sum(name == specification for name, _ in roster),
                          **_descriptive(rows), "by_entry_year": [
                              {"entry_year": int(year), **_descriptive(rows.loc[rows.entry_year.eq(year)])}
                              for year in sorted(calendar.entry_year.unique())],
                          "rank_status_counts_by_seed_week": {str(k): int(v) for k, v in raw.rank_status.value_counts().items()},
                          "mse_status_counts_by_seed_week": {str(k): int(v) for k, v in raw.mse_status.value_counts().items()},
                          "mean_score_std": _mean(raw.score_std), "score_std_scope": "all_signal_eligible_rows_ddof0",
                          "source_missing_weeks": int(rows.signal_session.isin(
                              raw.loc[raw.prediction_status.eq("no_source_rows"), "signal_session"]).sum()),
                          "constant_prediction_seed_weeks": int(raw.prediction_constant.sum()),
                          "constant_target_seed_weeks": int(raw.rank_status.eq("constant_target").sum())})
    return summaries


def _comparison_support(weekly, calendar, identities):
    by_identity = {}
    for specification, seed in identities:
        match = weekly.seed.isna() if seed is None else weekly.seed.eq(seed)
        by_identity[(specification, seed)] = weekly.loc[weekly.specification.eq(specification) & match].set_index("week_ordinal")
    supports, causes = [], []
    for window in calendar.itertuples(index=False):
        reasons = []
        for (specification, seed), rows in by_identity.items():
            row = rows.loc[window.week_ordinal]
            if not np.isfinite(row.rank_ic):
                data_reason = row.data_rank_status
                if data_reason != "ok":
                    reasons.append({"specification": specification, "seed": seed, "reason": data_reason, "category": "data"})
                if row.rank_status != data_reason:
                    reasons.append({"specification": specification, "seed": seed, "reason": row.rank_status, "category": "method"})
        supports.append(not reasons)
        causes.append(json.dumps(reasons, sort_keys=True))
    return np.asarray(supports), causes, by_identity


def _ratio(method, reference):
    valid = np.isfinite(method) & np.isfinite(reference)
    numerator, denominator = _mean(np.asarray(method)[valid]), _mean(np.asarray(reference)[valid])
    ratio, status = None, "zero_or_unavailable_reference"
    if denominator is not None and denominator > 0:
        with np.errstate(over="ignore"):
            ratio = _finite(np.divide(numerator, denominator))
        status = "ok" if ratio is not None else "ratio_overflow"
    return {"paired_weeks": int(valid.sum()), "method_mean": numerator, "reference_mean": denominator,
            "ratio": ratio, "status": status}


def _mse_tradeoff(ratio):
    return None if ratio is None else bool(ratio > 1.05)


def _cause_counts(causes):
    totals = {"data": {}, "method": {}}
    for value in causes:
        # Count excluded calendar weeks, not 3/5 copies of the same seed failure.
        distinct = {(row["category"], row["reason"]) for row in json.loads(value)}
        for category, reason in distinct:
            totals[category][reason] = totals[category].get(reason, 0) + 1
    return totals


def _identities_for(method, seeds):
    return [(method, seed) for seed in seeds] if method in METHODS else [(method, None)]


def analyze(family, panel, predictions, calendar, purpose):
    """Return complete weekly, yearly, paired and bootstrap artifacts from fixed outputs.

    ``calendar`` supplies signal_session/entry_year independently of observed
    rows. Development uses three registered E seeds; frozen in-sample output
    uses five. Neither purpose supports a final-test success declaration.
    """
    return _analyze(family, panel, predictions, calendar, purpose)


def _analyze_test(family, panel, predictions, calendar):
    """Internal arithmetic for the independently gated reproduction test engine.

    This helper grants no provenance or contact authorization. The engine must
    verify the freeze, model binding and holdout before calling it, then apply
    the formal interpretation conditions to these unchanged statistics.
    """
    return _analyze(family, panel, predictions, calendar, "final_test", _authorized_test=True)


def _analyze(family, panel, predictions, calendar, purpose, *, _authorized_test=False):
    final_test = _authorized_test is True and purpose == "final_test"
    source, observed, dates, roster, seeds, source_mask = _inputs(
        family, panel, predictions, calendar, purpose, _authorized_test=_authorized_test)
    weekly = _rolling(_weekly(source, observed, dates, roster, source_mask))
    method_weekly = _aggregate_methods(weekly, dates, roster)
    method_index = {name: rows.sort_values("week_ordinal").reset_index(drop=True)
                    for name, rows in method_weekly.groupby("specification")}
    if family == "mainline":
        identities, comparisons = [("R3", None), ("L3", None)], [("L3-R3", "L3", "R3")]
        blocks, repetitions, rng_seed, confidence = (4,), 2000, 42, .95
    else:
        identities = [("C-SUP", None)] + [(method, seed) for method in ("E-PG", "E-SPSA") for seed in seeds]
        comparisons = [("H1", "E-PG", "C-SUP"), ("H2", "E-SPSA", "C-SUP")]
        blocks, repetitions, rng_seed, confidence = (8, 4, 13), 5000, 20261109, .975
    support, causes, identity_rows = _comparison_support(weekly, dates, identities)
    pair_frames, intervals, primary = [], {}, []
    for name, method, reference in comparisons:
        differences = method_index[method].rank_ic.to_numpy() - method_index[reference].rank_ic.to_numpy()
        differences[~support] = np.nan
        frame = dates.copy()
        frame["comparison"], frame["method"], frame["reference"] = name, method, reference
        frame["difference"], frame["paired_eligible"], frame["exclusion_reasons"] = differences, support, causes
        pair_frames.append(frame)
        intervals[name] = {str(block): paired_interval(
            dates.loc[support, "week_ordinal"].to_numpy(dtype=int), differences[support],
            block_length=block, repetitions=repetitions, seed=rng_seed, confidence=confidence) for block in blocks}
        excluded = int((~support).sum())
        missing_fraction = excluded / len(dates)
        unstable = excluded * 20 > len(dates)
        own_identities = _identities_for(method, seeds) + _identities_for(reference, seeds)
        own_support, own_causes, _ = _comparison_support(weekly, dates, own_identities)
        entry_years = [{"entry_year": int(year), "expected_weeks": int(dates.entry_year.eq(year).sum()),
                        "paired_weeks": int((support & dates.entry_year.eq(year).to_numpy()).sum()),
                        "mean_difference": _mean(differences[dates.entry_year.eq(year).to_numpy()])}
                       for year in sorted(dates.entry_year.unique())]
        result = {"comparison": name, "method": method, "reference": reference,
                  "point_estimate": _mean(differences), "expected_weeks": len(dates),
                  "paired_weeks": int(support.sum()), "excluded_weeks": int((~support).sum()),
                  "excluded_fraction": missing_fraction, "unstable_coverage": unstable,
                  "own_pair_available_weeks": int(own_support.sum()),
                  "excluded_for_own_evidence": int((~own_support).sum()),
                  "excluded_by_shared_primary_support": int((own_support & ~support).sum()),
                  "own_exclusion_causes": _cause_counts(own_causes), "shared_exclusion_causes": _cause_counts(causes),
                  "coverage_status": "unstable" if unstable else "within_registered_tolerance",
                  "by_entry_year": entry_years, "primary_block_length": blocks[0],
                  "confirmation_status": "pending_provenance_authorization" if final_test else "not_final_test",
                  "improvement_claim_authorized": False}
        if family == "posttraining":
            seed_differences = [float(np.mean(identity_rows[(method, seed)].rank_ic.to_numpy()[support]
                                              - identity_rows[(reference, None)].rank_ic.to_numpy()[support]))
                                if support.any() else None for seed in seeds]
            result.update(seed_mean_differences=[{"seed": seed, "mean_difference": value}
                                                for seed, value in zip(seeds, seed_differences)],
                          positive_seed_count=sum(value is not None and value > 0 for value in seed_differences),
                          required_seed_count=len(seeds), practical_ic_threshold=.005,
                          mse_relative_to_c_sup=_ratio(method_index[method].mse, method_index[reference].mse),
                          mae_relative_to_c_sup=_ratio(method_index[method].mae, method_index[reference].mae))
            ratio = result["mse_relative_to_c_sup"]["ratio"]
            result["mse_deterioration_over_5_percent"] = _mse_tradeoff(ratio)
            point, primary_interval = result["point_estimate"], intervals[name][str(blocks[0])]
            lower = primary_interval.get("lower")
            result["descriptive_criteria"] = {
                "point_at_least_0_005": None if point is None else point >= .005,
                "bonferroni_interval_above_zero": None if lower is None else lower > 0,
                "all_reported_entry_year_differences_positive": (all(r["mean_difference"] > 0 for r in entry_years)
                    if all(r["mean_difference"] is not None for r in entry_years) else None),
                "at_least_4_of_5_seeds_positive": result["positive_seed_count"] >= 4 if len(seeds) == 5 else None,
                "coverage_within_5_percent": not unstable,
                "formal_verdict": "pending_provenance_authorization" if final_test else "disabled_for_development_or_in_sample",
            }
            result["thresholds"] = {"practical_ic_difference": .005, "mse_ratio": 1.05,
                                    "coverage_loss_fraction": .05,
                                    "final_positive_seed_requirement": {"positive": 4, "total": 5},
                                    "confirmation_entry_years": [2024, 2025]}
        primary.append(result)
    auxiliary = []
    auxiliary_pairs = ((("E-PG", "E-SPSA"), ("E-PG", "C-RANK"), ("E-SPSA", "C-RANK"),
                        ("E-PG", "C-FROZEN"), ("E-SPSA", "C-FROZEN"), ("C-RANK", "C-SUP"))
                       if family == "posttraining" else (("L3", "B1"), ("R3", "B1"), ("L1", "R1"), ("L2", "R2")))
    for method, reference in auxiliary_pairs:
            identities = _identities_for(method, seeds) + _identities_for(reference, seeds)
            available, reasons, _ = _comparison_support(weekly, dates, identities)
            differences = method_index[method].rank_ic.to_numpy() - method_index[reference].rank_ic.to_numpy()
            differences[~available] = np.nan
            name = method + "-minus-" + reference
            frame = dates.copy()
            frame["comparison"], frame["method"], frame["reference"] = name, method, reference
            frame["difference"], frame["paired_eligible"], frame["exclusion_reasons"] = differences, available, reasons
            pair_frames.append(frame)
            auxiliary.append({"comparison": name, "method": method, "reference": reference,
                              "point_estimate": _mean(differences), "paired_weeks": int(available.sum()),
                              "expected_weeks": len(dates), "excluded_weeks": int((~available).sum()),
                              "exclusion_causes": _cause_counts(reasons), "interval_policy": "descriptive_only_not_registered_primary_inference",
                              "mse_relative_to_reference": (_ratio(method_index[method].mse, method_index[reference].mse)
                                  if "mse" in _metrics(method) and "mse" in _metrics(reference) else {"status": "not_applicable"}),
                              "by_entry_year": [{"entry_year": int(year), "mean_difference":
                                  _mean(differences[dates.entry_year.eq(year).to_numpy()])}
                                  for year in sorted(dates.entry_year.unique())]})
    summary = {"schema_version": 1, "family": family, "purpose": purpose, "holdout_accessed": final_test,
               "expected_calendar_weeks": len(dates), "aggregation": "equal_week_weight_after_complete_seed_average",
               "specifications": _method_summary(weekly, method_weekly, dates, roster),
               "primary_comparisons": primary, "auxiliary_comparisons": auxiliary,
               "ranking_gate": "signal_eligible_count_at_least_40",
               "missing_policy": "no_stock_deletion_for_bad_predictions; all_registered_seeds_required_per_method_week",
               "rolling_window": {"weeks": 13, "minimum_valid_weeks": 13, "cross_gaps": False},
               "inference_scope": ("controlled_holdout_pending_provenance_authorization" if final_test else
                                   "descriptive_development_only_not_test_confirmation"),
               "training_resource_policy": "upstream_fit_and_inference_costs_are_not_recreated_by_statistics"}
    result = {"weekly_metrics": weekly, "method_weekly_metrics": method_weekly, "summary": summary,
              "paired_differences": pd.concat(pair_frames, ignore_index=True),
              "bootstrap_results": {"repetitions": repetitions, "seed": rng_seed, "confidence": confidence,
                                    "primary_block_length": blocks[0], "comparisons": intervals,
                                    "shared_primary_support": True, "same_resampling_for_primary_comparisons": True}}
    if family == "posttraining":
        breakdown = []
        for specification, seed in roster:
            match = weekly.seed.isna() if seed is None else weekly.seed.eq(seed)
            rows = weekly.loc[weekly.specification.eq(specification) & match]
            breakdown.append({"specification": specification, "seed": seed, **_descriptive(rows),
                              "by_entry_year": [{"entry_year": int(year), **_descriptive(rows.loc[rows.entry_year.eq(year)])}
                                                for year in sorted(dates.entry_year.unique())],
                              "rank_status_counts": {str(k): int(v) for k, v in rows.rank_status.value_counts().items()}})
        dispersions = []
        for method in METHODS:
            rows = [r for r in breakdown if r["specification"] == method]
            for year in (None, *sorted(dates.entry_year.unique())):
                values = [r["mean_rank_ic"] if year is None else next(
                    item["mean_rank_ic"] for item in r["by_entry_year"] if item["entry_year"] == year) for r in rows]
                complete = all(value is not None for value in values)
                dispersions.append({"specification": method, "entry_year": int(year) if year is not None else None,
                                    "required_seed_count": len(seeds), "all_seeds_defined": complete,
                                    "seed_mean_ic_std": float(np.std(values, ddof=1)) if complete else None,
                                    "seed_mean_ic_min": min(values) if complete else None,
                                    "seed_mean_ic_max": max(values) if complete else None})
        result["seed_breakdown"] = {"required_seeds": list(seeds), "ensemble": False, "rows": breakdown,
                                    "dispersion": dispersions,
                                    "interpretation": "training_seed_dispersion_is_separate_from_calendar_time_interval"}
    return result
