"""Describe vintage changes on an unchanged expected session grid.

These diagnostics neither repair prices nor certify point-in-time data. A
constant adjusted-price scale can preserve returns; a local revision cannot be
explained by that scale alone. Unknown action evidence is never filled with zero.
"""

import numpy as np
import pandas as pd


TOLERANCES = {
    "adjusted_return": {"atol": 1e-12, "rtol": 1e-9},
    "price_ratio": {"atol": 1e-10, "rtol": 1e-8},
    "action": {"atol": 1e-12, "rtol": 1e-9},
    "other_quote": {"atol": 1e-12, "rtol": 1e-9},
}


def _dates(index):
    return [pd.Timestamp(value).date().isoformat() for value in index]


def _finite_max(values):
    return float(np.max(values)) if len(values) else None


def _aligned(frame, sessions):
    within = frame.loc[(frame.index >= sessions[0]) & (frame.index <= sessions[-1])]
    ambiguous = within.index.duplicated(keep=False)
    usable = within.loc[~ambiguous].reindex(sessions)
    close = usable.get("close_adj", pd.Series(np.nan, index=sessions))
    valid = np.isfinite(close) & close.gt(0)
    invalid_fields = {}
    for field in ("open", "high", "low", "close", "adj_close", "open_adj", "close_adj", "volume", "adjustment_factor"):
        values = usable.get(field, pd.Series(np.nan, index=sessions))
        finite = np.isfinite(values) & (values.ge(0) if field == "volume" else values.gt(0))
        invalid_fields[field] = _dates(sessions[~finite])
    coverage = {
        "observed_rows": len(within), "distinct_sessions": int(within.index.nunique()),
        "missing_sessions": _dates(sessions.difference(within.index)),
        "duplicate_sessions": _dates(within.index[ambiguous].unique()),
        "off_calendar_sessions": _dates(within.index.difference(sessions)),
        "unusable_adjusted_close_sessions": _dates(sessions[~valid]),
        "usable_adjusted_close_sessions": int(valid.sum()),
        "invalid_or_missing_field_sessions": invalid_fields,
        "complete_numeric_quotes": not any(invalid_fields.values()),
    }
    return usable, close.where(valid), coverage


def _actions(old, new, old_columns, new_columns, field, sessions):
    a = old[field] if field in old_columns else pd.Series(np.nan, index=sessions)
    b = new[field] if field in new_columns else pd.Series(np.nan, index=sessions)
    known_a, known_b = np.isfinite(a) & a.ge(0), np.isfinite(b) & b.ge(0)
    common = known_a & known_b
    changed = common & ~np.isclose(a, b, **TOLERANCES["action"])
    count_a, count_b = int(known_a.sum()), int(known_b.sum())
    status = ("unknown_missing_columns" if field not in old_columns or field not in new_columns else
              "unknown_no_common_finite_observations" if not common.any() else
              "available" if common.all() else "partially_available")
    def events(values, known):
        return [{"session": stamp.date().isoformat(), "value": float(value)}
                for stamp, value in values.loc[known & values.gt(0)].items()]
    return {"evidence_status": status, "evidence": "retained normalized provider action column; no missing value imputation",
        "old_column_present": field in old_columns, "new_column_present": field in new_columns,
        "old_known_sessions": count_a, "new_known_sessions": count_b, "compared_sessions": int(common.sum()),
        "old_observed_events": events(a, known_a), "new_observed_events": events(b, known_b),
        "changed_sessions": _dates(sessions[changed]), "changed_count": int(changed.sum()),
        "availability_changed_sessions": _dates(sessions[known_a != known_b]),
        "max_absolute_difference": _finite_max(np.abs(a[common].to_numpy() - b[common].to_numpy())),
        "no_action_change_established": bool(not changed.any()) if status == "available" else None}


def audit_ticker_overlap(ticker, old, new, sessions):
    """Return one stock's coverage, causal daily returns, action and scale evidence."""
    a, old_close, old_coverage = _aligned(old, sessions)
    b, new_close, new_coverage = _aligned(new, sessions)
    # The previous row is the previous EXPECTED XNYS session. Reindexing before
    # shifting prevents gaps/duplicates from becoming fictitious daily returns.
    old_return, new_return = old_close / old_close.shift(1) - 1, new_close / new_close.shift(1) - 1
    common = np.isfinite(old_return) & np.isfinite(new_return)
    old_available, new_available = np.isfinite(old_return), np.isfinite(new_return)
    changed = common & ~np.isclose(old_return, new_return, **TOLERANCES["adjusted_return"])
    differences = np.abs(old_return[common].to_numpy() - new_return[common].to_numpy())
    returns = {"definition": "close_adj[t] / close_adj[previous_expected_XNYS_session] - 1; no filling",
        "expected_adjacent_pairs": max(0, len(sessions) - 1), "compared_pairs": int(common.sum()),
        "old_available_pairs": int(old_available.sum()), "new_available_pairs": int(new_available.sum()),
        "changed_pairs_over_tolerance": int(changed.sum()), "changed_sessions": _dates(sessions[changed]),
        "availability_changed_sessions": _dates(sessions[old_available != new_available]),
        "max_absolute_difference": _finite_max(differences),
        "stable_on_all_expected_pairs": bool(not changed.any()) if int(common.sum()) == len(sessions) - 1 else None}
    ratios = []
    for field in ("open_adj", "close_adj"):
        if field in a and field in b:
            valid = np.isfinite(a[field]) & np.isfinite(b[field]) & a[field].gt(0) & b[field].gt(0)
            ratios.extend((b.loc[valid, field] / a.loc[valid, field]).tolist())
    ratios = np.asarray(ratios, dtype=float)
    finite_ratios = ratios[np.isfinite(ratios)]
    median = float(np.median(finite_ratios)) if len(finite_ratios) else None
    complete = len(finite_ratios) == 2 * len(sessions)
    stable = bool(np.isclose(finite_ratios, median, **TOLERANCES["price_ratio"]).all()) if complete else None
    unit = bool(np.isclose(median, 1., **TOLERANCES["price_ratio"])) if median is not None else None
    scale = {"definition": "new/old pooled positive finite adjusted open and close ratios",
        "compared_values": len(finite_ratios), "expected_values": 2 * len(sessions),
        "median_new_over_old": median, "max_absolute_deviation_from_median":
        _finite_max(np.abs(finite_ratios - median)) if median is not None else None,
        "stable_on_complete_overlap": stable, "median_is_unit_scale": unit}
    actions = {field: _actions(a, b, set(old), set(new), field, sessions)
               for field in ("dividends", "stock_splits")}
    known_actions = all(item["evidence_status"] == "available" for item in actions.values())
    action_changes = any(item["changed_count"] for item in actions.values())
    actions_status = "available" if known_actions else "unknown_or_partial"
    other = {}
    for field in ("open", "high", "low", "close", "volume"):
        if field not in a or field not in b:
            other[field] = None
        else:
            finite = np.isfinite(a[field]) & np.isfinite(b[field])
            other[field] = int((finite & ~np.isclose(a[field], b[field], **TOLERANCES["other_quote"])).sum())
    coverage_complete = all(not report[key] for report in (old_coverage, new_coverage)
                            for key in ("missing_sessions", "duplicate_sessions", "off_calendar_sessions",
                                        "unusable_adjusted_close_sessions"))
    coverage_complete &= all(report["complete_numeric_quotes"] for report in (old_coverage, new_coverage)) and complete
    findings = []
    if not coverage_complete:
        findings.append("incomplete_or_ambiguous_coverage")
    if not known_actions:
        findings.append("unknown_or_partial_action_evidence")
    if action_changes:
        findings.append("corporate_action_revision")
    if changed.any():
        findings.append("adjusted_return_revision")
    if stable is False:
        findings.append("nonuniform_adjusted_price_revision")
    if other.get("volume"):
        findings.append("volume_revision")
    if not coverage_complete:
        classification = "incomplete_or_ambiguous_overlap"
    elif action_changes:
        classification = "corporate_action_revision"
    elif changed.any() or stable is False or other.get("volume"):
        classification = "local_or_nonuniform_history_revision"
    elif not known_actions:
        classification = "unknown_action_evidence"
    elif stable is True and unit is False:
        classification = "stable_adjusted_price_scale_change"
    elif any(value for field, value in other.items() if field != "volume"):
        classification = "other_quote_revision"
    else:
        classification = "unchanged_within_tolerance"
    return {"ticker": ticker, "coverage": {"expected_sessions": len(sessions), "old": old_coverage,
            "new": new_coverage, "complete": coverage_complete}, "adjusted_daily_returns": returns,
        "adjusted_price_scale": scale, "corporate_actions": {"evidence_status": actions_status, **actions},
        "other_quote_changed_counts": other, "classification": classification, "findings": findings,
        "interpretation": "descriptive revision evidence; not an automatic repair, exclusion or pass/fail rule"}
