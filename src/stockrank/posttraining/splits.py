"""Complete weekly A/B/V cross-sections with cutoff-specific label availability."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stockrank.features import FEATURES
from stockrank.metrics import build_evaluation_mask
from stockrank.splits import SESSION_COLUMNS, TIME_COLUMNS, TIMEZONE, VALIDATION_YEARS, validate_panel


@dataclass(frozen=True)
class PosttrainingSplit:
    """Intervals keep signal rows; only mature finite outcomes may train a model."""

    a: pd.DataFrame
    b: pd.DataFrame
    validation: pd.DataFrame
    c_sup: pd.DataFrame
    membership: pd.DataFrame
    metadata: dict


def _midnight(year: int) -> pd.Timestamp:
    return pd.Timestamp(f"{year}-01-01", tz=TIMEZONE).tz_convert("UTC")


def _bounds(validation_year: int | None) -> dict:
    if validation_year is not None and (
            isinstance(validation_year, (bool, np.bool_))
            or not isinstance(validation_year, (int, np.integer))
            or validation_year not in VALIDATION_YEARS):
        raise ValueError("validation_year must be 2020/2021/2022/2023 or None for final A/B")
    year = 2024 if validation_year is None else int(validation_year)
    return {
        "validation_year": None if validation_year is None else year,
        "mode": "final" if validation_year is None else "development",
        "timezone": TIMEZONE,
        "a_start": _midnight(2016).isoformat(), "a_end": _midnight(year - 2).isoformat(),
        "b_start": _midnight(year - 2).isoformat(), "b_end": _midnight(year).isoformat(),
        "validation_start": _midnight(year).isoformat(),
        "validation_end": None if validation_year is None else _midnight(year + 1).isoformat(),
        "c_sup_start": _midnight(2016).isoformat(), "c_sup_end": _midnight(year).isoformat(),
        "a_internal_validation_year": year - 3,
        "c_sup_internal_validation_year": year - 1,
    }


def _append_reason(reasons: pd.Series, mask: pd.Series, reason: str) -> None:
    previous = reasons.loc[mask]
    reasons.loc[mask] = np.where(previous.eq(""), reason, previous + ";" + reason)


def _window(frame: pd.DataFrame, start, end, role: str) -> pd.DataFrame:
    """Mask unavailable outcomes, retaining full weeks and original reason fields.

    Original future *values* are deliberately not copied to an alternate column.
    Auditing keeps availability/reason/time information, not a training-label bypass.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    rows = frame.loc[frame.entry_time.ge(start) & frame.entry_time.lt(end)].copy().reset_index(drop=True)
    if "source_label_available" not in rows:
        rows["source_label_available"] = rows.label_available
    if "source_label_reason" not in rows:
        rows["source_label_reason"] = rows.get("label_reason", pd.Series("", index=rows.index)).fillna("").astype(str)
    reasons = rows.get("label_reason", pd.Series("", index=rows.index)).fillna("").astype(str)
    late = (rows.exit_time.ge(end) | rows.label_maturity_time.ge(end)
            | rows.label_available_time.ge(end))
    original_available = rows.label_available.copy()
    allowed = original_available & ~late
    _append_reason(reasons, ~original_available & reasons.eq(""), "label_unavailable")
    _append_reason(reasons, late, "label_not_mature_before_" + role + "_end")
    rows.loc[~allowed, "label"] = np.nan
    rows["label_available"] = allowed.astype(bool)
    rows["label_available_time"] = rows.label_available_time.where(allowed)
    rows["supervised_eligible"] = rows.eligible & allowed
    rows["label_reason"] = reasons
    return rows


def _internal_windows(rows: pd.DataFrame, validation_year: int) -> dict[str, pd.DataFrame]:
    """Use the same nested cutoff masks for selection and its row-level audit."""
    return {
        "train": _window(rows, _midnight(2016), _midnight(validation_year), "internal_train"),
        "validation": _window(rows, _midnight(validation_year), _midnight(validation_year + 1),
                              "internal_validation"),
    }


def split_posttraining(panel: pd.DataFrame, validation_year: int | None) -> PosttrainingSplit:
    """Prepare one registered development fold, or final 2016–2021 / 2022–2023 A/B.

    C-SUP is selected from the original full interval, so it can use outcomes
    crossing the internal A/B boundary once mature at its own later cutoff.
    No returned frame changes signal eligibility because a future label is absent.
    """
    boundaries = _bounds(validation_year)
    frame = validate_panel(panel)
    # Validate the 40-stock flag on complete signal cross-sections before any slicing.
    build_evaluation_mask(frame)
    ranges = {name: (boundaries[name + "_start"], boundaries[name + "_end"])
              for name in ("a", "b", "c_sup")}
    ranges["validation"] = (boundaries["validation_start"],
                            boundaries["validation_end"] or boundaries["validation_start"])
    intervals = {name: _window(frame, start, end, name) for name, (start, end) in ranges.items()}
    for parent in ("a", "c_sup"):
        year = boundaries[parent + "_internal_validation_year"]
        for role, rows in _internal_windows(intervals[parent], year).items():
            name = parent + "_internal_" + role
            intervals[name] = rows
            ranges[name] = ((_midnight(2016), _midnight(year)) if role == "train"
                            else (_midnight(year), _midnight(year + 1)))
    membership = frame[["row_id", "ticker", *SESSION_COLUMNS, *TIME_COLUMNS,
                        "eligible", "label_available", "ranking_eligible"]].copy()
    membership = membership.rename(columns={"label_available": "source_label_available"})
    membership["source_label_reason"] = frame.get("label_reason", pd.Series("", index=frame.index)).fillna("").astype(str)
    metadata = {
        "schema_version": 1, "purpose": "posttraining_split", **boundaries,
        "feature_names": list(FEATURES), "source_rows": len(frame),
        "label_rule": "exit, maturity and availability strictly before interval end",
        "ranking_rule": "signal eligible >= 40; mature finite labels >= 2; nonconstant target",
        "holdout_accessed": False,
    }
    for name, rows in intervals.items():
        mask = build_evaluation_mask(rows)
        indexed = rows.set_index("row_id")
        selected = frame.row_id.isin(indexed.index)
        available = frame.row_id.isin(rows.loc[rows.label_available, "row_id"])
        supervised = frame.eligible & available & selected
        ranked = frame.row_id.isin(rows.loc[mask.evaluation_eligible, "row_id"])
        reasons = pd.Series("", index=frame.index, dtype="str")
        start, end = map(pd.Timestamp, ranges[name])
        _append_reason(reasons, frame.entry_time.lt(start), "entry_before_" + name + "_start")
        _append_reason(reasons, frame.entry_time.ge(end), "entry_after_" + name + "_end")
        _append_reason(reasons, selected & ~frame.eligible, "signal_ineligible")
        row_reasons = frame.row_id.map(indexed.label_reason).astype("string").fillna("")
        invalid_label = selected & ~available
        for position in frame.index[invalid_label]:
            reason = row_reasons.loc[position] or "label_unavailable"
            reasons.loc[position] = ";".join(filter(None, (reasons.loc[position], reason)))
        membership[name + "_member"] = selected
        membership[name + "_label_available"] = available
        membership[name + "_supervised_eligible"] = supervised
        membership[name + "_rank_eligible"] = ranked
        membership[name + "_exclusion_reason"] = reasons
        metadata[name + "_rows"] = len(rows)
        metadata[name + "_supervised_rows"] = int(rows.supervised_eligible.sum())
        metadata[name + "_rank_weeks"] = int(rows.loc[mask.evaluation_eligible, "signal_session"].nunique())
    extra = membership.c_sup_supervised_eligible & ~(
        membership.a_supervised_eligible | membership.b_supervised_eligible)
    membership["c_sup_internal_boundary_extra"] = extra
    metadata["c_sup_internal_boundary_extra_rows"] = int(extra.sum())
    metadata["c_sup_internal_boundary_extra_row_ids"] = membership.loc[extra, "row_id"].tolist()
    return PosttrainingSplit(intervals["a"], intervals["b"], intervals["validation"],
                             intervals["c_sup"], membership, metadata)
