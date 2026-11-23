"""Auditable expanding-window splits using entry dates and mature outcomes."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from stockrank.features import FEATURES, FEATURE_GROUPS


TIMEZONE = "America/New_York"
VALIDATION_YEARS = (2020, 2021, 2022, 2023)
SESSION_COLUMNS = ("signal_session", "entry_session", "exit_session")
TIME_COLUMNS = ("signal_time", "entry_time", "exit_time", "feature_time_max",
                "label_maturity_time", "label_available_time")
BOOL_COLUMNS = ("quote_valid", "history_61_valid", "eligible", "label_available",
                "supervised_eligible", "ranking_eligible")


@dataclass(frozen=True)
class FoldSplit:
    """Selected rows and a decision record for every source observation."""

    train: pd.DataFrame
    validation: pd.DataFrame
    assignments: pd.DataFrame
    metadata: dict


@dataclass(frozen=True)
class FinalFitSplit:
    """All mature development rows and their auditable final-fit membership."""

    train: pd.DataFrame
    assignments: pd.DataFrame
    metadata: dict


def _timestamps(values: pd.Series, name: str, *, session: bool = False) -> pd.Series:
    """Do not silently interpret a timezone-free execution time as UTC."""
    allow_missing = name == "label_available_time"
    if not allow_missing and values.isna().any():
        raise ValueError(f"Missing {name}")
    for value in values.dropna():
        if not isinstance(value, (str, pd.Timestamp, np.datetime64)):
            # Python datetime objects are accepted by pandas but not numbers/bools.
            if not isinstance(value, datetime):
                raise ValueError(f"Invalid timestamp in {name}")
        try:
            stamp = pd.Timestamp(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid timestamp in {name}") from exc
        if pd.isna(stamp) or ((stamp.tzinfo is not None) == session):
            expected = "timezone-naive sessions" if session else "timezone-aware times"
            raise ValueError(f"{name} requires {expected}")
        if session and stamp != stamp.normalize():
            raise ValueError(f"{name} requires normalized session dates")
    try:
        return pd.to_datetime(values, format="mixed", utc=not session, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid timestamp in {name}") from exc


def _booleans(values: pd.Series, name: str) -> pd.Series:
    def parse(value):
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
            return value.strip().lower() == "true"
        raise ValueError(f"{name} must contain explicit True/False flags")
    return values.map(parse).astype(bool)


def validate_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Copy and parse a development panel without filling or discarding rows.

    This validates the panel's recorded timing/eligibility contract; it cannot
    reconstruct the underlying price history or establish point-in-time prices.
    """
    required = {"ticker", "label", *SESSION_COLUMNS, *TIME_COLUMNS, *BOOL_COLUMNS, *FEATURES}
    if not isinstance(panel, pd.DataFrame) or not panel.columns.is_unique:
        raise ValueError("Panel must be a DataFrame with unique columns")
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(f"Missing panel fields: {sorted(missing)}")
    if panel.empty:
        raise ValueError("Development panel is empty")
    result = panel.copy(deep=True).reset_index(drop=True)
    if result["ticker"].isna().any() or not result["ticker"].map(
        lambda x: isinstance(x, str) and bool(x) and x == x.strip() and "|" not in x
    ).all():
        raise ValueError("ticker must be a nonempty, unambiguous string")
    for name in SESSION_COLUMNS:
        result[name] = _timestamps(result[name], name, session=True)
    for name in TIME_COLUMNS:
        result[name] = _timestamps(result[name], name)
    for name in BOOL_COLUMNS:
        result[name] = _booleans(result[name], name)
    for name in (*FEATURES, "label"):
        try:
            values = result[name]
            if (values.dtype.kind in "bcmM" or
                    (values.dtype.kind == "O" and
                     values.map(lambda v: isinstance(v, (bool, np.bool_, complex, np.complexfloating))).any())):
                raise ValueError("Expected real-valued numbers")
            result[name] = pd.to_numeric(values, errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric panel field: {name}") from exc

    keys = result["ticker"] + "|" + result["signal_session"].dt.strftime("%Y-%m-%d")
    if keys.duplicated().any():
        raise ValueError("Duplicate ticker/signal_session key")
    if "row_id" in result and not result["row_id"].eq(keys).all():
        raise ValueError("row_id disagrees with ticker/signal_session")
    result["row_id"] = keys
    for session, time in zip(SESSION_COLUMNS, ("signal_time", "entry_time", "exit_time")):
        local_date = result[time].dt.tz_convert(TIMEZONE).dt.tz_localize(None).dt.normalize()
        if not result[session].eq(local_date).all():
            raise ValueError(f"{session} disagrees with New York date of {time}")
    if not ((result["feature_time_max"] <= result["signal_time"])
            & (result["signal_time"] < result["entry_time"])
            & (result["entry_time"] < result["exit_time"])).all():
        raise ValueError("Expected feature_time_max <= signal_time < entry_time < exit_time")
    if not result["label_maturity_time"].eq(result["exit_time"]).all():
        raise ValueError("label_maturity_time must equal the scheduled exit_time")
    if np.isinf(result["label"]).any():
        raise ValueError("Infinite label")
    available = result["label_available"]
    if not available.eq(np.isfinite(result["label"])).all():
        raise ValueError("label_available disagrees with finite label")
    if (not result.loc[available, "label_available_time"].eq(result.loc[available, "exit_time"]).all()
            or result.loc[~available, "label_available_time"].notna().any()):
        raise ValueError("label_available_time must equal exit_time only for available labels")
    finite_features = np.isfinite(result[list(FEATURES)]).all(axis=1)
    if (result["history_61_valid"] & ~result["quote_valid"]).any():
        raise ValueError("history_61_valid requires a valid signal quote")
    if not result["eligible"].eq(result["history_61_valid"] & finite_features).all():
        raise ValueError("eligible must use shared history and all 15 finite features")
    if not result["supervised_eligible"].eq(result["eligible"] & available).all():
        raise ValueError("supervised_eligible disagrees with signal and label flags")

    holdout_start = pd.Timestamp("2024-01-01", tz=TIMEZONE).tz_convert("UTC")
    if (result["entry_time"] >= holdout_start).any():
        raise ValueError("Development splits cannot include 2024–2025 holdout entries")
    if (available & (result["exit_time"] >= holdout_start)).any():
        raise ValueError("Development labels cannot use holdout exit prices")
    # A week is one cross-section; per-stock timestamps cannot route it differently.
    grouped = result.groupby("signal_session", sort=False)
    shared = ("signal_time", "entry_session", "entry_time", "exit_session", "exit_time",
              "label_maturity_time", "ranking_eligible")
    if grouped[list(shared)].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Mixed timestamps or ranking flags within one signal week")
    iso = result["signal_session"].dt.isocalendar()
    if result.groupby([iso.year, iso.week])["signal_session"].nunique().gt(1).any():
        raise ValueError("Multiple signal sessions within the same ISO week")
    if "eligible_count" in result:
        expected = grouped["eligible"].transform("sum")
        if not result["eligible_count"].eq(expected).all():
            raise ValueError("eligible_count disagrees with the recorded signal cross-section")
    return result.sort_values(["signal_session", "ticker"]).reset_index(drop=True)


def load_panel(path: str | Path) -> pd.DataFrame:
    """Read a panel CSV; callers verify its snapshot manifest before use."""
    path = Path(path)
    return validate_panel(pd.read_csv(path / "panel.csv" if path.is_dir() else path))


def split_panel(panel: pd.DataFrame, validation_year: int) -> FoldSplit:
    """Split one development fold; validation missing labels remain observable."""
    if (isinstance(validation_year, bool) or not isinstance(validation_year, (int, np.integer))
            or validation_year not in VALIDATION_YEARS):
        raise ValueError("validation_year must be one of 2020, 2021, 2022, 2023")
    frame = validate_panel(panel)
    train_start, validation_start, validation_end = (
        pd.Timestamp(f"{year}-01-01", tz=TIMEZONE).tz_convert("UTC")
        for year in (2016, validation_year, validation_year + 1)
    )
    entry = frame["entry_time"]
    training = (entry >= train_start) & (entry < validation_start)
    validation = (entry >= validation_start) & (entry < validation_end)
    roles = pd.Series(np.select([training, validation], ["train", "validation"],
                               default="outside_fold"), index=frame.index)
    reasons = pd.Series("", index=frame.index, dtype="str")

    def exclude(mask, reason):
        previous = reasons.loc[mask]
        reasons.loc[mask] = np.where(previous.eq(""), reason, previous + ";" + reason)

    exclude(entry < train_start, "entry_before_training_start")
    exclude(entry >= validation_end, "entry_after_validation_period")
    exclude((training | validation) & ~frame["eligible"], "signal_ineligible")
    exclude(training & ~frame["label_available"], "label_unavailable")
    late_label = ((frame["exit_time"] >= validation_start)
                  | (frame["label_maturity_time"] >= validation_start)
                  | (frame["label_available_time"] >= validation_start))
    exclude(training & late_label, "label_not_mature_before_validation")
    exclude(validation & (frame["exit_time"] >= validation_end),
            "holding_period_crosses_validation_end")
    selected = reasons.eq("")
    assignments = frame[["row_id", "ticker", *SESSION_COLUMNS, *TIME_COLUMNS,
                         "eligible", "label_available", "ranking_eligible"]].copy()
    assignments["candidate_role"] = roles
    assignments["split"] = roles.where(selected, "excluded")
    assignments["exclusion_reason"] = reasons
    train = frame.loc[selected & training].copy().reset_index(drop=True)
    valid = frame.loc[selected & validation].copy().reset_index(drop=True)
    metadata = {
        "validation_year": int(validation_year), "timezone": TIMEZONE,
        "train_start": train_start.isoformat(), "validation_start": validation_start.isoformat(),
        "validation_end": validation_end.isoformat(), "boundary_rule": "label times strictly before cutoff",
        "source_rows": len(frame), "train_rows": len(train), "validation_rows": len(valid),
        "excluded_rows": int((~selected).sum()),
        "validation_label_available_rows": int(valid["label_available"].sum()),
        "validation_missing_label_rows": int((~valid["label_available"]).sum()),
        "candidate_rows": {str(k): int(v) for k, v in roles.value_counts().items()},
        "exclusion_counts": {str(k): int(v) for k, v in reasons.loc[~selected].value_counts().items()},
        "feature_groups": {name: list(features) for name, features in FEATURE_GROUPS.items()},
    }
    return FoldSplit(train, valid, assignments, metadata)


def split_final_fit(panel: pd.DataFrame) -> FinalFitSplit:
    """Select the complete development period once, including internal year crossings.

    The existing panel validator still rejects labels using holdout exit prices.
    Scheduled exits into 2024 are allowed only with unavailable labels, and their
    rows remain in the membership record rather than silently disappearing.
    """
    frame = validate_panel(panel)
    train_start = pd.Timestamp("2016-01-01", tz=TIMEZONE).tz_convert("UTC")
    cutoff = pd.Timestamp("2024-01-01", tz=TIMEZONE).tz_convert("UTC")
    entry = frame["entry_time"]
    candidate = (entry >= train_start) & (entry < cutoff)
    roles = pd.Series(np.where(candidate, "train", "outside_final_fit"), index=frame.index)
    reasons = pd.Series("", index=frame.index, dtype="str")

    def exclude(mask, reason):
        previous = reasons.loc[mask]
        reasons.loc[mask] = np.where(previous.eq(""), reason, previous + ";" + reason)

    exclude(entry < train_start, "entry_before_training_start")
    exclude(entry >= cutoff, "entry_after_final_fit_period")
    exclude(candidate & ~frame["eligible"], "signal_ineligible")
    exclude(candidate & ~frame["label_available"], "label_unavailable")
    late_label = ((frame["exit_time"] >= cutoff)
                  | (frame["label_maturity_time"] >= cutoff)
                  | (frame["label_available_time"] >= cutoff))
    exclude(candidate & late_label, "label_not_mature_before_final_fit")
    selected = candidate & reasons.eq("")
    assignments = frame[["row_id", "ticker", *SESSION_COLUMNS, *TIME_COLUMNS,
                         "eligible", "label_available", "ranking_eligible"]].copy()
    assignments["candidate_role"] = roles
    assignments["split"] = np.where(selected, "train", "excluded")
    assignments["exclusion_reason"] = reasons
    train = frame.loc[selected].copy().reset_index(drop=True)
    metadata = {
        "purpose": "final_fit_split", "timezone": TIMEZONE,
        "train_start": train_start.isoformat(), "train_end": cutoff.isoformat(),
        "label_cutoff": cutoff.isoformat(),
        "boundary_rule": "entry in [train_start, train_end); label times strictly before cutoff",
        "source_rows": len(frame), "train_rows": len(train),
        "excluded_rows": int((~selected).sum()),
        "candidate_rows": {str(k): int(v) for k, v in roles.value_counts().items()},
        "exclusion_counts": {str(k): int(v) for k, v in reasons.loc[~selected].value_counts().items()},
        "feature_groups": {name: list(features) for name, features in FEATURE_GROUPS.items()},
    }
    return FinalFitSplit(train, assignments, metadata)
