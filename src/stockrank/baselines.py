"""Label-independent zero-return and raw-momentum prediction baselines."""

import numpy as np
import pandas as pd

from stockrank.features import FEATURES
from stockrank.splits import TIMEZONE, _booleans, _timestamps


def baseline_policy(specification: str) -> dict:
    """Return fixed metric scope; baseline predictions do not perform evaluation."""
    if not isinstance(specification, str) or specification not in {"B0", "B1"}:
        raise ValueError("Baseline specification must be B0 or B1; B2 is a portfolio benchmark")
    if specification == "B0":
        return {
            "specification": "B0", "name": "zero_return", "formula": "0.0",
            "purpose": "MSE reference in return units; constant ranking is undefined",
            "allowed_metrics": ["mse"], "rank_ic_defined": False,
            "constant_prediction_is_failure": False, "uses_preprocessing": False,
        }
    if specification == "B1":
        return {
            "specification": "B1", "name": "momentum_20", "formula": "raw ret_20",
            "purpose": "Fixed 20-session momentum ranking; not a calibrated weekly-return forecast",
            "allowed_metrics": ["rank_ic"],
            "rank_ic_condition": "nonconstant scores on an evaluable cross-section",
            "uses_preprocessing": False,
        }


def _signal_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Validate signal-time eligibility without accessing any outcome fields.

    History flags are a recorded upstream contract, not proof of the original
    61-session price history. All 15 feature columns must obey the same mask.
    """
    required = {"ticker", "signal_session", "signal_time", "feature_time_max",
                "quote_valid", "history_61_valid", "eligible", *FEATURES}
    if not isinstance(rows, pd.DataFrame) or not rows.columns.is_unique:
        raise ValueError("Baseline rows must be a DataFrame with unique columns")
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"Missing baseline signal fields: {sorted(missing)}")
    # Copy only signal fields: labels and scheduled future timestamps are irrelevant.
    selected = sorted(required)
    selected.extend(name for name in ("row_id", "eligible_count") if name in rows)
    result = rows.loc[:, selected].copy(deep=True)
    if result["ticker"].isna().any() or not result["ticker"].map(
        lambda value: isinstance(value, str) and bool(value) and value == value.strip() and "|" not in value
    ).all():
        raise ValueError("ticker must be a nonempty, unambiguous string")
    result["signal_session"] = _timestamps(result["signal_session"], "signal_session", session=True)
    for name in ("signal_time", "feature_time_max"):
        result[name] = _timestamps(result[name], name)
    for name in ("quote_valid", "history_61_valid", "eligible"):
        result[name] = _booleans(result[name], name)
    for name in FEATURES:
        values = result[name]
        if (pd.api.types.is_bool_dtype(values.dtype) or pd.api.types.is_complex_dtype(values.dtype)
                or (pd.api.types.is_object_dtype(values.dtype)
                    and values.map(lambda value: isinstance(value, (bool, np.bool_))).any())):
            raise ValueError(f"Feature {name} must contain real numeric values")
        try:
            numeric = pd.to_numeric(values, errors="raise")
            if pd.api.types.is_bool_dtype(numeric.dtype) or pd.api.types.is_complex_dtype(numeric.dtype):
                raise ValueError("Non-real feature")
            result[name] = numeric.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature {name} must contain real numeric values") from exc

    dates = result.signal_time.dt.tz_convert(TIMEZONE).dt.tz_localize(None).dt.normalize()
    if not result.signal_session.eq(dates).all():
        raise ValueError("signal_session disagrees with New York date of signal_time")
    if not result.feature_time_max.le(result.signal_time).all():
        raise ValueError("feature_time_max must not exceed signal_time")
    keys = result.ticker + "|" + result.signal_session.dt.strftime("%Y-%m-%d")
    if keys.duplicated().any():
        raise ValueError("Duplicate ticker/signal_session key")
    if "row_id" in result and not result.row_id.eq(keys).all():
        raise ValueError("row_id disagrees with ticker/signal_session")
    result["row_id"] = keys
    finite_features = np.isfinite(result[list(FEATURES)]).all(axis=1)
    if (result.history_61_valid & ~result.quote_valid).any():
        raise ValueError("history_61_valid requires a valid signal quote")
    if not result.eligible.eq(result.history_61_valid & finite_features).all():
        raise ValueError("eligible must use shared history and all 15 finite features")
    grouped = result.groupby("signal_session", sort=False)
    if grouped.signal_time.nunique().gt(1).any():
        raise ValueError("Mixed signal timestamps within one week")
    iso = result.signal_session.dt.isocalendar()
    if result.groupby([iso.year, iso.week]).signal_session.nunique().gt(1).any():
        raise ValueError("Multiple signal sessions within the same ISO week")
    if "eligible_count" in result and not result.eligible_count.eq(grouped.eligible.transform("sum")).all():
        raise ValueError("eligible_count disagrees with the signal cross-section")
    return result


def predict_baseline(rows: pd.DataFrame, specification: str = "B0") -> pd.DataFrame:
    """Preserve every input position; eligible signals predict without future labels.

    Ineligible rows receive NaN plus an explicit status. The momentum score is
    the raw, unscaled ret_20; neither baseline uses the ranking sample-size gate.
    """
    baseline_policy(specification)
    signals = _signal_rows(rows)
    eligible = signals.eligible.to_numpy(dtype=bool)
    scores = np.zeros(len(signals), dtype=float) if specification == "B0" else signals.ret_20.to_numpy(copy=True)
    scores[~eligible] = np.nan
    return pd.DataFrame({
        "row_id": signals.row_id.to_numpy(), "specification": specification,
        "prediction": scores, "eligible": eligible,
        "status": np.where(eligible, "ok", "signal_ineligible"),
    }, index=rows.index.copy())
