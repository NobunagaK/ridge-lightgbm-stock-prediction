"""Causal daily price/volume features on a complete exchange-session grid."""

import numpy as np
import pandas as pd

RETURNS = ("ret_1", "ret_5", "ret_20", "ret_60")
PRICE_RISK = ("ma_gap_5", "ma_gap_20", "ma_gap_60", "vol_5", "vol_20", "vol_60", "price_position_20")
VOLUME = ("rel_volume_5", "rel_volume_20", "rel_volume_60", "volume_trend_5_20")
FEATURE_GROUPS = {"F1": RETURNS, "F2": RETURNS + PRICE_RISK, "F3": RETURNS + PRICE_RISK + VOLUME}
FEATURES = FEATURE_GROUPS["F3"]
QUOTE_COLUMNS = ("open", "high", "low", "close", "adj_close", "open_adj", "close_adj", "volume")


def quote_validity(frame: pd.DataFrame) -> pd.Series:
    """Ambiguous duplicates and inconsistent quotes are unusable, never repaired."""
    missing = set(QUOTE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing normalized quote fields: {sorted(missing)}")
    prices = frame[list(QUOTE_COLUMNS[:-1])]
    valid = (np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1)
             & np.isfinite(frame["volume"]) & frame["volume"].ge(0)
             & frame["low"].le(frame[["open", "close"]].min(axis=1))
             & frame["high"].ge(frame[["open", "close"]].max(axis=1))
             & frame["low"].le(frame["high"]) & ~frame.index.duplicated(keep=False))
    # The snapshot normalizer must have applied the adjustment exactly once.
    valid &= np.isclose(frame["close_adj"], frame["adj_close"], rtol=1e-10, atol=1e-12)
    valid &= np.isclose(frame["open_adj"], frame["open"] * frame["adj_close"] / frame["close"],
                        rtol=1e-10, atol=1e-12)
    return valid.fillna(False)


def session_quotes(frame: pd.DataFrame, sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.Series]:
    """Map exact dates; missing/duplicate sessions cannot become adjacent rows."""
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is not None or frame.index.hasnans:
        raise ValueError("Quote index must contain timezone-naive normalized session dates")
    if not frame.index.equals(frame.index.normalize()):
        raise ValueError("Quote index must contain daily session dates")
    if not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("Calendar sessions must be unique and increasing")
    valid = quote_validity(frame)
    unique = ~frame.index.duplicated(keep=False)
    grid = frame.loc[unique].reindex(sessions)
    valid = valid.loc[unique].reindex(sessions, fill_value=False).astype(bool)
    return grid, valid


def daily_features(frame: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Compute all 15 features first, then one shared 61-session eligibility mask."""
    grid, valid = session_quotes(frame, sessions)
    close = grid["close_adj"].where(valid)
    volume = grid["volume"].where(valid)
    daily_return = close / close.shift(1) - 1
    result = pd.DataFrame(index=sessions)
    for horizon in (1, 5, 20, 60):
        consecutive = valid.rolling(horizon + 1, min_periods=horizon + 1).sum().eq(horizon + 1)
        result[f"ret_{horizon}"] = (close / close.shift(horizon) - 1).where(consecutive)
    for horizon in (5, 20, 60):
        result[f"ma_gap_{horizon}"] = close / close.rolling(horizon).mean() - 1
        result[f"vol_{horizon}"] = daily_return.rolling(horizon).std(ddof=1)
        average = volume.rolling(horizon).mean()
        result[f"rel_volume_{horizon}"] = volume / average.where(average > 0) - 1
    low, high = close.rolling(20).min(), close.rolling(20).max()
    spread = high - low
    result["price_position_20"] = ((close - low) / spread.where(spread > 0)).where(spread.ne(0), 0.5)
    result["price_position_20"] = result["price_position_20"].where(spread.notna())
    mean20 = volume.rolling(20).mean()
    result["volume_trend_5_20"] = volume.rolling(5).mean() / mean20.where(mean20 > 0) - 1
    result = result[list(FEATURES)].replace([np.inf, -np.inf], np.nan)
    history = valid.rolling(61, min_periods=61).sum().eq(61)
    finite = np.isfinite(result).all(axis=1)
    result["quote_valid"] = valid
    result["history_61_valid"] = history
    result["eligible"] = history & finite
    reasons = pd.Series("", index=sessions, dtype="str")
    reasons.loc[~valid] = "invalid_or_missing_signal_quote"
    enough_calendar = pd.Series(np.arange(len(sessions)) >= 60, index=sessions)
    reasons.loc[valid & ~enough_calendar] = "insufficient_61_sessions"
    reasons.loc[valid & enough_calendar & ~history] = "invalid_or_missing_61_session_history"
    reasons.loc[history & ~finite] = "nonfinite_features_or_zero_mean_volume"
    result["eligibility_reason"] = reasons
    return result
