"""Synthetic, independent data-engineering lessons using production primitives."""

from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stockrank.audit import audit_history, normalize_history
from stockrank.calendar import trading_schedule, weekly_windows
from stockrank.config import DataConfig
from stockrank.features import FEATURES, FEATURE_GROUPS, daily_features, session_quotes
from stockrank.labels import opening_returns
from stockrank.panel import weekly_panel
from stockrank.universe import select_universe


STEPS = ("records", "adjustments", "audit_failures", "calendar_gap", "feature_math",
         "warmup", "causality", "weekly_labels", "panel_missing", "selection_bias")


def _raw(sessions, close=None, volume=None):
    count = len(sessions)
    close = np.asarray(close if close is not None else 100. + np.arange(count), dtype=float)
    volume = np.asarray(volume if volume is not None else 1000. + 10 * np.arange(count), dtype=float)
    return pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1,
                         "Close": close, "Adj Close": close, "Volume": volume,
                         "Dividends": 0., "Stock Splits": 0.}, index=sessions.rename("session"))


def _safe(value):
    """Keep missingness explicit while crossing the notebook subprocess boundary."""
    if isinstance(value, pd.DataFrame):
        return _safe(value.to_dict(orient="records"))
    if isinstance(value, (pd.Series, np.ndarray)):
        return _safe(value.tolist())
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if value is pd.NaT or value is None:
        return None
    if isinstance(value, (pd.Timestamp, date)):
        return value.isoformat()
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _records():
    sessions = trading_schedule("2020-08-31", "2020-09-05").index
    raw = _raw(sessions, [100., 102., 101., 104., 103.])
    original = raw.copy(deep=True)
    normalized = normalize_history(raw)
    pd.testing.assert_frame_equal(raw, original)
    assert normalized.index.is_unique and len(normalized) == 5
    assert normalized["close_adj"].equals(normalized["adj_close"])
    return {"raw": raw.reset_index(), "normalized": normalized.reset_index(),
            "unique_key": "ticker + session", "raw_unchanged": True,
            "units": [{"field": "OHLC / Adj Close", "unit": "provider price units"},
                      {"field": "Volume", "unit": "provider share units; unchanged"},
                      {"field": "adjustment_factor", "unit": "dimensionless"}]}


def _adjustments():
    sessions = trading_schedule("2020-08-31", "2020-09-02").index
    raw = _raw(sessions, [200., 50.], [1000., 4000.])
    raw["Adj Close"] = [50., 50.]
    raw.loc[sessions[1], "Stock Splits"] = 4.
    adjusted = normalize_history(raw)
    preadjusted = _raw(sessions, [50., 50.], [4000., 4000.])
    preadjusted["Stock Splits"] = [0., 4.]
    already = normalize_history(preadjusted)
    dividend = _raw(sessions, [100., 99.], [1000., 1000.])
    dividend["Adj Close"] = [99., 99.]
    dividend["Dividends"] = [0., 1.]
    div = normalize_history(dividend)
    np.testing.assert_allclose(adjusted.close_adj, [50., 50.])
    np.testing.assert_allclose(already.adjustment_factor, [1., 1.])
    np.testing.assert_allclose(div.volume, dividend.Volume)
    return {"split_raw": raw.reset_index(), "split_normalized": adjusted.reset_index(),
            "already_adjusted": already.reset_index(), "dividend": div.reset_index(),
            "paths": {"raw": adjusted.close, "adjusted_once": adjusted.close_adj,
                      "wrong_double_adjustment": [12.5, 50.]},
            "checks": [{"quantity": "raw split return", "value": 50 / 200 - 1},
                       {"quantity": "adjusted return", "value": 50 / 50 - 1},
                       {"quantity": "wrong double-adjusted return", "value": 50 / 12.5 - 1},
                       {"quantity": "split-compatible dollar volume before", "value": 200 * 1000},
                       {"quantity": "split-compatible dollar volume after", "value": 50 * 4000}],
            "assumption": "Illustrative provider conventions, not a Yahoo historical record"}


def _audit_failures():
    sessions = trading_schedule("2020-08-24", "2020-09-04").index
    raw = _raw(sessions)
    raw = raw.drop(sessions[1])
    raw.loc[sessions[3], "Volume"] = -1.
    raw.loc[sessions[4], "High"] = raw.loc[sessions[4], "Low"] - 1
    raw.loc[sessions[5], "Open"] = 0.
    raw = pd.concat([raw, raw.loc[[sessions[2]]]]).sort_index()
    normalized = normalize_history(raw)
    config = DataConfig(Path("synthetic-not-written.yaml"), ("DEMO",),
                        date(2020, 8, 24), date(2020, 9, 4), "XNYS", 1., Path("unused"), .5)
    report = audit_history(normalized, config)
    grid, valid = session_quotes(normalized, sessions)
    assert report["counts"]["duplicate_rows"] == 2
    assert report["counts"]["missing_sessions"] == 1
    assert len(raw) == len(normalized) and len(grid) == len(sessions)
    assert not valid.loc[sessions[1:6]].any()
    shown = grid[["open", "high", "low", "close_adj", "volume"]].copy()
    shown["quote_valid"] = valid
    return {"raw": raw.reset_index(), "calendar_grid": shown.reset_index(),
            "counts": [{"issue": key, "count": value} for key, value in report["counts"].items()],
            "audit": report, "raw_rows_preserved": len(normalized),
            "duplicate_policy": "Both ambiguous rows remain in raw; neither supplies the calculation grid"}


def _calendar_gap():
    sessions = trading_schedule("2020-08-31", "2020-09-09").index
    raw = _raw(sessions, 100. + 2 * np.arange(len(sessions)))
    observed = normalize_history(raw.drop(sessions[2]))
    features = daily_features(observed, sessions)
    grid, _ = session_quotes(observed, sessions)
    wrong = observed.close_adj.pct_change(fill_method=None).reindex(sessions)
    filled = grid.close_adj.ffill().pct_change(fill_method=None)
    assert pd.isna(features.ret_1.iloc[2]) and pd.isna(features.ret_1.iloc[3])
    assert np.isclose(wrong.iloc[3], 106 / 102 - 1)
    assert filled.iloc[2] == 0
    return {"rows": pd.DataFrame({"session": sessions, "observed_close": grid.close_adj.to_numpy(),
                                  "correct_ret_1": features.ret_1.to_numpy(),
                                  "wrong_after_dropping_gap": wrong.to_numpy(),
                                  "wrong_forward_fill": filled.to_numpy()}),
            "missing_session": sessions[2], "gap_is_not_a_holiday": True,
            "holiday_not_in_calendar": "2020-09-07"}


def _feature_math():
    sessions = trading_schedule("2015-01-01", "2015-06-01").index[:75]
    raw = _raw(sessions)
    result = daily_features(normalize_history(raw), sessions)
    t = 60
    close, volume = raw.Close.to_numpy(), raw.Volume.to_numpy()
    returns5 = close[t - 4:t + 1] / close[t - 5:t] - 1
    hand = {
        "ret_5": close[t] / close[t - 5] - 1,
        "ma_gap_5": close[t] / close[t - 4:t + 1].mean() - 1,
        "vol_5": np.sqrt(np.sum((returns5 - returns5.mean()) ** 2) / 4),
        "price_position_20": (close[t] - close[t - 19:t + 1].min()) /
                             (close[t - 19:t + 1].max() - close[t - 19:t + 1].min()),
        "rel_volume_20": volume[t] / volume[t - 19:t + 1].mean() - 1,
    }
    for name, expected in hand.items():
        np.testing.assert_allclose(result.iloc[t][name], expected, rtol=1e-12, atol=1e-15)
    assert len(FEATURES) == 15 and result.iloc[t].eligible
    return {"input_window": raw.iloc[t - 19:t + 1][["Close", "Volume"]].reset_index(),
            "returns5": returns5, "five_price_mean": close[t - 4:t + 1].mean(),
            "twenty_volume_mean": volume[t - 19:t + 1].mean(),
            "calculations": [{"feature": name, "hand": value, "production": result.iloc[t][name]}
                             for name, value in hand.items()],
            "all_features": [{"feature": name, "value": result.iloc[t][name]} for name in FEATURES],
            "groups": [{"group": name, "count": len(names), "names": list(names)}
                       for name, names in FEATURE_GROUPS.items()]}


def _warmup():
    sessions = trading_schedule("2015-01-01", "2015-10-01").index[:160]
    normal = normalize_history(_raw(sessions))
    clean = daily_features(normal, sessions)
    broken = daily_features(normal.drop(sessions[70]), sessions)
    flat = daily_features(normalize_history(_raw(sessions, np.full(len(sessions), 100.))), sessions)
    zero_volume = daily_features(normalize_history(_raw(sessions, volume=np.zeros(len(sessions)))), sessions)
    assert not clean.eligible.iloc[:60].any() and clean.eligible.iloc[60:].all()
    assert not broken.eligible.iloc[70:131].any() and broken.eligible.iloc[131]
    assert flat.iloc[-1].price_position_20 == .5 and flat.iloc[-1].vol_60 == 0
    assert not zero_volume.eligible.any()
    positions = [0, 1, 5, 59, 60, 69, 70, 71, 72, 130, 131]
    return {"positions": list(range(len(sessions))), "clean_eligible": clean.eligible,
            "gap_eligible": broken.eligible, "ret_1_available": broken.ret_1.notna(),
            "rows": [{"position_zero_based": i, "session": sessions[i],
                      "ret_1": broken.iloc[i].ret_1, "eligible": broken.iloc[i].eligible,
                      "reason": broken.iloc[i].eligibility_reason} for i in positions],
            "edge_cases": [{"case": "constant price, positive volume", "price_position": .5,
                            "vol_60": 0., "eligible": bool(flat.iloc[-1].eligible)},
                           {"case": "zero volume for all 61 sessions", "price_position": 1.,
                            "vol_60": float(zero_volume.iloc[-1].vol_60), "eligible": False}],
            "zero_volume_reason": zero_volume.iloc[-1].eligibility_reason}


def _causality():
    start, end = "2015-09-01", "2016-06-01"
    sessions = trading_schedule(start, end).index
    original = normalize_history(_raw(sessions))
    changed_raw = _raw(sessions)
    cutoff = 100
    changed_raw.iloc[cutoff:, changed_raw.columns.get_indexer(["Open", "High", "Low", "Close", "Adj Close"])] *= 3
    changed = normalize_history(changed_raw)
    first, second = daily_features(original, sessions), daily_features(changed, sessions)
    pd.testing.assert_frame_equal(first.iloc[:cutoff], second.iloc[:cutoff])
    unrelated = normalize_history(_raw(sessions, 1000. + np.arange(len(sessions))))
    one, _ = weekly_panel({"ALPHA": original}, start, end)
    two, _ = weekly_panel({"ALPHA": original, "BETA": unrelated}, start, end)
    columns = ["ticker", "signal_session", *FEATURES, "eligible", "label"]
    pd.testing.assert_frame_equal(one[columns], two.loc[two.ticker.eq("ALPHA"), columns].reset_index(drop=True))
    concatenated = pd.concat([original.close_adj, unrelated.close_adj], ignore_index=True)
    wrong_boundary = concatenated.pct_change(fill_method=None).iloc[len(original)]
    assert pd.isna(daily_features(unrelated, sessions).ret_1.iloc[0])
    return {"positions": list(range(len(sessions))), "cutoff": cutoff,
            "original_ret_5": first.ret_5, "changed_ret_5": second.ret_5,
            "checks": [{"property": "Changing future quotes leaves earlier features/eligibility identical", "passed": True},
                       {"property": "Adding an unrelated stock leaves ALPHA features and labels identical", "passed": True}],
            "cross_stock": [{"quantity": "wrong concatenated return at BETA first row", "value": wrong_boundary},
                            {"quantity": "correct BETA first one-session return", "value": None}],
            "note": "Market-level eligible_count is intentionally allowed to change when another stock is added"}


def _weekly_labels():
    windows = weekly_windows("2020-09-04", "2020-09-05")
    prices = pd.Series([100., 110., 999.], index=pd.to_datetime(["2020-09-08", "2020-09-14", "2020-09-15"]))
    complete = opening_returns(prices, windows)
    missing = opening_returns(prices.drop(pd.Timestamp("2020-09-14")), windows)
    assert windows.iloc[0].entry_session == pd.Timestamp("2020-09-08")
    np.testing.assert_allclose(complete.iloc[0].label, .1)
    assert pd.isna(missing.iloc[0].label)
    return {"window": complete.drop(columns="label_available_time"),
            "prices": [{"session": time, "adjusted_open": value} for time, value in prices.items()],
            "events": [{"event": name, "time_utc": windows.iloc[0][key],
                       "time_new_york": windows.iloc[0][key].tz_convert("America/New_York")}
                      for name, key in (("Signal close", "signal_time"), ("Entry open", "entry_time"),
                                        ("Exit / maturity", "exit_time"))],
            "counterexample": [{"method": "exact next-rebalance open", "label": .1},
                               {"method": "missing scheduled exit", "label": None},
                               {"method": "WRONG next available quote", "label": 999 / 100 - 1}],
            "warning": "opening_returns is a price primitive; weekly_panel adds the full availability and reason contract"}


def _panel_missing():
    start, end = "2020-05-01", "2020-09-22"
    sessions = trading_schedule(start, end).index
    original = normalize_history(_raw(sessions))
    histories = {f"SYN{i:02d}": original for i in range(40)}
    histories["SYN39"] = original.drop(pd.Timestamp("2020-09-14"))
    panel, weekly = weekly_panel(histories, start, end)
    selected = panel.loc[panel.signal_session.eq(pd.Timestamp("2020-09-04"))]
    broken = selected.loc[selected.ticker.eq("SYN39")].iloc[0]
    assert len(selected) == 40 and selected.eligible.all() and selected.ranking_eligible.all()
    assert selected.label_available.sum() == 39
    assert broken.label_reason == "missing_or_invalid_exit_open"
    assert pd.isna(broken.label_available_time) and pd.isna(broken.label)
    assert not broken.supervised_eligible
    assert broken.label_maturity_time == broken.exit_time
    rows = panel.loc[panel.ticker.isin(["SYN00", "SYN39"])
                     & panel.signal_session.isin(pd.to_datetime(["2020-09-04", "2020-09-11", "2020-09-18"]))]
    return {"rows": rows[["ticker", "signal_session", "entry_session", "exit_session", "eligible",
                          "label", "label_available", "label_maturity_time", "label_available_time",
                          "supervised_eligible", "label_reason"]],
            "weekly": weekly.loc[weekly.signal_session.ge(pd.Timestamp("2020-09-04")),
                                 ["signal_session", "universe_count", "eligible_count", "label_available_count", "ranking_eligible"]],
            "counts": [{"kind": "signal eligible", "count": 40},
                       {"kind": "finite label", "count": 39},
                       {"kind": "missing label retained", "count": 1}],
            "threshold": 40, "signal_uses_future_label": False}


def _selection_bias():
    sessions = trading_schedule("2015-01-01", "2016-01-01").index
    volumes = {"ALPHA": 3000., "SHARE": 2500., "BETA": 2000., "GAMMA": 1000., "LATE": 9000.}
    histories = {ticker: normalize_history(_raw(sessions, np.full(len(sessions), 100.),
                                               np.full(len(sessions), volume)))
                 for ticker, volume in volumes.items()}
    histories["LATE"] = histories["LATE"].iloc[100:]
    candidates = pd.DataFrame({"ticker": list(volumes),
                               "issuer_id": ["ISSUER-A", "ISSUER-A", "ISSUER-B", "ISSUER-G", "ISSUER-L"],
                               "security_name": list(volumes), "security_type": "common_stock"})
    selected, audit = select_universe(candidates, histories, size=2)
    assert selected.ticker.tolist() == ["ALPHA", "BETA"]
    assert audit.set_index("ticker").loc["SHARE", "reason"] == "lower_liquidity_share_class"
    outcomes = np.array([.20, -.50])
    assert np.isclose(outcomes.mean(), -.15)
    return {"candidates": candidates, "selection_audit": audit,
            "selected": selected, "teaching_universe_size": 2,
            "outcomes": [{"ticker": "ALPHA", "hypothetical_future_return": .20,
                          "visible_on_current_list": True},
                         {"ticker": "BETA", "hypothetical_future_return": -.50,
                          "visible_on_current_list": False}],
            "bias_example": [{"sample": "both original candidates", "mean_return": float(outcomes.mean())},
                             {"sample": "WRONG survivors only", "mean_return": float(outcomes[:1].mean())}],
            "limitation": "Illustrative selection bias; neither these returns nor disappearance flags are used by select_universe"}


def run_step(step: str) -> dict:
    """Run one deterministic lesson without network, external snapshots or models."""
    if step not in STEPS:
        raise ValueError(f"Unknown stage1 step {step!r}; expected one of {STEPS}")
    result = _safe({"stage": "stage1", "step": step, "synthetic": True,
                    "market_data_accessed": False, "models_trained": False,
                    "holdout_accessed": False, **globals()["_" + step]()})
    json.dumps(result, allow_nan=False)
    return result
