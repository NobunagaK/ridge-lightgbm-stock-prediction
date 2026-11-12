"""Non-destructive checks on provider fields and derived adjusted prices."""

import numpy as np
import pandas as pd

from stockrank.calendar import trading_schedule
from stockrank.config import DataConfig


FIELD_MAP = {
    "Open": "open", "High": "high", "Low": "low", "Close": "close",
    "Adj Close": "adj_close", "Volume": "volume", "Dividends": "dividends",
    "Stock Splits": "stock_splits",
}
PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close"]


def normalize_history(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep original numerical fields and apply Adj Close / Close exactly once.

    Yahoo OHLC may already be split-adjusted. Do not multiply by Stock Splits
    again, and do not apply dividend adjustment factors to volume.
    """
    if raw.empty:
        raise ValueError("Provider returned no daily rows")
    missing = set(FIELD_MAP) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing provider fields: {sorted(missing)}")
    if not isinstance(raw.index, pd.DatetimeIndex) or raw.index.hasnans:
        raise ValueError("Provider index must contain valid daily timestamps")
    frame = raw[list(FIELD_MAP)].rename(columns=FIELD_MAP).copy()
    index = raw.index
    if index.tz is not None:
        index = index.tz_convert("America/New_York").tz_localize(None)
    frame.index = index.normalize().rename("session")
    frame = frame.apply(pd.to_numeric, errors="coerce")
    valid = (
        np.isfinite(frame["close"]) & np.isfinite(frame["adj_close"])
        & (frame["close"] > 0) & (frame["adj_close"] > 0)
    )
    frame["adjustment_factor"] = (frame["adj_close"] / frame["close"]).where(valid)
    frame["open_adj"] = frame["open"] * frame["adjustment_factor"]
    frame["close_adj"] = frame["close"] * frame["adjustment_factor"]
    return frame


def _finite(value):
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def audit_history(frame: pd.DataFrame, config: DataConfig) -> dict:
    expected = trading_schedule(config.start, config.end, config.calendar).index
    prices = frame[PRICE_COLUMNS]
    finite_prices = np.isfinite(prices).all(axis=1)
    missing = {name: int(frame[name].isna().sum()) for name in FIELD_MAP.values()}
    nonfinite = {name: int((~np.isfinite(frame[name]) & frame[name].notna()).sum()) for name in FIELD_MAP.values()}
    nonpositive = (prices <= 0).any(axis=1)
    bad_volume = (frame["volume"] < 0) | ~np.isfinite(frame["volume"])
    bad_ohlc = finite_prices & (
        (frame["low"] > frame[["open", "close"]].min(axis=1))
        | (frame["high"] < frame[["open", "close"]].max(axis=1))
        | (frame["low"] > frame["high"])
    )
    duplicates = frame.index.duplicated(keep=False)
    off_calendar = ~frame.index.isin(expected)
    # Discard ambiguous duplicate sessions only from diagnostics, never from
    # the saved raw/normalized data. Missing sessions break return comparisons.
    diagnostic = frame.loc[~duplicates].sort_index().reindex(expected)
    returns = diagnostic["close_adj"].where(diagnostic["close_adj"] > 0).pct_change(fill_method=None)
    events = []
    for session, row in diagnostic.iterrows():
        if not (row["dividends"] > 0 or row["stock_splits"] > 0):
            continue
        pos = diagnostic.index.get_loc(session)
        previous = diagnostic.iloc[pos - 1] if pos else None
        events.append({
            "session": session.date().isoformat(),
            "dividend": _finite(row["dividends"]),
            "split_ratio": _finite(row["stock_splits"]),
            "close": _finite(row["close"]),
            "previous_close": _finite(previous["close"]) if previous is not None else None,
            "adjustment_factor": _finite(row["adjustment_factor"]),
            "previous_adjustment_factor": _finite(previous["adjustment_factor"]) if previous is not None else None,
            "adjusted_close_return": _finite(returns.loc[session]),
            "volume": _finite(row["volume"]),
            "previous_volume": _finite(previous["volume"]) if previous is not None else None,
        })
    counts = {
        "duplicate_rows": int(duplicates.sum()),
        "off_calendar_or_out_of_range_rows": int(off_calendar.sum()),
        "nonpositive_price_rows": int(nonpositive.sum()),
        "negative_or_nonfinite_volume_rows": int(bad_volume.sum()),
        "ohlc_order_error_rows": int(bad_ohlc.sum()),
        "missing_sessions": len(expected.difference(frame.index)),
        "extreme_adjusted_return_rows": int((returns.abs() > config.extreme_return_threshold).sum()),
        "invalid_action_rows": int(((frame["dividends"] < 0) | (frame["stock_splits"] < 0)).sum()),
    }
    valid = finite_prices & ~nonpositive & ~bad_volume & ~bad_ohlc & ~duplicates & ~off_calendar
    issues = [f"{name}: {count}" for name, count in counts.items() if count]
    issues.extend(f"missing {name}: {count}" for name, count in missing.items() if count)
    issues.extend(f"nonfinite {name}: {count}" for name, count in nonfinite.items() if count)
    return {
        "status": "review_required" if issues else "checks_passed",
        "rows": len(frame), "valid_quote_rows": int(valid.sum()),
        "first_session": frame.index.min().date().isoformat(),
        "last_session": frame.index.max().date().isoformat(),
        "expected_sessions": len(expected),
        "counts": counts, "missing_values": missing, "nonfinite_values": nonfinite,
        "missing_session_dates": [d.date().isoformat() for d in expected.difference(frame.index)],
        "issues": issues, "corporate_actions": events,
    }


def render_report(manifest: dict) -> str:
    lines = [
        "# Data feasibility audit", "",
        f"Snapshot: `{manifest['run_id']}`  ",
        f"Completed (UTC): {manifest['completed_utc']}  ",
        f"Status: **{manifest['status']}**", "",
        "This is a small feasibility sample, not the frozen 50-stock universe. "
        "No model, holdout metric, portfolio or selection experiment was run.", "",
        f"Request: {manifest['request']['start']} through {manifest['request']['end']} "
        "(exclusive), daily; auto_adjust=False, back_adjust=False, actions=True, "
        "repair=False, keepna=True.", "",
        "| Ticker | Status | Rows | Valid quotes | First | Last | Missing sessions |",
        "| --- | --- | ---: | ---: | --- | --- | ---: |",
    ]
    for ticker, item in manifest["tickers"].items():
        audit = item.get("audit")
        if audit:
            lines.append(f"| {ticker} | {audit['status']} | {audit['rows']} | {audit['valid_quote_rows']} | "
                         f"{audit['first_session']} | {audit['last_session']} | {audit['counts']['missing_sessions']} |")
        else:
            lines.append(f"| {ticker} | failed | — | — | — | — | — |")
    lines += ["", "## Issues and corporate actions", ""]
    for ticker, item in manifest["tickers"].items():
        lines.append(f"### {ticker}")
        lines.append("")
        if "error" in item:
            lines.append(f"Download/audit failed: {item['error']}")
        else:
            audit = item["audit"]
            lines.extend(f"- {issue}" for issue in audit["issues"])
            if not audit["issues"]:
                lines.append("Automated field, session and quote checks passed.")
            lines += ["", "| Session | Dividend | Split | Previous close | Close | Adjusted return | Previous volume | Volume |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for event in audit["corporate_actions"]:
                lines.append("| " + " | ".join(str(event[k]) for k in (
                    "session", "dividend", "split_ratio", "previous_close", "close",
                    "adjusted_close_return", "previous_volume", "volume")) + " |")
        lines.append("")
    lines += [
        "## Interpretation and remaining work", "",
        "- Provider chart response bodies and unmodified yfinance tables are retained where returned. "
        "Cookie/crumb responses and HTTP authentication headers are not saved.",
        "- Derived open/close use Adj Close / Close once; volume is unchanged. "
        "No missing prices are filled, no rows are silently removed, and no automatic repair is enabled.",
        "- Corporate-action rows are diagnostics, not independent confirmation of vendor semantics. "
        "Verify split-compatible price/volume units before liquidity selection.",
        "- Weekly 61-session feature eligibility, exclusions and the 40-stock threshold "
        "are not evaluated in this pilot; they belong to the panel stage.",
        "- Current-candidate survivorship bias and non-point-in-time Yahoo adjustments remain limitations.",
        "- Reuse this snapshot in later work; downloading again creates a different snapshot.",
        "- manifest.json records versions, parameters, provenance, errors and SHA-256 file digests.", "",
    ]
    return "\n".join(lines)
