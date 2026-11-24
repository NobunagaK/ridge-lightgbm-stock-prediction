"""Single-account adjusted-price simulation with explicit cash and fee ledgers.

Units are synthetic adjusted-price units, not actual shares. Trade ``units``
and ``gross_amount`` are nonnegative; ``side`` carries buy/sell direction and
``cash_flow`` is signed, including the fee. Order delta values are signed.
No outcome label is consulted. Invalid accounts retain their auditable prefix
but never publish a full-period performance statistic.
"""

from numbers import Integral, Real

import numpy as np
import pandas as pd

from .rules import target_weights


_ORDER_COLUMNS = ["session", "signal_session", "event", "ticker", "score_norm", "target_weight",
                  "executable_weight", "pre_units", "pre_value", "target_value", "executed_target_value",
                  "requested_delta_value", "executed_delta_value", "status", "reason"]
_TRADE_COLUMNS = ["session", "signal_session", "event", "ticker", "side", "units", "price",
                  "gross_amount", "cost", "cash_flow"]
_HOLDING_COLUMNS = ["session", "event", "ticker", "units", "price", "market_value", "weight", "status"]
_NAV_COLUMNS = ["session", "event", "nav", "cash", "holdings_value", "trading_cost", "drawdown", "status"]
_REBALANCE_COLUMNS = ["session", "signal_session", "event", "pre_nav", "post_nav", "cash_before",
                      "cash_after", "z", "traded_fraction", "gross_traded", "cost", "eligible_count",
                      "selected_count", "executed_count", "status", "reason"]


def _weights(pre_weights, target, cost_rate):
    arrays = []
    for values in (pre_weights, target):
        raw = np.asarray(values, dtype=object)
        if raw.ndim != 1 or not all(isinstance(x, Real) and not isinstance(x, (bool, np.bool_)) for x in raw):
            raise ValueError("Weights must be real one-dimensional arrays")
        array = np.asarray(raw, dtype=float)
        if not np.isfinite(array).all() or (array < 0).any() or array.sum() > 1 + 1e-12:
            raise ValueError("Long-only weights must be finite, nonnegative and sum to at most one")
        arrays.append(array)
    if arrays[0].shape != arrays[1].shape:
        raise ValueError("Pre-trade and target weights must have the same shape")
    if (not isinstance(cost_rate, Real) or isinstance(cost_rate, (bool, np.bool_))
            or not np.isfinite(cost_rate) or not 0 <= cost_rate < 1):
        raise ValueError("cost_rate must be finite and in [0, 1)")
    return *arrays, float(cost_rate)


def solve_post_cost_ratio(pre_weights, target_weights, *, cost_rate: float) -> float:
    """Solve z + c sum(abs(z target - pre)) = 1 by its linear breakpoints."""
    pre, target, c = _weights(pre_weights, target_weights, cost_rate)
    if c == 0:
        return 1.0
    positive = target > 0
    knots = pre[positive] / target[positive]
    knots = np.unique(np.r_[0.0, knots[(knots > 0) & (knots < 1)], 1.0])
    for left, right in zip(knots[:-1], knots[1:]):
        signs = np.where((left + right) * 0.5 * target >= pre, 1.0, -1.0)
        root = (1 + c * float(signs @ pre)) / (1 + c * float(signs @ target))
        if left - 1e-14 <= root <= right + 1e-14:
            root = float(np.clip(root, 0, 1))
            if not np.isclose(root + c * np.abs(root * target - pre).sum(), 1, rtol=1e-12, atol=1e-12):
                raise ArithmeticError("Analytic self-financing root failed its residual check")
            return root
    raise ArithmeticError("No self-financing root was found")


def solve_post_cost_ratio_bisection(pre_weights, target_weights, *, cost_rate: float) -> float:
    """Independent monotone bisection reference for the analytic solver."""
    pre, target, c = _weights(pre_weights, target_weights, cost_rate)
    if c == 0:
        return 1.0
    left, right = 0.0, 1.0
    for _ in range(60):
        middle = (left + right) * 0.5
        if middle + c * np.abs(middle * target - pre).sum() > 1:
            right = middle
        else:
            left = middle
    return float((left + right) * 0.5)


def _sessions(values, name):
    try:
        parsed = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must contain session dates") from exc
    if parsed.tz is not None or parsed.hasnans or not parsed.equals(parsed.normalize()):
        raise ValueError(f"{name} must contain timezone-naive midnight session dates")
    return parsed


def _inputs(windows, signals, open_prices, close_prices):
    if not isinstance(windows, pd.DataFrame) or not windows.columns.is_unique:
        raise ValueError("windows must have unique columns")
    required = ["signal_session", "entry_session", "exit_session"]
    if not set(required).issubset(windows) or windows.empty:
        raise ValueError("A nonempty complete window segment is required")
    windows = windows[required].copy()
    for name in required:
        windows[name] = _sessions(windows[name], name)
    if (windows.signal_session.duplicated().any() or not windows.signal_session.is_monotonic_increasing
            or not windows.entry_session.is_monotonic_increasing
            or not windows.signal_session.lt(windows.entry_session).all()
            or not windows.entry_session.lt(windows.exit_session).all()
            or not np.array_equal(windows.exit_session.to_numpy()[:-1], windows.entry_session.to_numpy()[1:])):
        raise ValueError("Windows must be ordered, unique and form one continuous holding segment")
    frames = []
    for name, prices in (("open_prices", open_prices), ("close_prices", close_prices)):
        if not isinstance(prices, pd.DataFrame) or not prices.columns.is_unique or prices.empty:
            raise ValueError(f"{name} must be a nonempty date-by-ticker table")
        prices = prices.copy()
        prices.index = _sessions(prices.index, name)
        if prices.index.has_duplicates or not prices.index.is_monotonic_increasing:
            raise ValueError(f"{name} sessions must be sorted and unique")
        if not all(isinstance(x, str) and bool(x) and x == x.strip() for x in prices.columns):
            raise ValueError("Price tickers must be nonempty strings")
        for column in prices:
            raw = prices[column].to_numpy(dtype=object)
            if not all(pd.isna(x) or (isinstance(x, Real) and not isinstance(x, (bool, np.bool_))) for x in raw):
                raise ValueError("Prices must be real numeric values or missing")
            prices[column] = prices[column].astype(float)
        frames.append(prices)
    opens, closes = frames
    if not opens.index.equals(closes.index) or set(opens.columns) != set(closes.columns):
        raise ValueError("Open and close tables must share the complete calendar and universe")
    closes = closes.reindex(columns=opens.columns)
    if not windows.entry_session.isin(opens.index).all() or not windows.exit_session.isin(opens.index).all():
        raise ValueError("Every execution boundary must exist in the supplied calendar")
    if not isinstance(signals, pd.DataFrame) or not signals.columns.is_unique or not {"signal_session", "ticker", "eligible"}.issubset(signals):
        raise ValueError("Signals must include signal_session, ticker and eligible")
    signals = signals.copy()
    signals["signal_session"] = _sessions(signals.signal_session, "signal_session")
    if signals.duplicated(["signal_session", "ticker"]).any():
        raise ValueError("Duplicate stock/signal rows")
    if not signals.signal_session.isin(windows.signal_session).all():
        raise ValueError("Signals outside the supplied window segment")
    if not signals.ticker.isin(opens.columns).all():
        raise ValueError("Signal tickers outside the price universe")
    if not signals.eligible.map(lambda x: isinstance(x, (bool, np.bool_))).all():
        raise ValueError("eligible must contain booleans")
    return windows, signals, opens, closes


def simulate_account(windows, signals, open_prices, close_prices, *, specification, seed,
                     cost_bps, min_stocks=40) -> dict:
    """Simulate one uninterrupted account, initialized with cash NAV = 1.

    Inputs use a common complete price calendar and frozen ticker universe.
    Every expected signal must contain every ticker, including ineligible rows.
    Missing new-entry opens leave the original selected allocation in cash;
    missing held prices or required predictions invalidate the entire account.
    Its failure prefix remains available without full-period return statistics.

    The terminal event liquidates at the last complete holding period's exit
    open. Daily drawdown includes initial cash, closes and that terminal event.
    Mean traded fraction includes initial and final executions and cash weeks.
    Annualized volatility uses close-to-close returns, sample ddof=1, sqrt(252),
    excluding the initial/terminal intraday stubs. CAGR uses calendar days/365.25.
    """
    if not isinstance(cost_bps, Real) or isinstance(cost_bps, (bool, np.bool_)) or float(cost_bps) not in (0, 10, 25):
        raise ValueError("Registered cost scenarios are 0, 10 and 25 bps")
    if seed is not None and (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0):
        raise ValueError("seed must be None or a nonnegative integer")
    if not isinstance(specification, str) or not specification or specification == "B0":
        raise ValueError("B0 is an MSE baseline, not a portfolio")
    if isinstance(min_stocks, (bool, np.bool_)) or not isinstance(min_stocks, Integral) or min_stocks < 1:
        raise ValueError("min_stocks must be a positive integer")
    windows, signals, opens, closes = _inputs(windows, signals, open_prices, close_prices)
    if specification != "B2" and "score_norm" not in signals:
        raise ValueError("Ranked portfolios require score_norm")
    tickers = opens.columns.tolist()
    positions = {ticker: i for i, ticker in enumerate(tickers)}
    groups = {date: group for date, group in signals.groupby("signal_session", sort=False)}
    entries = {row.entry_session: row for row in windows.itertuples(index=False)}
    first, last = windows.entry_session.iloc[0], windows.exit_session.iloc[-1]
    dates = opens.index[(opens.index >= first) & (opens.index <= last)]
    units = np.zeros(len(tickers), dtype=float)
    cash = 1.0
    rate = float(cost_bps) / 10000
    orders, trades, holdings, navs, rebalances = [], [], [], [], []
    failure = None
    peak = 1.0

    def nav_row(date, event, prices, cost=0.0, invalid=False):
        nonlocal peak
        held = units > 0
        good = np.isfinite(prices) & (prices > 0)
        valid = not invalid and good[held].all()
        value = float(np.dot(units[held], prices[held])) if valid else np.nan
        nav = cash + value if valid else np.nan
        if valid and np.isfinite(nav) and nav > 0:
            peak = max(peak, nav)
            drawdown = nav / peak - 1
        else:
            nav, value, drawdown, valid = np.nan, np.nan, np.nan, False
        navs.append(dict(session=date, event=event, nav=nav, cash=float(cash), holdings_value=value,
                         trading_cost=float(cost), drawdown=drawdown, status="ok" if valid else "invalid"))
        for index in np.flatnonzero(held):
            priced = bool(good[index])
            amount = float(units[index] * prices[index]) if priced else np.nan
            holdings.append(dict(session=date, event=event, ticker=tickers[index], units=float(units[index]),
                                 price=float(prices[index]) if priced else np.nan, market_value=amount,
                                 weight=amount / nav if valid else np.nan, status="ok" if priced else "missing_price"))
        return valid

    # Before fees, the initial capital is the reference peak even for an all-cash run.
    nav_row(first, "initial_open", opens.loc[first].to_numpy())
    for date in dates:
        opening = opens.loc[date].to_numpy(dtype=float)
        daily_cost = 0.0
        final = date == last
        row = entries.get(date)
        if row is not None or final:
            event = "final_liquidation" if final else "rebalance"
            signal_date = pd.NaT if final else row.signal_session
            group = None if final else groups.get(signal_date)
            if final:
                rule = {"weights": {}, "eligible_count": 0, "selected_count": 0, "status": "ok", "reason": None}
            elif group is None or set(group.ticker) != set(tickers):
                rule = {"status": "invalid", "reason": "missing_signal_rows", "eligible_count": None,
                        "selected_count": None, "weights": {}}
            else:
                rule = target_weights(group, specification=specification, min_stocks=min_stocks)
            good = np.isfinite(opening) & (opening > 0)
            held = units > 0
            reason = rule["reason"] if rule["status"] == "invalid" else None
            if reason is None and not good[held].all():
                reason = "missing_held_open"
            if reason is not None:
                failure = {"reason": reason, "session": date.isoformat(), "event": event}
                if reason == "missing_held_open":
                    # The signal decided target weights before the open. Without
                    # a held price there is no reliable NAV for sizing these orders.
                    planned = rule["weights"]
                    for i, ticker in enumerate(tickers):
                        if held[i] or ticker in planned:
                            value = float(units[i] * opening[i]) if good[i] else None
                            orders.append(dict(session=date, signal_session=signal_date, event=event,
                                               ticker=ticker, target_weight=planned.get(ticker, 0.0),
                                               pre_units=float(units[i]), pre_value=value,
                                               executed_delta_value=0.0, status="unexecuted", reason=reason))
                rebalances.append(dict(session=date, signal_session=signal_date, event=event,
                                       cash_before=float(cash), cash_after=float(cash),
                                       eligible_count=rule["eligible_count"], selected_count=rule["selected_count"],
                                       executed_count=0, status="invalid", reason=reason))
                nav_row(date, "invalid_open", opening, invalid=True)
                break
            values = np.zeros(len(tickers))
            values[held] = units[held] * opening[held]
            pre_nav = float(cash + values.sum())
            if not np.isfinite(pre_nav) or pre_nav <= 0:
                failure = {"reason": "invalid_nav", "session": date.isoformat(), "event": event}
                nav_row(date, "invalid_open", opening, invalid=True)
                break
            requested = np.zeros(len(tickers))
            for ticker, weight in rule["weights"].items():
                requested[positions[ticker]] = weight
            executable = requested.copy()
            executable[~good] = 0.0
            z = solve_post_cost_ratio(values / pre_nav, executable, cost_rate=rate)
            post_nav = z * pre_nav
            new_values = post_nav * executable
            deltas = new_values - values
            gross = float(np.abs(deltas).sum())
            daily_cost = rate * gross
            cash_before = cash
            cash = float(cash - deltas.sum() - daily_cost)
            if cash < 0 and not np.isclose(cash, 0, rtol=1e-12, atol=1e-12):
                raise ArithmeticError("Self-financing execution overspent cash")
            if cash < 0:
                cash = 0.0
            scores = {} if group is None or "score_norm" not in group else group.set_index("ticker").score_norm.to_dict()
            trade_start = len(trades)
            for index in np.flatnonzero(held | (requested > 0)):
                ticker = tickers[index]
                blocked = requested[index] > 0 and not good[index]
                score = scores.get(ticker)
                score = float(score) if isinstance(score, Real) and not isinstance(score, (bool, np.bool_)) and np.isfinite(score) else None
                orders.append(dict(session=date, signal_session=signal_date, event=event, ticker=ticker,
                                   score_norm=score, target_weight=float(requested[index]), executable_weight=float(executable[index]),
                                   pre_units=float(units[index]), pre_value=float(values[index]),
                                   target_value=float(post_nav * requested[index]), executed_target_value=float(new_values[index]),
                                   requested_delta_value=float(post_nav * requested[index] - values[index]),
                                   executed_delta_value=float(deltas[index]),
                                   status="blocked" if blocked else "executed" if deltas[index] != 0 else "unchanged",
                                   reason="missing_new_open" if blocked else None))
                if deltas[index] != 0:
                    amount = abs(float(deltas[index]))
                    fee = rate * amount
                    trades.append(dict(session=date, signal_session=signal_date, event=event, ticker=ticker,
                                       side="buy" if deltas[index] > 0 else "sell", units=amount / opening[index],
                                       price=float(opening[index]), gross_amount=amount, cost=fee,
                                       cash_flow=-float(deltas[index]) - fee))
            # Selling first funds buys without an artificial intraday credit line.
            trades[trade_start:] = sorted(trades[trade_start:], key=lambda trade: (trade["side"] == "buy", trade["ticker"]))
            execution_cash = float(cash_before)
            for trade in trades[trade_start:]:
                execution_cash += trade["cash_flow"]
                if execution_cash < 0 and not np.isclose(execution_cash, 0, rtol=1e-12, atol=1e-12):
                    raise ArithmeticError("Ordered trades require borrowing")
            units = np.divide(new_values, opening, out=np.zeros_like(new_values), where=good)
            if not np.isclose(cash + new_values.sum(), post_nav, rtol=1e-12, atol=1e-12):
                raise ArithmeticError("Post-trade NAV does not satisfy self-financing")
            if not np.isclose(pre_nav - daily_cost, post_nav, rtol=1e-12, atol=1e-12):
                raise ArithmeticError("Trading cost does not reconcile pre- and post-trade NAV")
            if not np.isclose(execution_cash, cash, rtol=1e-12, atol=1e-12):
                raise ArithmeticError("Executed cash flows do not reconcile the cash balance")
            partial = bool(((requested > 0) & ~good).any())
            rebalances.append(dict(session=date, signal_session=signal_date, event=event,
                                   pre_nav=pre_nav, post_nav=float(cash + new_values.sum()), cash_before=float(cash_before),
                                   cash_after=float(cash), z=z, traded_fraction=gross / pre_nav, gross_traded=gross,
                                   cost=float(daily_cost), eligible_count=rule["eligible_count"], selected_count=rule["selected_count"],
                                   executed_count=int(np.count_nonzero(deltas)),
                                   status="liquidated" if final else "partial_execution" if partial else "cash" if rule["status"] == "cash" else "rebalanced",
                                   reason="missing_new_open" if partial else rule["reason"]))
        if final:
            nav_row(date, "final_open", opening, daily_cost)
        elif not nav_row(date, "close", closes.loc[date].to_numpy(dtype=float), daily_cost):
            failure = {"reason": "missing_held_close", "session": date.isoformat(), "event": "close"}
            break

    result = {name: pd.DataFrame(rows, columns=columns) for name, rows, columns in (
        ("orders", orders, _ORDER_COLUMNS), ("trades", trades, _TRADE_COLUMNS),
        ("holdings", holdings, _HOLDING_COLUMNS), ("daily_nav", navs, _NAV_COLUMNS),
        ("rebalances", rebalances, _REBALANCE_COLUMNS))}
    elapsed_days = (last - first).total_seconds() / 86400
    summary = dict(status="completed" if failure is None else "invalid", reason=None if failure is None else failure["reason"],
                   failure=failure, specification=specification, seed=None if seed is None else int(seed),
                   cost_bps=float(cost_bps), initial_nav=1.0, start_session=first.isoformat(), end_session=last.isoformat(),
                   calendar_days=float(elapsed_days), year_basis_days=365.25,
                   short_horizon_annualization=bool(last < first + pd.DateOffset(years=1)),
                   cumulative_return=None, cagr=None, max_drawdown=None, mean_traded_fraction=None,
                   annualized_volatility=None, final_nav=None, total_cost=None, mean_cash_weight=None,
                   traded_fraction_distribution=None,
                   expected_holding_periods=len(windows), completed_rebalances=int(sum(r["status"] != "invalid" for r in rebalances)),
                   volatility_definition="std(ddof=1, consecutive close-to-close simple returns) * sqrt(252)",
                   turnover_definition="mean(buy plus sell notional / pre-trade NAV), including initial/final and cash events",
                   metric_reasons={})
    if failure is None:
        final_nav = float(navs[-1]["nav"])
        exponent = np.log(final_nav) * 365.25 / elapsed_days
        cagr = float(np.expm1(exponent)) if exponent < np.log(np.finfo(float).max) else None
        close_navs = result["daily_nav"].loc[result["daily_nav"].event.eq("close"), "nav"]
        close_returns = close_navs.pct_change().dropna().to_numpy()
        with np.errstate(over="ignore", invalid="ignore"):
            volatility = float(np.std(close_returns, ddof=1) * np.sqrt(252)) if len(close_returns) >= 2 else None
        volatility_overflow = volatility is not None and not np.isfinite(volatility)
        if volatility_overflow:
            volatility = None
        close_rows = result["daily_nav"].loc[result["daily_nav"].event.eq("close")]
        fractions = result["rebalances"].traded_fraction.to_numpy()
        quantiles = np.quantile(fractions, [0, .25, .5, .75, 1], method="linear")
        summary.update(final_nav=final_nav, cumulative_return=final_nav - 1, cagr=cagr,
                       max_drawdown=float(-result["daily_nav"].drawdown.min()),
                       mean_traded_fraction=float(result["rebalances"].traded_fraction.mean()),
                       total_cost=float(result["trades"].cost.sum()), annualized_volatility=volatility,
                       mean_cash_weight=float((close_rows.cash / close_rows.nav).mean()),
                       traded_fraction_distribution={name: float(value) for name, value in
                                                     zip(("min", "p25", "median", "p75", "max"), quantiles)})
        if cagr is None:
            summary["metric_reasons"]["cagr"] = "numeric_overflow"
        if volatility is None:
            summary["metric_reasons"]["annualized_volatility"] = (
                "numeric_overflow" if volatility_overflow else "fewer_than_two_close_returns")
    result["summary"] = summary
    return result
