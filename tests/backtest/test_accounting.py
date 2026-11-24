"""Independent cash-flow arithmetic and failure boundaries, without market data."""

import json

import numpy as np
import pandas as pd
import pytest

from stockrank.backtest.accounting import (
    simulate_account, solve_post_cost_ratio, solve_post_cost_ratio_bisection,
)
from stockrank.backtest.rules import target_weights


def fixture_inputs(count=2, periods=2):
    dates = pd.bdate_range("2021-01-04", periods=5 * periods + 1)
    tickers = [f"S{i:02d}" for i in range(count)]
    windows = pd.DataFrame({
        "signal_session": [dates[5 * k] - pd.Timedelta(days=3) for k in range(periods)],
        "entry_session": [dates[5 * k] for k in range(periods)],
        "exit_session": [dates[5 * (k + 1)] for k in range(periods)],
    })
    signals = pd.DataFrame([
        {"signal_session": date, "ticker": ticker, "eligible": True, "score_norm": float(count - i)}
        for date in windows.signal_session for i, ticker in enumerate(tickers)
    ])
    opens = pd.DataFrame(100.0, index=dates, columns=tickers)
    return windows, signals, opens, opens.copy()


def run(inputs, **kwargs):
    return simulate_account(*inputs, specification=kwargs.pop("specification", "B2"), seed=None,
                            cost_bps=kwargs.pop("cost_bps", 10), min_stocks=kwargs.pop("min_stocks", 2), **kwargs)


@pytest.mark.parametrize("cost", [0, .001, .0025])
def test_analytic_initial_final_and_full_replacement(cost):
    assert solve_post_cost_ratio([0, 0], [.5, .5], cost_rate=cost) == pytest.approx(1 / (1 + cost))
    assert solve_post_cost_ratio([.6, .4], [0, 0], cost_rate=cost) == pytest.approx(1 - cost)
    assert solve_post_cost_ratio([1, 0], [0, 1], cost_rate=cost) == pytest.approx((1 - cost) / (1 + cost))


def test_analytic_breakpoint_and_independent_bisection():
    rng = np.random.Generator(np.random.PCG64(81))
    for _ in range(150):
        pre = rng.dirichlet(np.ones(9))[:-1]
        target = rng.dirichlet(np.ones(9))[:-1]
        cost = rng.uniform(0, .5)
        z = solve_post_cost_ratio(pre, target, cost_rate=cost)
        reference = solve_post_cost_ratio_bisection(pre, target, cost_rate=cost)
        assert z == pytest.approx(reference, abs=2e-14)
        assert z + cost * np.abs(z * target - pre).sum() == pytest.approx(1, abs=2e-14)
    assert solve_post_cost_ratio([.5, .5], [.5, .5], cost_rate=.001) == 1
    assert solve_post_cost_ratio([], [], cost_rate=.001) == 1


@pytest.mark.parametrize("pre,target,cost", [
    ([True], [1], .001), ([1.01], [1], .001), ([-.1], [1], .001),
    ([np.nan], [1], .001), ([0], [np.inf], .001), ([0], [1], True),
    ([0], [1], -1), ([0], [1], 1), ([0, 1], [1], .001), ([[0]], [[1]], .001),
])
def test_solver_rejects_invalid_values(pre, target, cost):
    with pytest.raises(ValueError):
        solve_post_cost_ratio(pre, target, cost_rate=cost)


def test_constant_prices_charge_initial_and_final_cost_and_preserve_inputs():
    inputs = fixture_inputs()
    originals = [frame.copy(deep=True) for frame in inputs]
    result = run(inputs)
    summary = result["summary"]
    assert summary["status"] == "completed"
    assert summary["final_nav"] == pytest.approx(.999 / 1.001)
    assert summary["cumulative_return"] == pytest.approx(-.001998001998001998)
    assert summary["max_drawdown"] == pytest.approx(1 - .999 / 1.001)
    assert summary["mean_cash_weight"] == pytest.approx(0, abs=1e-15)
    assert result["rebalances"].traded_fraction.tolist() == pytest.approx([1 / 1.001, 0, 1])
    assert summary["mean_traded_fraction"] == pytest.approx((1 / 1.001 + 1) / 3)
    assert summary["traded_fraction_distribution"]["median"] == pytest.approx(1 / 1.001)
    assert result["trades"].cash_flow.sum() == pytest.approx(summary["final_nav"] - 1)
    for frame, original in zip(inputs, originals):
        pd.testing.assert_frame_equal(frame, original)
    json.dumps(summary, allow_nan=False)


def test_drift_rebalance_matches_60_40_cash_book():
    windows, signals, opens, closes = fixture_inputs()
    second = windows.entry_session.iloc[1]
    opens.loc[second:, "S00"] = 120
    opens.loc[second:, "S01"] = 80
    closes.loc[second:, "S00"] = 120
    closes.loc[second:, "S01"] = 80
    result = run((windows, signals, opens, closes))
    row = result["rebalances"].iloc[1]
    assert row.z == pytest.approx(.9998)
    assert row.traded_fraction == pytest.approx(.2)
    trades = result["trades"].loc[result["trades"].session.eq(second)].set_index("ticker")
    assert trades.loc["S00", "gross_amount"] / row.pre_nav == pytest.approx(.1001)
    assert trades.loc["S01", "gross_amount"] / row.pre_nav == pytest.approx(.0999)
    assert row.cost / row.pre_nav == pytest.approx(.0002)
    assert row.cash_after == pytest.approx(0, abs=1e-15)
    assert row.post_nav == pytest.approx(row.pre_nav - row.cost)


def test_missing_new_open_leaves_allocation_in_cash_without_substitution():
    inputs = fixture_inputs(count=10, periods=1)
    inputs[2].loc[inputs[0].entry_session.iloc[0], "S00"] = np.nan
    result = run(inputs, specification="R3")
    first = result["rebalances"].iloc[0]
    assert first.z == pytest.approx(1 / 1.0005)
    assert first.cash_after == pytest.approx(.5 * first.post_nav)
    assert first.status == "partial_execution"
    orders = result["orders"].loc[result["orders"].event.eq("rebalance")].set_index("ticker")
    assert set(orders.index) == {"S00", "S01"}
    assert orders.loc["S00", "target_weight"] == .5
    assert orders.loc["S00", "executable_weight"] == 0
    assert orders.loc["S00", "status"] == "blocked"
    assert set(result["trades"].ticker) == {"S01"}
    assert result["summary"]["mean_cash_weight"] == pytest.approx(.5)


def test_partial_target_60_percent_old_stock_and_new_missing_stock():
    # Cash is a separate residual: the missing B weight must not be reassigned to A.
    z = solve_post_cost_ratio([.6, 0], [.5, 0], cost_rate=.001)
    assert z == pytest.approx((1 - .0006) / (1 - .0005))
    sale = .6 - .5 * z
    assert .4 + sale - .001 * sale == pytest.approx(.5 * z)


def test_account_with_drifted_stock_and_cash_keeps_missing_new_target_slot():
    windows, signals, opens, closes = fixture_inputs()
    opens.loc[windows.entry_session, "S01"] = np.nan
    second = windows.entry_session.iloc[1]
    opens.loc[second:, "S00"] = 150
    closes.loc[second:, "S00"] = 150
    result = run((windows, signals, opens, closes))
    row = result["rebalances"].iloc[1]
    assert row.cash_before / row.pre_nav == pytest.approx(.4)
    assert row.z == pytest.approx((1 - .0006) / (1 - .0005))
    assert row.cash_after / row.post_nav == pytest.approx(.5)
    orders = result["orders"].loc[result["orders"].session.eq(second)].set_index("ticker")
    assert orders.loc["S00", "executed_target_value"] / row.post_nav == pytest.approx(.5)
    assert orders.loc["S01", "target_weight"] == .5
    assert orders.loc["S01", "executed_delta_value"] == 0


def test_identical_decisions_keep_all_three_cost_scenarios_ordered():
    windows, signals, opens, closes = fixture_inputs(periods=5)
    rng = np.random.Generator(np.random.PCG64(17))
    paths = 100 * np.exp(np.cumsum(rng.normal(0, .05, size=opens.shape), axis=0))
    opens.iloc[:] = paths
    closes.iloc[:] = paths * 1.003
    outcomes = [run((windows, signals, opens, closes), cost_bps=cost) for cost in (0, 10, 25)]
    for previous, next_ in zip(outcomes[:-1], outcomes[1:]):
        assert (previous["daily_nav"].nav >= next_["daily_nav"].nav - 1e-12).all()
    for result in outcomes:
        for _, row in result["rebalances"].iterrows():
            assert row.pre_nav - row.cost == pytest.approx(row.post_nav, abs=1e-12)
            executed = result["trades"].loc[result["trades"].session.eq(row.session)]
            cash_balances = row.cash_before + executed.cash_flow.cumsum()
            assert (cash_balances >= -1e-12).all()
            assert executed.cost.sum() == pytest.approx(row.cost, abs=1e-12)


def test_daily_drawdown_detects_midweek_loss_hidden_by_weekly_endpoints():
    inputs = fixture_inputs(periods=1)
    inputs[3].iloc[0] = 110
    inputs[3].iloc[1] = 80
    result = run(inputs, cost_bps=0)
    assert result["summary"]["cumulative_return"] == 0
    assert result["summary"]["max_drawdown"] == pytest.approx(30 / 110)
    nav = result["daily_nav"]
    assert nav.event.iloc[0] == "initial_open"
    assert nav.event.iloc[-1] == "final_open"
    assert nav.nav.iloc[-1] == 1


def test_missing_held_close_retains_paid_trade_but_no_full_period_metrics():
    inputs = fixture_inputs(periods=1)
    inputs[3].iloc[1, 0] = np.nan
    result = run(inputs)
    assert result["summary"]["status"] == "invalid"
    assert result["summary"]["reason"] == "missing_held_close"
    for key in ("cumulative_return", "cagr", "max_drawdown", "mean_traded_fraction", "mean_cash_weight",
                "traded_fraction_distribution", "final_nav", "total_cost"):
        assert result["summary"][key] is None
    assert len(result["trades"]) == 2
    assert result["trades"].cost.sum() > 0
    assert result["daily_nav"].iloc[-1].status == "invalid"
    assert result["holdings"].status.eq("missing_price").sum() == 1


@pytest.mark.parametrize("at_final", [False, True])
def test_missing_held_open_does_not_drop_position_or_fabricate_liquidation(at_final):
    inputs = fixture_inputs()
    date = inputs[0].exit_session.iloc[-1] if at_final else inputs[0].entry_session.iloc[1]
    inputs[2].loc[date, "S00"] = np.nan
    result = run(inputs)
    assert result["summary"]["reason"] == "missing_held_open"
    assert not result["trades"].session.eq(date).any()
    assert result["rebalances"].iloc[-1].status == "invalid"


@pytest.mark.parametrize("missing", ["week", "row", "score"])
def test_missing_required_signal_is_failure_not_cash(missing):
    windows, signals, opens, closes = fixture_inputs()
    date = windows.signal_session.iloc[1]
    if missing == "week":
        signals = signals.loc[signals.signal_session.ne(date)]
    elif missing == "row":
        signals = signals.drop(signals.index[-1])
    else:
        signals.loc[signals.signal_session.eq(date), "score_norm"] = np.nan
    result = run((windows, signals, opens, closes), specification="R3")
    assert result["summary"]["status"] == "invalid"
    assert result["summary"]["reason"] == ("missing_eligible_score" if missing == "score" else "missing_signal_rows")
    assert not result["trades"].session.eq(windows.entry_session.iloc[1]).any()


def test_valid_below_threshold_week_liquidates_and_missing_ineligible_scores_are_allowed():
    windows, signals, opens, closes = fixture_inputs()
    signals.loc[signals.signal_session.eq(windows.signal_session.iloc[1]), ["eligible", "score_norm"]] = [False, np.nan]
    result = run((windows, signals, opens, closes), specification="R3")
    second = result["rebalances"].iloc[1]
    assert second.status == "cash"
    assert second.cash_after == pytest.approx(second.post_nav)
    assert second.traded_fraction == pytest.approx(1)
    assert result["rebalances"].iloc[-1].traded_fraction == 0
    assert result["summary"]["status"] == "completed"


@pytest.mark.parametrize("count,selected", [(39, 0), (40, 8), (41, 9), (49, 10), (50, 10)])
def test_selection_threshold_ceiling_and_ticker_ties(count, selected):
    rows = fixture_inputs(count=count, periods=1)[1]
    rows["score_norm"] = 1.0
    rows = rows.iloc[::-1]
    result = target_weights(rows, specification="R3")
    assert result["selected_count"] == selected
    assert list(result["weights"]) == sorted(rows.ticker)[:selected]
    if selected:
        assert list(result["weights"].values()) == [1 / selected] * selected


def test_no_future_labels_and_b2_ignores_scores():
    inputs = fixture_inputs(periods=1)
    inputs[1]["score_norm"] = np.nan
    inputs[1]["label"] = np.nan
    first = run(inputs)
    inputs[1]["label"] = 1000000
    second = run(inputs)
    for key in ("orders", "trades", "holdings", "daily_nav", "rebalances"):
        pd.testing.assert_frame_equal(first[key], second[key])
    assert first["summary"] == second["summary"]


def test_cash_only_account_does_not_need_irrelevant_stock_prices():
    inputs = fixture_inputs(periods=1)
    inputs[1]["eligible"] = False
    inputs[1]["score_norm"] = np.nan
    inputs[2].iloc[:] = np.nan
    inputs[3].iloc[:] = np.nan
    result = run(inputs, specification="R3")
    assert result["summary"]["final_nav"] == 1
    assert result["summary"]["mean_cash_weight"] == 1
    assert result["summary"]["max_drawdown"] == 0
    assert result["trades"].empty


def test_cagr_calendar_days_and_close_return_volatility():
    inputs = fixture_inputs(periods=1)
    inputs[2].iloc[-1] = 110
    result = run(inputs, cost_bps=0)
    summary = result["summary"]
    assert summary["calendar_days"] == 7
    assert summary["short_horizon_annualization"] is True
    assert summary["cagr"] == pytest.approx(1.1 ** (365.25 / 7) - 1)
    assert summary["annualized_volatility"] == 0  # final-open stub is excluded


@pytest.mark.parametrize("kind", ["gap", "duplicate", "time", "calendar", "signal_bool", "price_bool", "outside"])
def test_input_contract_rejects_structural_corruption(kind):
    windows, signals, opens, closes = fixture_inputs()
    if kind == "gap":
        windows.loc[1, "entry_session"] += pd.Timedelta(days=1)
    elif kind == "duplicate":
        signals = pd.concat([signals, signals.iloc[:1]])
    elif kind == "time":
        windows.loc[0, "entry_session"] += pd.Timedelta(hours=1)
    elif kind == "calendar":
        closes = closes.iloc[1:]
    elif kind == "signal_bool":
        signals["eligible"] = 1
    elif kind == "price_bool":
        opens["S00"] = True
    else:
        signals.loc[0, "ticker"] = "OUTSIDE"
    with pytest.raises(ValueError):
        run((windows, signals, opens, closes))


def test_b0_and_nonregistered_cost_refused():
    with pytest.raises(ValueError, match="B0"):
        run(fixture_inputs(), specification="B0")
    with pytest.raises(ValueError, match="cost"):
        run(fixture_inputs(), cost_bps=7)


def test_full_calendar_anniversary_is_not_short_even_in_a_365_day_year():
    windows, signals, opens, closes = fixture_inputs(periods=1)
    anniversary = windows.entry_session.iloc[0] + pd.DateOffset(years=1)
    windows.loc[0, "exit_session"] = anniversary
    opens.loc[anniversary] = 100.
    closes.loc[anniversary] = 100.
    result = run((windows, signals, opens, closes), cost_bps=0)
    assert result["summary"]["calendar_days"] == 365
    assert result["summary"]["short_horizon_annualization"] is False


def test_missing_held_open_retains_liquidation_intentions_without_fabricated_fills():
    inputs = fixture_inputs(periods=1)
    last = inputs[0].exit_session.iloc[-1]
    inputs[2].loc[last, "S00"] = np.nan
    report = run(inputs)
    pending = report["orders"].loc[report["orders"].session.eq(last)]
    assert set(pending.ticker) == {"S00", "S01"}
    assert pending.status.eq("unexecuted").all() and pending.target_weight.eq(0.).all()
    assert pending.target_value.isna().all() and pending.executed_delta_value.eq(0.).all()
    assert not report["trades"].session.eq(last).any()
