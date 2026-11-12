import pandas as pd
import pytest

from stockrank.calendar import weekly_windows
from stockrank.labels import opening_returns


def test_labor_day_and_open_to_open_return():
    windows = weekly_windows("2020-09-04", "2020-09-05")
    row = windows.iloc[0]
    assert row.entry_session == pd.Timestamp("2020-09-08")
    assert row.exit_session == pd.Timestamp("2020-09-14")
    assert row.signal_time < row.entry_time < row.exit_time
    # The signal-day price is deliberately very different. The label excludes
    # the gap between signal close and the first executable opening price.
    prices = pd.Series([200., 100., 110.], index=pd.to_datetime([
        "2020-09-04", "2020-09-08", "2020-09-14"
    ]))
    result = opening_returns(prices, windows)
    assert result.iloc[0].label == pytest.approx(0.10)
    assert result.iloc[0].label_available_time == row.exit_time


def test_missing_open_does_not_use_previous_price():
    windows = weekly_windows("2020-09-04", "2020-09-05")
    prices = pd.Series([100., 110.], index=pd.to_datetime(["2020-09-04", "2020-09-14"]))
    assert opening_returns(prices, windows)["label"].isna().all()


def test_early_close_and_daylight_saving():
    early = weekly_windows("2020-11-27", "2020-11-28").iloc[0]
    assert early.signal_time == pd.Timestamp("2020-11-27 18:00:00Z")
    winter = weekly_windows("2020-03-06", "2020-03-07").iloc[0]
    summer = weekly_windows("2020-03-13", "2020-03-14").iloc[0]
    assert winter.signal_time.hour == 21
    assert summer.signal_time.hour == 20


def test_partial_week_does_not_create_a_premature_signal():
    assert weekly_windows("2020-11-23", "2020-11-26").empty


def test_future_price_change_cannot_change_matured_label():
    windows = weekly_windows("2020-09-04", "2020-09-05")
    prices = pd.Series([100., 110., 120.], index=pd.to_datetime([
        "2020-09-08", "2020-09-14", "2020-09-15"
    ]))
    before = opening_returns(prices, windows)
    prices.iloc[-1] = 9999
    pd.testing.assert_frame_equal(before, opening_returns(prices, windows))
