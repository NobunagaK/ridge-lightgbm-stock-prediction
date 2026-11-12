"""Exchange sessions and actual open/close timestamps (including holidays/DST)."""

import pandas as pd
import exchange_calendars as xcals


def trading_schedule(start, end, calendar: str = "XNYS") -> pd.DataFrame:
    """Return sessions in [start, end); index is a date, timestamps are UTC."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start >= end:
        raise ValueError("start must precede end")
    cal = xcals.get_calendar(
        calendar, start=start - pd.Timedelta(days=7), end=end + pd.Timedelta(days=7)
    )
    schedule = cal.schedule.loc[(cal.schedule.index >= start) & (cal.schedule.index < end)]
    return schedule[["open", "close"]].copy()


def weekly_windows(start, end, calendar: str = "XNYS") -> pd.DataFrame:
    """Signal dates in [start, end), with the following two rebalance opens.

    Look beyond end for the calendar only, never for prices. Partial boundary
    weeks cannot turn a Wednesday into a Friday signal. This helper does not
    implement training/test partition or sample-eligibility rules.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start >= end:
        raise ValueError("start must precede end")
    schedule = trading_schedule(start - pd.Timedelta(days=10), end + pd.Timedelta(days=21), calendar)
    iso = schedule.index.isocalendar()
    signals = schedule.groupby([iso.year, iso.week]).tail(1).index
    rows = []
    for signal, next_signal in zip(signals[:-1], signals[1:]):
        if not start <= signal < end:
            continue
        entry = schedule.index[schedule.index.get_loc(signal) + 1]
        exit_ = schedule.index[schedule.index.get_loc(next_signal) + 1]
        rows.append({
            "signal_session": signal,
            "signal_time": schedule.loc[signal, "close"],
            "entry_session": entry,
            "entry_time": schedule.loc[entry, "open"],
            "exit_session": exit_,
            "exit_time": schedule.loc[exit_, "open"],
        })
    return pd.DataFrame(rows, columns=[
        "signal_session", "signal_time", "entry_session", "entry_time", "exit_session", "exit_time"
    ])
