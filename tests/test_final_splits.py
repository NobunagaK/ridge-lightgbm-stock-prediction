"""Final fitting uses one complete development panel, never concatenated folds."""

import json

import numpy as np
import pandas as pd
import pytest

from stockrank.calendar import weekly_windows
from stockrank.features import FEATURES
from stockrank.splits import split_final_fit, split_panel


@pytest.fixture
def panel():
    signals = {"2015-12-18", "2015-12-31", "2019-12-27", "2020-12-24",
               "2022-12-30", "2023-12-15", "2023-12-22"}
    windows = weekly_windows("2015-12-01", "2024-01-01")
    windows = windows[windows.signal_session.dt.strftime("%Y-%m-%d").isin(signals)]
    assert len(windows) == len(signals)
    rows = []
    for window in windows.to_dict(orient="records"):
        for number, ticker in enumerate(("SYNAAA", "SYNBBB")):
            available = window["exit_session"] < pd.Timestamp("2024-01-01")
            rows.append({
                **window, "ticker": ticker, "feature_time_max": window["signal_time"],
                "label_maturity_time": window["exit_time"],
                "label_available_time": window["exit_time"] if available else pd.NaT,
                "label": .01 * (number + 1) if available else np.nan,
                "quote_valid": True, "history_61_valid": True, "eligible": True,
                "label_available": available, "supervised_eligible": available,
                "ranking_eligible": False, "eligible_count": 2,
                **{name: float(column + number) for column, name in enumerate(FEATURES)},
            })
    return pd.DataFrame(rows)


def test_final_fit_keeps_internal_year_crossings_and_all_source_decisions(panel):
    original = panel.copy(deep=True)
    final = split_final_fit(panel)
    assert len(final.train) == 10
    assert len(final.assignments) == len(panel) == 14
    assert final.train.row_id.is_unique
    for signal in ("2015-12-31", "2019-12-27", "2020-12-24", "2022-12-30"):
        assert f"SYNAAA|{signal}" in set(final.train.row_id)
    assert not final.train.ranking_eligible.any()
    assert "SYNAAA|2019-12-27" not in set(split_panel(panel, 2020).train.row_id)
    decisions = final.assignments.set_index("row_id")
    assert decisions.loc["SYNAAA|2015-12-18", "exclusion_reason"] == "entry_before_training_start"
    assert decisions.loc["SYNAAA|2023-12-22", "exclusion_reason"] == (
        "label_unavailable;label_not_mature_before_final_fit")
    assert final.metadata["train_start"] == "2016-01-01T05:00:00+00:00"
    assert final.metadata["train_end"] == final.metadata["label_cutoff"] == "2024-01-01T05:00:00+00:00"
    assert final.metadata["train_rows"] + final.metadata["excluded_rows"] == len(panel)
    assert [len(names) for names in final.metadata["feature_groups"].values()] == [4, 11, 15]
    json.dumps(final.metadata, allow_nan=False)
    pd.testing.assert_frame_equal(panel, original)


def test_missing_labels_and_shared_feature_eligibility_are_audited(panel):
    missing = panel.ticker.eq("SYNBBB") & panel.signal_session.eq(pd.Timestamp("2019-12-27"))
    panel.loc[missing, "label"] = np.nan
    panel.loc[missing, ["label_available", "supervised_eligible"]] = False
    panel.loc[missing, "label_available_time"] = pd.NaT
    ineligible = panel.ticker.eq("SYNBBB") & panel.signal_session.eq(pd.Timestamp("2020-12-24"))
    panel.loc[ineligible, "rel_volume_60"] = np.nan
    panel.loc[ineligible, ["eligible", "supervised_eligible"]] = False
    panel["eligible_count"] = panel.groupby("signal_session").eligible.transform("sum")
    final = split_final_fit(panel)
    assert len(final.train) == 8
    decisions = final.assignments.set_index("row_id")
    assert decisions.loc["SYNBBB|2019-12-27", "exclusion_reason"] == "label_unavailable"
    assert decisions.loc["SYNBBB|2020-12-24", "exclusion_reason"] == "signal_ineligible"


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_label_cutoff_is_strict_new_york_midnight(panel, offset):
    # Synthetic midnight probes isolate the boundary, not exchange-open scheduling.
    rows = panel[panel.signal_session.eq(pd.Timestamp("2023-12-22"))].copy()
    cutoff = pd.Timestamp("2024-01-01", tz="America/New_York").tz_convert("UTC")
    exit_time = cutoff + pd.Timedelta(seconds=offset)
    rows["exit_time"] = rows["label_maturity_time"] = exit_time
    rows["exit_session"] = exit_time.tz_convert("America/New_York").tz_localize(None).normalize()
    if offset < 0:
        rows["label"] = .01
        rows["label_available"] = rows["supervised_eligible"] = True
        rows["label_available_time"] = exit_time
    final = split_final_fit(rows)
    assert len(final.train) == (2 if offset < 0 else 0)
    assert len(final.assignments) == 2
    if offset >= 0:
        assert final.assignments.exclusion_reason.str.contains("label_not_mature_before_final_fit").all()
        rows["label"] = .01
        rows["label_available"] = rows["supervised_eligible"] = True
        rows["label_available_time"] = exit_time
        with pytest.raises(ValueError, match="holdout exit prices"):
            split_final_fit(rows)


@pytest.mark.parametrize("offset, expected", [(-1, 0), (0, 2), (1, 2)])
def test_entry_cutoff_is_inclusive_at_2016_start(panel, offset, expected):
    rows = panel[panel.signal_session.eq(pd.Timestamp("2015-12-31"))].copy()
    start = pd.Timestamp("2016-01-01", tz="America/New_York").tz_convert("UTC")
    entry = start + pd.Timedelta(seconds=offset)
    rows["entry_time"] = entry
    rows["entry_session"] = entry.tz_convert("America/New_York").tz_localize(None).normalize()
    final = split_final_fit(rows)
    assert len(final.train) == expected


def test_final_split_is_order_independent_and_rejects_duplicated_fold_rows(panel):
    expected = split_final_fit(panel)
    actual = split_final_fit(panel.sample(frac=1, random_state=29))
    pd.testing.assert_frame_equal(actual.train, expected.train)
    pd.testing.assert_frame_equal(actual.assignments, expected.assignments)
    assert actual.metadata == expected.metadata
    with pytest.raises(ValueError, match="Duplicate"):
        split_final_fit(pd.concat([panel, panel.iloc[[0]]], ignore_index=True))


def test_final_split_rejects_invalid_timing_and_holdout_entry(panel):
    bad = panel.copy(deep=True)
    bad.loc[0, "feature_time_max"] = bad.loc[0, "signal_time"] + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="feature_time_max"):
        split_final_fit(bad)
    bad = panel[panel.signal_session.eq(pd.Timestamp("2023-12-22"))].copy()
    bad["entry_session"] = pd.Timestamp("2024-01-01")
    bad["entry_time"] = pd.Timestamp("2024-01-01 09:30", tz="America/New_York").tz_convert("UTC")
    with pytest.raises(ValueError, match="holdout entries"):
        split_final_fit(bad)


def test_invalid_signal_flags_are_not_repaired(panel):
    panel.loc[0, "ret_1"] = np.nan
    with pytest.raises(ValueError, match="15 finite features"):
        split_final_fit(panel)
