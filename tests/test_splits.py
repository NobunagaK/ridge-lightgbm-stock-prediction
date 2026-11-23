"""Synthetic timing, membership and panel-contract checks; no market downloads."""

import json

import numpy as np
import pandas as pd
import pytest

from stockrank.features import FEATURES
from stockrank.splits import load_panel, split_panel, validate_panel


def utc(day, clock="09:30"):
    return pd.Timestamp(f"{day} {clock}", tz="America/New_York").tz_convert("UTC")


def example_panel():
    rows = []
    for signal, entry, exit_ in [
        ("2015-12-31", "2016-01-04", "2016-01-11"),
        ("2019-12-20", "2019-12-23", "2019-12-30"),
        ("2019-12-27", "2019-12-30", "2020-01-06"),
        ("2020-01-03", "2020-01-06", "2020-01-13"),
        ("2020-12-24", "2020-12-28", "2021-01-04"),
        ("2020-12-31", "2021-01-04", "2021-01-11"),
        ("2023-12-22", "2023-12-26", "2024-01-02"),
    ]:
        for i, ticker in enumerate(("A", "B")):
            available = exit_ < "2024-01-01"
            rows.append({
                "ticker": ticker, "signal_session": pd.Timestamp(signal),
                "entry_session": pd.Timestamp(entry), "exit_session": pd.Timestamp(exit_),
                "signal_time": utc(signal, "16:00"), "entry_time": utc(entry),
                "exit_time": utc(exit_), "feature_time_max": utc(signal, "16:00"),
                "label_maturity_time": utc(exit_),
                "label_available_time": utc(exit_) if available else pd.NaT,
                "label": .01 * (i + 1) if available else np.nan,
                "quote_valid": True, "history_61_valid": True, "eligible": True,
                "label_available": available, "supervised_eligible": available,
                # Regression rows must not be dropped merely because N < 40.
                "eligible_count": 2, "ranking_eligible": False,
                "eligibility_reason": "", "label_reason": "" if available else "exit_outside_development",
                **{name: float(j + i) for j, name in enumerate(FEATURES)},
            })
    return pd.DataFrame(rows)


def missing_label(panel, index):
    panel.loc[index, "label"] = np.nan
    panel.loc[index, "label_available"] = False
    panel.loc[index, "supervised_eligible"] = False
    panel.loc[index, "label_available_time"] = pd.NaT
    panel.loc[index, "label_reason"] = "missing_or_invalid_exit_open"


def test_expanding_split_keeps_every_decision_and_shared_feature_rows():
    panel = example_panel()
    split = split_panel(panel, 2020)
    assert len(split.assignments) == len(panel)
    assert split.assignments.row_id.is_unique
    assert set(split.train.signal_session.dt.year) == {2015, 2019}
    assert len(split.train) == 4 and len(split.validation) == 2
    assert split.validation.signal_session.eq(pd.Timestamp("2020-01-03")).all()
    assert not split.train.ranking_eligible.any()
    assert set(FEATURES).issubset(split.train.columns)
    assert [len(v) for v in split.metadata["feature_groups"].values()] == [4, 11, 15]
    decisions = split.assignments.set_index("row_id")
    assert decisions.loc["A|2019-12-27", "exclusion_reason"] == "label_not_mature_before_validation"
    assert decisions.loc["A|2020-12-24", "exclusion_reason"] == "holding_period_crosses_validation_end"
    assert decisions.loc["A|2020-12-31", "candidate_role"] == "outside_fold"
    assert split.metadata["source_rows"] == sum(split.metadata[x] for x in (
        "train_rows", "validation_rows", "excluded_rows"))
    assert split.metadata["validation_start"] == "2020-01-01T05:00:00+00:00"
    json.dumps(split.metadata, allow_nan=False)


def test_entry_year_not_signal_year_controls_membership():
    split = split_panel(example_panel(), 2021)
    assert set(split.validation.row_id) == {"A|2020-12-31", "B|2020-12-31"}
    assert "A|2019-12-27" in set(split.train.row_id)
    assert "A|2020-12-24" not in set(split.train.row_id)
    assert "A|2015-12-31" in set(split.train.row_id)


@pytest.mark.parametrize("equal", [False, True])
def test_training_cutoff_is_strict_new_york_midnight(equal):
    panel = example_panel().iloc[4:6].copy()
    end = utc("2020-01-01", "00:00")
    if not equal:
        end -= pd.Timedelta(seconds=1)
    panel["exit_time"] = end
    panel["label_maturity_time"] = end
    panel["label_available_time"] = end
    panel["exit_session"] = end.tz_convert("America/New_York").tz_localize(None).normalize()
    split = split_panel(panel, 2020)
    assert len(split.train) == (0 if equal else 2)
    if equal:
        assert split.assignments.exclusion_reason.eq("label_not_mature_before_validation").all()


def test_missing_labels_excluded_from_training_but_retained_for_validation():
    panel = example_panel()
    missing_label(panel, 3)
    missing_label(panel, 7)
    split = split_panel(panel, 2020)
    assert len(split.train) == 3
    assert len(split.validation) == 2
    assert split.validation.label.isna().sum() == 1
    assert split.metadata["validation_missing_label_rows"] == 1
    row = split.assignments.set_index("row_id").loc["B|2019-12-20"]
    assert row.exclusion_reason == "label_unavailable"
    assert split.validation.eligible.all()


def test_holdout_scheduled_exit_does_not_allow_holdout_label_into_validation():
    panel = example_panel()
    split = split_panel(panel, 2023)
    last = split.assignments.loc[split.assignments.signal_session.eq(pd.Timestamp("2023-12-22"))]
    assert len(last) == 2
    assert last.candidate_role.eq("validation").all()
    assert last.exclusion_reason.eq("holding_period_crosses_validation_end").all()
    assert split.validation.empty


def test_future_values_and_input_order_cannot_change_training_rows():
    panel = example_panel()
    expected = split_panel(panel, 2020)
    changed = panel.copy(deep=True)
    future = changed.entry_time.ge(utc("2020-01-01", "00:00"))
    changed.loc[future, list(FEATURES)] *= -10000
    has_label = future & changed.label_available
    changed.loc[has_label, "label"] = 1000
    observed = split_panel(changed.sample(frac=1, random_state=17), 2020)
    pd.testing.assert_frame_equal(expected.train, observed.train)
    pd.testing.assert_frame_equal(expected.assignments, observed.assignments)
    pd.testing.assert_frame_equal(panel, example_panel())


def test_csv_roundtrip_and_existing_ids_are_stable(tmp_path):
    original = split_panel(example_panel(), 2020)
    parsed = validate_panel(example_panel())
    path = tmp_path / "panel.csv"
    parsed.to_csv(path, index=False)
    again = split_panel(load_panel(path), 2020)
    assert again.assignments.to_csv(index=False) == original.assignments.to_csv(index=False)
    assert again.metadata == original.metadata
    bad = parsed.copy()
    bad.loc[0, "row_id"] = "bad-key"
    with pytest.raises(ValueError, match="row_id"):
        validate_panel(bad)


@pytest.mark.parametrize("column,value,match", [
    ("eligible", "yes", "True/False"),
    ("label_available", 1, "True/False"),
    ("signal_time", "2015-12-31 21:00:00", "timezone-aware"),
    ("signal_session", "2015-12-31T00:00:00Z", "timezone-naive"),
    ("signal_session", "2015-12-31 12:00:00", "normalized"),
    ("feature_time_max", utc("2016-01-04", "12:00"), "feature_time_max"),
    ("label_maturity_time", utc("2016-01-12"), "label_maturity_time"),
    ("label_available_time", utc("2016-01-12"), "label_available_time"),
    ("label", np.inf, "Infinite label"),
    ("label", np.nan, "label_available disagrees"),
    ("ret_60", np.nan, "15 finite features"),
    ("quote_valid", False, "valid signal quote"),
    ("supervised_eligible", False, "supervised_eligible"),
    ("eligible_count", 50, "eligible_count"),
    ("ranking_eligible", True, "Mixed timestamps or ranking"),
])
def test_corrupted_contract_is_rejected(column, value, match):
    panel = example_panel()
    panel[column] = panel[column].astype(object)
    panel.loc[0, column] = value
    with pytest.raises(ValueError, match=match):
        split_panel(panel, 2020)


def test_duplicate_keys_and_mixed_week_times_rejected():
    panel = example_panel()
    with pytest.raises(ValueError, match="Duplicate"):
        split_panel(pd.concat([panel, panel.iloc[[0]]]), 2020)
    panel.loc[0, "entry_time"] += pd.Timedelta(days=1)
    panel.loc[0, "entry_session"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="Mixed timestamps"):
        split_panel(panel, 2020)


def test_two_signal_dates_in_one_iso_week_rejected():
    panel = example_panel()
    panel.loc[1, "signal_session"] = pd.Timestamp("2015-12-30")
    panel.loc[1, "signal_time"] = utc("2015-12-30", "16:00")
    panel.loc[1, "feature_time_max"] = utc("2015-12-30", "16:00")
    panel["eligible_count"] = panel.groupby("signal_session")["eligible"].transform("sum")
    with pytest.raises(ValueError, match="same ISO week"):
        split_panel(panel, 2020)


def test_invalid_order_and_holdout_entries_rejected():
    panel = example_panel().iloc[[-2]].copy()
    panel["eligible_count"] = 1
    panel["entry_session"] = pd.Timestamp("2024-01-01")
    panel["entry_time"] = utc("2024-01-01")
    with pytest.raises(ValueError, match="holdout entries"):
        split_panel(panel, 2023)
    panel["entry_time"] = panel["signal_time"]
    panel["entry_session"] = panel["signal_session"]
    with pytest.raises(ValueError, match="signal_time < entry_time"):
        split_panel(panel, 2023)


def test_observed_label_with_holdout_exit_is_rejected():
    panel = example_panel()
    last = panel.exit_session.ge(pd.Timestamp("2024-01-01"))
    panel.loc[last, "label"] = .01
    panel.loc[last, "label_available"] = True
    panel.loc[last, "supervised_eligible"] = True
    panel.loc[last, "label_available_time"] = panel.loc[last, "exit_time"]
    with pytest.raises(ValueError, match="holdout exit prices"):
        split_panel(panel, 2023)


@pytest.mark.parametrize("year", [2019, 2024, True, "2020", 2020.0])
def test_only_registered_development_years_allowed(year):
    with pytest.raises(ValueError, match="validation_year"):
        split_panel(example_panel(), year)


@pytest.mark.parametrize("value", [1 + 2j, True, np.bool_(False)])
def test_validate_panel_rejects_nonreal_features_before_numeric_conversion(value):
    panel = example_panel()
    panel["ret_1"] = panel.ret_1.astype(object)
    panel.loc[0, "ret_1"] = value
    with pytest.raises(ValueError, match="Non-numeric panel field: ret_1"):
        validate_panel(panel)
