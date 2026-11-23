"""Baseline forecasts depend only on validated signal information."""

import json

import numpy as np
import pandas as pd
import pytest

from stockrank.baselines import baseline_policy, predict_baseline
from stockrank.features import FEATURES
from stockrank.metrics import evaluate_predictions


def signal_rows(size=5):
    day = pd.Timestamp("2023-06-02")
    close = pd.Timestamp("2023-06-02 16:00", tz="America/New_York").tz_convert("UTC")
    return pd.DataFrame({
        "ticker": [f"SYN{i:03}" for i in range(size)], "signal_session": day,
        "signal_time": close, "feature_time_max": close,
        "quote_valid": True, "history_61_valid": True, "eligible": True,
        "eligible_count": size, "ranking_eligible": size >= 40,
        **{name: np.linspace(-1., 1., size) + column for column, name in enumerate(FEATURES)},
    })


@pytest.mark.parametrize("specification", ["B0", "B1"])
def test_baselines_keep_row_order_index_and_do_not_require_labels(specification):
    rows = signal_rows().iloc[[3, 0, 4, 1, 2]].copy()
    rows.index = pd.Index([7, 7, 2, 9, 3], name="input_position")
    original = rows.copy(deep=True)
    actual = predict_baseline(rows, specification)
    expected_ids = rows.ticker + "|2023-06-02"
    assert actual.row_id.tolist() == expected_ids.tolist()
    assert actual.index.equals(rows.index)
    assert actual.eligible.all() and actual.status.eq("ok").all()
    assert actual.specification.eq(specification).all()
    expected = np.zeros(len(rows)) if specification == "B0" else rows.ret_20.to_numpy()
    np.testing.assert_array_equal(actual.prediction, expected)
    pd.testing.assert_frame_equal(rows, original)


@pytest.mark.parametrize("specification", ["B0", "B1"])
def test_future_labels_and_outcome_flags_are_never_read(specification):
    rows = signal_rows()
    expected = predict_baseline(rows, specification)
    rows["label"] = [np.nan, np.inf, "intentionally_unread", object(), -999.]
    rows["label_available"] = "irrelevant outcome flag"
    rows["supervised_eligible"] = False
    rows["label_available_time"] = "not parsed"
    rows["exit_time"] = "not parsed"
    rows["entry_time"] = "not parsed"
    pd.testing.assert_frame_equal(predict_baseline(rows, specification), expected)


def test_b1_is_exact_raw_ret20_with_no_clipping_or_scaling():
    rows = signal_rows()
    values = np.array([-1e9, -.050000000000003, 0., .8, 1e9])
    rows["ret_20"] = values
    actual = predict_baseline(rows, "B1")
    np.testing.assert_array_equal(actual.prediction.to_numpy(), values)


@pytest.mark.parametrize("specification", ["B0", "B1"])
def test_common_15_feature_and_history_gate_keeps_ineligible_rows(specification):
    rows = signal_rows()
    rows.loc[1, "rel_volume_60"] = np.nan
    rows.loc[1, "eligible"] = False
    rows.loc[2, ["quote_valid", "history_61_valid", "eligible"]] = False
    rows["eligible_count"] = 3
    result = predict_baseline(rows, specification)
    assert len(result) == 5
    assert result.eligible.tolist() == [True, False, False, True, True]
    assert result.loc[[1, 2], "prediction"].isna().all()
    assert result.loc[[1, 2], "status"].eq("signal_ineligible").all()
    assert np.isfinite(result.loc[[0, 3, 4], "prediction"]).all()


def test_baselines_do_not_filter_by_ranking_sample_size():
    small = signal_rows(2)
    assert not small.ranking_eligible.any()
    assert predict_baseline(small, "B0").eligible.sum() == 2
    assert predict_baseline(small, "B1").eligible.sum() == 2


def test_b0_mse_is_valid_while_constant_rank_ic_is_not_a_baseline_failure():
    rows = signal_rows(40)
    rows["label"] = np.tile([-.02, 0., .01, .03], 10)
    predictions = predict_baseline(rows, "B0")
    rows["row_id"] = predictions.row_id
    weekly = evaluate_predictions(rows, predictions.prediction.to_numpy()).iloc[0]
    assert weekly.mse == pytest.approx((.02**2 + .01**2 + .03**2) / 4)
    assert weekly.mse_status == "ok" and np.isnan(weekly.rank_ic)
    assert weekly.rank_status == "constant_prediction"
    policy = baseline_policy("B0")
    assert policy["allowed_metrics"] == ["mse"]
    assert policy["rank_ic_defined"] is False
    assert policy["constant_prediction_is_failure"] is False
    assert baseline_policy("B1")["allowed_metrics"] == ["rank_ic"]
    json.dumps(policy, allow_nan=False)


def test_baseline_policies_are_fresh_and_reject_portfolio_b2():
    policy = baseline_policy("B1")
    policy["allowed_metrics"].append("mse")
    assert baseline_policy("B1")["allowed_metrics"] == ["rank_ic"]
    for bad in ("B2", "ridge", "b0", None, ["B0"], np.array(["B0", "B1"])):
        with pytest.raises(ValueError, match="B0 or B1"):
            baseline_policy(bad)
        with pytest.raises(ValueError, match="B0 or B1"):
            predict_baseline(signal_rows(), bad)


@pytest.mark.parametrize("field,value,match", [
    ("eligible", "yes", "True/False"),
    ("eligible", 1, "True/False"),
    ("eligible", False, "15 finite features"),
    ("quote_valid", False, "valid signal quote"),
    ("history_61_valid", False, "15 finite features"),
    ("ret_20", np.nan, "15 finite features"),
    ("ret_1", np.inf, "15 finite features"),
    ("ret_20", "not numeric", "real numeric"),
    ("ret_20", True, "real numeric"),
    ("ret_1", 1j, "real numeric"),
    ("eligible_count", 40, "eligible_count"),
    ("signal_time", "2023-06-02 16:00", "timezone-aware"),
    ("signal_session", "2023-06-02T00:00:00Z", "timezone-naive"),
    ("signal_session", "2023-06-02 12:00:00", "normalized"),
    ("feature_time_max", "2023-06-02T20:00:01Z", "feature_time_max"),
    ("ticker", "bad|ticker", "ticker"),
])
def test_invalid_signal_contract_is_rejected(field, value, match):
    rows = signal_rows()
    rows[field] = rows[field].astype(object)
    rows.loc[0, field] = value
    with pytest.raises(ValueError, match=match):
        predict_baseline(rows, "B1")


def test_boolean_features_and_duplicate_or_missing_columns_rejected():
    rows = signal_rows()
    rows["ret_20"] = True
    with pytest.raises(ValueError, match="real numeric"):
        predict_baseline(rows)
    rows = signal_rows()
    with pytest.raises(ValueError, match="Missing baseline"):
        predict_baseline(rows.drop(columns="rel_volume_60"))
    with pytest.raises(ValueError, match="unique columns"):
        predict_baseline(pd.concat([rows, rows[["ret_1"]]], axis=1))
    with pytest.raises(ValueError, match="Duplicate"):
        predict_baseline(pd.concat([rows, rows.iloc[[0]]], ignore_index=True))


def test_row_keys_and_mixed_signal_times_cannot_be_forged():
    rows = signal_rows()
    rows["row_id"] = "bad"
    with pytest.raises(ValueError, match="row_id"):
        predict_baseline(rows)
    rows = signal_rows()
    rows.loc[0, "signal_time"] += pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="Mixed signal"):
        predict_baseline(rows)


def test_empty_signal_frame_and_csv_boolean_flags():
    rows = signal_rows()
    empty = predict_baseline(rows.iloc[:0], "B1")
    assert empty.empty and empty.columns.tolist() == [
        "row_id", "specification", "prediction", "eligible", "status"]
    for name in ("quote_valid", "history_61_valid", "eligible"):
        rows[name] = "True"
    assert predict_baseline(rows).eligible.all()
