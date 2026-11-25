"""Hand-calculated weekly metrics and prediction-independent missing-data rules."""

import json

import numpy as np
import pandas as pd
import pytest

from stockrank.metrics import build_evaluation_mask, evaluate_predictions


def week(day="2020-01-03", labels=None, *, size=40, eligible_count=None):
    labels = np.arange(size, dtype=float) if labels is None else np.asarray(labels, dtype=float)
    size = len(labels)
    count = size if eligible_count is None else eligible_count
    eligible = np.arange(size) < count
    available = np.isfinite(labels)
    return pd.DataFrame({
        "row_id": [f"T{i:02}|{day}" for i in range(size)],
        "ticker": [f"T{i:02}" for i in range(size)],
        "signal_session": pd.Timestamp(day),
        "eligible": eligible, "ranking_eligible": count >= 40, "eligible_count": count,
        "label": labels, "label_available": available,
        "supervised_eligible": eligible & available,
        "label_reason": np.where(available, "", "missing_exit"),
    })


@pytest.mark.parametrize("sign, expected", [(1, 1), (-1, -1)])
def test_perfect_and_reversed_rankings(sign, expected):
    rows = week(labels=np.tile([0, 1, 2, 3], 10))
    predictions = sign * rows.label.to_numpy()
    result = evaluate_predictions(rows, predictions).iloc[0]
    assert result.rank_ic == pytest.approx(expected)
    assert result.mse == pytest.approx(0 if sign == 1 else 14)
    assert result.rank_status == result.mse_status == "ok"
    assert result.eligible_count == result.labeled_count == 40


def test_ties_use_average_ranks_and_hand_calculated_mse():
    rows = week(labels=np.tile([1, 1, 2, 3], 10))
    result = evaluate_predictions(rows, np.tile([1, 2, 2, 3], 10)).iloc[0]
    assert result.rank_ic == pytest.approx(5 / 6)
    assert result.mse == pytest.approx(1 / 4)


def test_mse_aggregates_by_week_and_output_keeps_chronological_order():
    first, second = week(), week("2020-01-10", size=50)
    rows = pd.concat([second, first], ignore_index=True)
    predictions = np.r_[second.label.to_numpy() + 3, first.label.to_numpy() + 1]
    result = evaluate_predictions(rows, predictions)
    assert result.signal_session.tolist() == [pd.Timestamp("2020-01-03"), pd.Timestamp("2020-01-10")]
    assert result.mse.tolist() == [1, 9]
    assert result.mse.mean() == 5
    assert result.mse.mean() != pytest.approx((40 + 50 * 9) / 90)


def test_missing_labels_preserve_signal_gate_and_shared_sample():
    labels = np.r_[np.arange(30, dtype=float), np.full(20, np.nan)]
    rows = week(labels=labels)
    mask = build_evaluation_mask(rows)
    assert len(mask) == 50
    assert mask.evaluation_eligible.sum() == mask.mse_eligible.sum() == 30
    assert mask.week_status.eq("ok").all()
    assert mask.iloc[30:].row_status.eq("label_unavailable").all()
    predictions = np.arange(50, dtype=float)
    first = evaluate_predictions(rows, predictions).iloc[0]
    second = evaluate_predictions(rows, -predictions).iloc[0]
    assert first.rank_ic == pytest.approx(1)
    assert second.rank_ic == pytest.approx(-1)
    assert first.eligible_count == 50 and first.labeled_count == 30
    assert first.missing_label_count == 20
    assert json.loads(first.missing_label_reasons) == {"missing_exit": 20}
    predictions[-1] = np.nan
    with pytest.raises(ValueError, match="Nonfinite predictions"):
        evaluate_predictions(rows, predictions)


def test_constant_prediction_keeps_week_and_mse_for_global_rejection():
    rows = pd.concat([week(), week("2020-01-10")], ignore_index=True)
    predictions = np.r_[np.arange(40), np.full(40, 19.5)]
    result = evaluate_predictions(rows, predictions)
    assert len(result) == 2 and result.common_rank_eligible.all()
    assert result.rank_status.tolist() == ["ok", "constant_prediction"]
    assert (result.common_rank_eligible & result.prediction_constant).any()
    assert np.isnan(result.loc[1, "rank_ic"])
    assert result.loc[1, "mse"] == pytest.approx(133.25)
    assert result.mse_status.eq("ok").all()
    # Common masks depend on the targets, never the candidate's predictions.
    assert build_evaluation_mask(rows).evaluation_eligible.all()


def test_constant_targets_disable_only_rank_ic():
    rows = week(labels=np.ones(40))
    mask = build_evaluation_mask(rows)
    result = evaluate_predictions(rows, np.ones(40) * 2).iloc[0]
    assert not mask.evaluation_eligible.any() and mask.mse_eligible.all()
    assert result.rank_status == "constant_target" and not result.common_rank_eligible
    assert np.isnan(result.rank_ic) and result.mse == 1


def test_below_signal_gate_still_has_mse_but_zero_eligible_week_is_retained():
    rows = pd.concat([
        week(eligible_count=39), week("2020-01-10", eligible_count=0),
    ], ignore_index=True)
    predictions = np.full(80, np.nan)
    predictions[:39] = rows.label.iloc[:39] + 2
    result = evaluate_predictions(rows, predictions)
    assert len(result) == 2 and result.source_count.tolist() == [40, 40]
    assert result.eligible_count.tolist() == [39, 0]
    assert result.rank_status.eq("below_minimum_stocks").all()
    assert result.rank_ic.isna().all()
    assert result.loc[0, "mse"] == 4
    assert np.isnan(result.loc[1, "mse"])
    assert result.mse_status.tolist() == ["ok", "no_available_labels"]
    mask = build_evaluation_mask(rows)
    assert mask.mse_eligible.sum() == 39
    assert mask.iloc[39:].row_status.eq("signal_ineligible").all()


@pytest.mark.parametrize("available", [0, 1])
def test_insufficient_labels_are_common_invalid_rank_weeks(available):
    labels = np.full(40, np.nan)
    labels[:available] = 2
    rows = week(labels=labels)
    result = evaluate_predictions(rows, np.ones(40)).iloc[0]
    assert result.rank_status == "insufficient_labels"
    assert not result.common_rank_eligible and np.isnan(result.rank_ic)
    assert result.labeled_count == available
    if available:
        assert result.mse == 1 and result.mse_status == "ok"
    else:
        assert np.isnan(result.mse) and result.mse_status == "no_available_labels"


def test_masks_preserve_input_order_index_and_input_values():
    rows = week().iloc[::-1].copy()
    rows.index = [7] * 40
    original = rows.copy(deep=True)
    mask = build_evaluation_mask(rows)
    assert mask.row_id.tolist() == rows.row_id.tolist()
    assert mask.index.equals(rows.index)
    assert evaluate_predictions(rows, rows.label.to_numpy()).iloc[0].rank_ic == pytest.approx(1)
    pd.testing.assert_frame_equal(rows, original)


@pytest.mark.parametrize("predictions, match", [
    (np.ones(39), "one-dimensional"),
    (np.ones((40, 1)), "one-dimensional"),
    (np.full(40, np.nan), "Nonfinite"),
    (np.full(40, np.inf), "Nonfinite"),
    (np.ones(40, dtype=complex), "real numeric"),
    (np.full(40, "1"), "real numeric"),
    (np.ones(40, dtype=bool), "real numeric"),
])
def test_invalid_predictions_fail_without_changing_sample(predictions, match):
    with pytest.raises(ValueError, match=match):
        evaluate_predictions(week(), predictions)


def test_infinite_ineligible_prediction_is_not_silently_accepted():
    rows = week(eligible_count=0)
    with pytest.raises(ValueError, match="infinite"):
        evaluate_predictions(rows, np.full(40, np.inf))


@pytest.mark.parametrize("column, value, match", [
    ("row_id", "duplicate", "row_id"),
    ("eligible_count", 39, "eligible_count"),
    ("ranking_eligible", False, "ranking_eligible"),
    ("eligible", "False", "boolean"),
    ("label_available", False, "label_available"),
    ("supervised_eligible", False, "supervised_eligible"),
    ("label", np.inf, "Infinite label"),
    ("signal_session", pd.Timestamp("2020-01-03 12:00"), "daily session dates"),
])
def test_invalid_rows_raise(column, value, match):
    rows = week()
    rows[column] = value
    with pytest.raises(ValueError, match=match):
        build_evaluation_mask(rows)


def test_different_timestamps_cannot_split_one_cross_section():
    rows = week()
    rows["entry_time"] = pd.Timestamp("2020-01-06 14:30", tz="UTC")
    rows.loc[0, "entry_time"] = pd.Timestamp("2020-01-07 14:30", tz="UTC")
    with pytest.raises(ValueError, match="Mixed timestamps"):
        build_evaluation_mask(rows)
    rows = pd.concat([week("2020-01-02"), week("2020-01-03")], ignore_index=True)
    with pytest.raises(ValueError, match="same ISO week"):
        build_evaluation_mask(rows)


def test_missing_reason_falls_back_and_mse_overflow_fails_explicitly():
    rows = week(labels=np.r_[np.arange(39, dtype=float), np.nan]).drop(columns="label_reason")
    mask = build_evaluation_mask(rows)
    assert mask.iloc[-1].label_reason == "label_unavailable"
    with pytest.raises(ValueError, match="MSE overflow"):
        evaluate_predictions(rows, np.full(40, 1e308))


def test_tiny_nonconstant_predictions_are_not_misclassified_as_constant():
    rows = week()
    result = evaluate_predictions(rows, np.arange(40) * 1e-200).iloc[0]
    assert not result.prediction_constant and result.rank_ic == pytest.approx(1)


@pytest.mark.parametrize("errors, expected_mse, expected_mae", [
    (np.full(40, 1e154), 1e308, 1e154),
    (np.r_[5e154, np.zeros(39)], 6.25e307, 1.25e153),
])
def test_finite_mse_survives_intermediate_sum_or_square_overflow(errors, expected_mse, expected_mae):
    rows = week()
    # Forty equal errors have MSE e²; one nonzero error has MSE e² / 40.
    # The first overflows only the sum, the second the individual square.
    result = evaluate_predictions(
        rows, rows.label.to_numpy(), return_predictions=rows.label.to_numpy() + errors,
    ).iloc[0]
    assert result.mse_status == "ok"
    assert result.mse == pytest.approx(expected_mse, rel=2e-15)
    assert result.mae == pytest.approx(expected_mae, rel=2e-15)
    assert result.rank_ic == pytest.approx(1)


def test_ordinary_mse_keeps_historical_float_result_exactly():
    rows = week(labels=np.linspace(-.037, .053, 40))
    predictions = np.sin(np.arange(40)) * .031
    historical = float(np.mean(np.square(predictions - rows.label.to_numpy())))
    assert evaluate_predictions(rows, predictions).iloc[0].mse == historical


@pytest.mark.parametrize("errors", [np.full(40, 1e155), np.r_[1e156, np.zeros(39)]])
def test_unrepresentable_mse_still_fails_after_scaled_retry(errors):
    with pytest.raises(ValueError, match="MSE overflow"):
        evaluate_predictions(week(), errors)
