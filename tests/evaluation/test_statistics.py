"""Hand-checkable weekly and seed-hierarchical reports, with no fitting/network."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from stockrank.evaluation import statistics as stats
from stockrank.metrics import evaluate_predictions
from stockrank.posttraining.protocol import CONTROLS, METHODS


@pytest.fixture
def interval_calls(monkeypatch):
    calls = []
    def interval(ordinals, values, **kwargs):
        calls.append((np.asarray(ordinals).copy(), np.asarray(values).copy(), kwargs))
        point = float(np.mean(values)) if len(values) else None
        return {"status": "ok" if len(values) else "no_pairs", "point_estimate": point,
                "lower": point, "upper": point}
    monkeypatch.setattr(stats, "paired_interval", interval)
    return calls


def fixture_data(weeks=2, *, family="mainline", seeds=(11, 29, 47), sizes=None):
    dates = pd.date_range("2020-01-03", periods=weeks, freq="W-FRI")
    calendar = pd.DataFrame({"signal_session": dates, "entry_year": 2020})
    sizes = [40] * weeks if sizes is None else sizes
    panel = pd.DataFrame([{"row_id": f"{week}-{stock}", "signal_session": date,
                           "eligible": True, "ranking_eligible": sizes[week] >= 40,
                           "label": (stock % 4) / 100., "label_reason": ""}
                          for week, date in enumerate(dates) for stock in range(sizes[week])])
    roster = ([(name, None) for name in stats.MAIN_SPECIFICATIONS] if family == "mainline" else
              [(name, None) for name in CONTROLS] + [(name, seed) for name in METHODS for seed in seeds])
    frames = []
    for name, seed in roster:
        frame = pd.DataFrame({"row_id": panel.row_id, "specification": name, "seed": seed,
                              "score_norm": panel.label, "y_pred_return": panel.label,
                              "eligible": True, "status": "ok"})
        if name == "B0":
            frame[["score_norm", "y_pred_return"]] = 0.
        if name == "B1":
            frame["y_pred_return"] = np.nan
        frames.append(frame)
    return panel, pd.concat(frames, ignore_index=True), calendar


def method(result, name):
    return next(row for row in result["summary"]["specifications"] if row["specification"] == name)


def test_week_equal_weight_and_tied_ranks_use_raw_return_mse(interval_calls):
    panel, predictions, calendar = fixture_data(sizes=[40, 80])
    selected = predictions.specification.eq("R3")
    week = predictions.row_id.str.split("-").str[0].astype(int)
    labels = predictions.row_id.map(panel.set_index("row_id").label)
    predictions.loc[selected, "y_pred_return"] = labels[selected] + np.where(week[selected].eq(0), 1., 3.)
    # Four repeated groups: target average ranks vs [1.5,1.5,3,4] gives 3/sqrt(10).
    predictions.loc[selected, "score_norm"] = labels[selected].map({0.: 0., .01: 0., .02: 1., .03: 2.})
    before = predictions.copy(deep=True)
    result = stats.analyze("mainline", panel, predictions, calendar, "development_validation")
    assert method(result, "R3")["mean_rank_ic"] == pytest.approx(3 / np.sqrt(10))
    assert method(result, "R3")["mean_weekly_mse"] == pytest.approx(5.)  # Pooled stock mean would be 19/3.
    assert method(result, "R3")["mean_weekly_mae"] is None
    auxiliary = result["summary"]["auxiliary_comparisons"]
    assert [(row["method"], row["reference"]) for row in auxiliary] == [
        ("L3", "B1"), ("R3", "B1"), ("L1", "R1"), ("L2", "R2")]
    assert auxiliary[0]["mse_relative_to_reference"] == {"status": "not_applicable"}
    pd.testing.assert_frame_equal(predictions, before)
    args = interval_calls[0][2]
    assert args == {"block_length": 4, "repetitions": 2000, "seed": 42, "confidence": .95}
    json.dumps(result["summary"], allow_nan=False)


def test_baseline_metric_policy_skips_unused_arithmetic_and_huge_momentum(interval_calls, monkeypatch):
    panel, predictions, calendar = fixture_data(1)
    b0 = predictions.specification.eq("B0")
    b1 = predictions.specification.eq("B1")
    predictions.loc[b0, "score_norm"] = np.inf  # Unused ranking channel.
    predictions.loc[b1, "y_pred_return"] = np.inf  # Uncalibrated momentum is not a return forecast.
    predictions.loc[b1, "score_norm"] = np.tile([.25, .5, .75, 1.], 10) * 1e308
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = stats.analyze("mainline", panel, predictions, calendar, "development_validation")
    assert method(result, "B0")["mean_rank_ic"] is None
    assert method(result, "B0")["mean_weekly_mse"] == pytest.approx(np.mean(panel.label ** 2))
    assert method(result, "B1")["mean_rank_ic"] == pytest.approx(1.)
    assert method(result, "B1")["mean_weekly_mse"] is None
    assert np.isfinite(result["weekly_metrics"].query("specification == 'B1'").score_std).all()
    def forbidden(*args, **kwargs):
        raise AssertionError("MSE-only evaluation must never rank")
    monkeypatch.setattr("stockrank.metrics.rankdata", forbidden)
    table = evaluate_predictions(panel, np.full(40, np.inf), return_predictions=np.zeros(40), allowed_metrics=("mse",))
    assert table.rank_status.tolist() == ["not_applicable"]


@pytest.mark.parametrize("missing,unstable", [(1, False), (2, True)])
def test_missing_calendar_weeks_use_full_denominator_and_rolling_gaps(interval_calls, missing, unstable):
    panel, predictions, calendar = fixture_data(20)
    # A source gap, rather than a prediction-conditioned removal.
    removed = set(calendar.signal_session.iloc[6:6 + missing])
    panel = panel.loc[~panel.signal_session.isin(removed)]
    predictions = predictions.loc[predictions.row_id.isin(panel.row_id)]
    result = stats.analyze("mainline", panel, predictions, calendar, "development_validation")
    comparison = result["summary"]["primary_comparisons"][0]
    assert comparison["expected_weeks"] == 20 and comparison["excluded_weeks"] == missing
    assert comparison["unstable_coverage"] is unstable
    assert comparison["shared_exclusion_causes"]["data"]["no_source_rows"] == missing
    weekly = result["method_weekly_metrics"].query("specification == 'R3'").reset_index(drop=True)
    assert np.isnan(weekly.loc[12, "rolling_ic_13"])
    assert np.isnan(weekly.loc[18, "rolling_ic_13"])
    if missing == 1:
        assert weekly.loc[19, "rolling_ic_13"] == pytest.approx(1.)
    else:
        assert np.isnan(weekly.loc[19, "rolling_ic_13"])
    ordinals = interval_calls[0][0]
    assert np.diff(ordinals).max() == missing + 1  # Gaps are not compressed before bootstrap.


def test_seed_mean_is_not_ensemble_and_auxiliary_failure_does_not_shrink_primary(interval_calls):
    panel, predictions, calendar = fixture_data(family="posttraining")
    pg = predictions.specification.eq("E-PG")
    predictions.loc[pg, "score_norm"] *= np.where(predictions.loc[pg, "seed"].eq(11), 100., -1.)
    # A failed auxiliary group must not invalidate either registered hypothesis.
    predictions.loc[predictions.specification.eq("C-RANK"), "status"] = "fit_failed"
    result = stats.analyze("posttraining", panel, predictions, calendar, "development_validation")
    h1, h2 = result["summary"]["primary_comparisons"]
    assert method(result, "E-PG")["mean_rank_ic"] == pytest.approx(-1 / 3)
    assert h1["point_estimate"] == pytest.approx(-4 / 3)
    assert h1["paired_weeks"] == h2["paired_weeks"] == 2
    assert h1["descriptive_criteria"]["at_least_4_of_5_seeds_positive"] is None
    assert h1["improvement_claim_authorized"] is False
    assert result["seed_breakdown"]["ensemble"] is False
    # Averaging the raw PG scores would instead recover a perfectly positive ordering.
    ensemble = predictions.loc[pg].groupby("row_id").score_norm.mean().reindex(panel.row_id)
    assert np.corrcoef(ensemble, panel.label)[0, 1] == pytest.approx(1.)
    assert len(interval_calls) == 6
    for first, second in zip(interval_calls[:3], interval_calls[3:]):
        np.testing.assert_array_equal(first[0], second[0])
        assert first[2] == second[2]
    assert [row[2]["block_length"] for row in interval_calls[:3]] == [8, 4, 13]
    assert interval_calls[0][2]["confidence"] == .975
    auxiliary = next(row for row in result["summary"]["auxiliary_comparisons"] if row["reference"] == "C-RANK")
    assert auxiliary["paired_weeks"] == 0 and auxiliary["point_estimate"] is None


def test_missing_seed_joint_support_discloses_own_and_other_method_loss(interval_calls):
    panel, predictions, calendar = fixture_data(family="posttraining")
    bad = predictions.specification.eq("E-SPSA") & predictions.seed.eq(47) & predictions.row_id.str.startswith("0-")
    predictions = predictions.loc[~bad]
    result = stats.analyze("posttraining", panel, predictions, calendar, "development_validation")
    h1, h2 = result["summary"]["primary_comparisons"]
    assert h1["own_pair_available_weeks"] == 2
    assert h1["excluded_by_shared_primary_support"] == 1
    assert h2["own_pair_available_weeks"] == 1 and h2["excluded_for_own_evidence"] == 1
    assert h1["paired_weeks"] == h2["paired_weeks"] == 1
    assert h2["own_exclusion_causes"]["method"] == {"invalid_prediction": 1}
    rows = result["weekly_metrics"].query("specification == 'E-SPSA' and seed == 47")
    assert rows.iloc[0].prediction_failure_count == 40
    assert json.loads(rows.iloc[0].prediction_failure_reasons) == {"missing_prediction": 40}


def test_missing_label_still_requires_prediction_and_mse_mask_is_independent(interval_calls):
    panel, predictions, calendar = fixture_data(2, sizes=[40, 39])
    panel.loc[0, "label"] = np.nan
    row = predictions.specification.eq("L3") & predictions.row_id.eq("0-0")
    predictions.loc[row, "score_norm"] = np.nan
    result = stats.analyze("mainline", panel, predictions, calendar, "development_validation")
    l3 = result["weekly_metrics"].query("specification == 'L3'").reset_index(drop=True)
    assert l3.loc[0, "rank_status"] == "invalid_prediction"
    assert l3.loc[0, "prediction_failure_count"] == 1
    assert l3.loc[1, "rank_status"] == "below_minimum_stocks"
    assert l3.loc[1, "mse"] == pytest.approx(0.)


def test_five_seed_annual_dispersion_and_mse_reported_threshold(interval_calls):
    panel, predictions, calendar = fixture_data(family="posttraining", seeds=(11, 29, 47, 71, 101))
    old = calendar.signal_session.tolist()
    new = [pd.Timestamp("2020-12-25"), pd.Timestamp("2021-01-01")]
    panel["signal_session"] = panel.signal_session.replace(dict(zip(old, new)))
    calendar["signal_session"], calendar["entry_year"] = new, [2020, 2021]
    labels = predictions.row_id.map(panel.set_index("row_id").label)
    sup = predictions.specification.eq("C-SUP")
    pg = predictions.specification.eq("E-PG")
    predictions.loc[sup, "y_pred_return"] = labels[sup] + 1.
    predictions.loc[pg, "y_pred_return"] = labels[pg] + np.sqrt(1.05)
    result = stats.analyze("posttraining", panel, predictions, calendar, "in_sample")
    h1 = result["summary"]["primary_comparisons"][0]
    assert h1["mse_relative_to_c_sup"]["ratio"] == pytest.approx(1.05)
    assert h1["mse_deterioration_over_5_percent"] is (h1["mse_relative_to_c_sup"]["ratio"] > 1.05)
    assert stats._mse_tradeoff(1.05) is False
    assert stats._mse_tradeoff(np.nextafter(1.05, np.inf)) is True
    assert len(h1["seed_mean_differences"]) == 5
    assert [row["entry_year"] for row in h1["by_entry_year"]] == [2020, 2021]
    assert len(result["seed_breakdown"]["rows"]) == 17
    assert len(result["seed_breakdown"]["dispersion"]) == 9
    json.dumps(result["seed_breakdown"], allow_nan=False)


@pytest.mark.parametrize("change", ["future_signal", "future_label", "outside_calendar", "duplicate", "unknown_seed"])
def test_bad_keys_and_clear_temporal_breaches_are_rejected(interval_calls, change):
    panel, predictions, calendar = fixture_data(1)
    if change == "future_signal":
        panel["signal_session"] = calendar["signal_session"] = pd.Timestamp("2024-01-05")
    elif change == "future_label":
        panel["exit_time"] = pd.Timestamp("2024-01-02", tz="America/New_York")
    elif change == "outside_calendar":
        panel["signal_session"] += pd.Timedelta(weeks=1)
    elif change == "duplicate":
        predictions = pd.concat([predictions, predictions.iloc[:1]], ignore_index=True)
    else:
        predictions.loc[0, "seed"] = 999
    with pytest.raises(ValueError):
        stats.analyze("mainline", panel, predictions, calendar, "development_validation")


def test_existing_metric_call_schema_is_unchanged():
    panel, _, _ = fixture_data(1)
    ordinary = evaluate_predictions(panel, panel.label.to_numpy())
    assert "mae" not in ordinary and ordinary.rank_ic.iloc[0] == pytest.approx(1.)
    with_returns = evaluate_predictions(panel, panel.label.to_numpy(), return_predictions=panel.label.to_numpy())
    assert "mae" in with_returns and with_returns.mae.iloc[0] == pytest.approx(0.)


def test_finite_large_numeric_summaries_never_publish_infinite_json():
    assert stats._mean([1e308, 1e308]) == 1e308
    ratio = stats._ratio(np.array([1e300]), np.array([1e-300]))
    assert ratio["ratio"] is None and ratio["status"] == "ratio_overflow"
    json.dumps(ratio, allow_nan=False)


def test_actual_bootstrap_keeps_both_hypotheses_identically_paired():
    panel, predictions, calendar = fixture_data(16, family="posttraining")
    result = stats.analyze("posttraining", panel, predictions, calendar, "development_validation")
    intervals = result["bootstrap_results"]["comparisons"]
    for block in ("8", "4", "13"):
        h1, h2 = intervals["H1"][block], intervals["H2"][block]
        assert h1["status"] == h2["status"] == "ok"
        assert h1["resampling_indices_sha256"] == h2["resampling_indices_sha256"]
        assert h1["point_estimate"] == h1["lower"] == h1["upper"] == 0.


def test_mse_overflow_does_not_discard_finite_rank_or_mae(interval_calls):
    panel, predictions, calendar = fixture_data(1, family="posttraining")
    predictions.loc[predictions.specification.eq("E-PG"), "y_pred_return"] = 1e200
    result = stats.analyze("posttraining", panel, predictions, calendar, "development_validation")
    rows = result["weekly_metrics"].query("specification == 'E-PG'")
    assert rows.rank_ic.eq(1.).all()
    assert rows.mse.isna().all() and rows.mse_status.eq("metric_overflow").all()
    assert rows.mae.eq(1e200).all() and rows.mae_status.eq("ok").all()
    assert method(result, "E-PG")["mean_weekly_mae"] == 1e200
