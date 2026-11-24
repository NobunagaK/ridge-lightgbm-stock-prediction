"""Independent vintage examples: scaling, local revisions, actions and missing evidence."""

import numpy as np
import pandas as pd
import pytest

from stockrank.calendar import trading_schedule
from stockrank.reproduction.overlap import audit_ticker_overlap


@pytest.fixture
def example():
    sessions = trading_schedule("2023-01-01", "2023-02-01").index
    close = 100. + np.arange(len(sessions), dtype=float)
    frame = pd.DataFrame({"open": close - .1, "high": close + 1., "low": close - 1.,
        "close": close, "adj_close": close, "open_adj": close - .1, "close_adj": close,
        "adjustment_factor": 1., "volume": 1_000_000., "dividends": 0., "stock_splits": 0.}, index=sessions)
    return frame, sessions


def test_constant_adjustment_scale_preserves_returns(example):
    old, sessions = example
    new = old.copy()
    new[["adj_close", "open_adj", "close_adj", "adjustment_factor"]] *= .75
    result = audit_ticker_overlap("EXAMPLE", old, new, sessions)
    assert result["classification"] == "stable_adjusted_price_scale_change"
    assert result["adjusted_price_scale"]["median_new_over_old"] == pytest.approx(.75)
    assert result["adjusted_price_scale"]["stable_on_complete_overlap"] is True
    assert result["adjusted_daily_returns"]["changed_pairs_over_tolerance"] == 0
    assert result["corporate_actions"]["evidence_status"] == "available"


def test_local_price_revision_changes_two_adjacent_returns(example):
    old, sessions = example
    new = old.copy()
    new.loc[sessions[5], ["adj_close", "open_adj", "close_adj", "adjustment_factor"]] *= 1.02
    result = audit_ticker_overlap("EXAMPLE", old, new, sessions)
    assert result["classification"] == "local_or_nonuniform_history_revision"
    assert result["adjusted_daily_returns"]["changed_pairs_over_tolerance"] == 2
    assert result["adjusted_daily_returns"]["changed_sessions"] == [s.date().isoformat() for s in sessions[5:7]]
    assert result["adjusted_price_scale"]["stable_on_complete_overlap"] is False


@pytest.mark.parametrize("field,value", [("dividends", .5), ("stock_splits", 4.)])
def test_action_revision_is_retained_without_claiming_a_price_cause(example, field, value):
    old, sessions = example
    new = old.copy()
    new.loc[sessions[3], field] = value
    result = audit_ticker_overlap("EXAMPLE", old, new, sessions)
    assert result["classification"] == "corporate_action_revision"
    action = result["corporate_actions"][field]
    assert action["changed_count"] == 1
    assert action["new_observed_events"] == [{"session": sessions[3].date().isoformat(), "value": value}]
    assert action["no_action_change_established"] is False
    assert result["adjusted_daily_returns"]["changed_pairs_over_tolerance"] == 0


@pytest.mark.parametrize("absent", ["columns", "values"])
def test_absent_action_evidence_remains_unknown(example, absent):
    old, sessions = example
    new = old.copy()
    if absent == "columns":
        new = new.drop(columns=["dividends", "stock_splits"])
    else:
        new[["dividends", "stock_splits"]] = np.nan
    result = audit_ticker_overlap("EXAMPLE", old, new, sessions)
    assert result["classification"] == "unknown_action_evidence"
    assert result["corporate_actions"]["evidence_status"] == "unknown_or_partial"
    assert result["corporate_actions"]["dividends"]["no_action_change_established"] is None
    assert result["corporate_actions"]["dividends"]["new_known_sessions"] == 0


@pytest.mark.parametrize("kind", ["missing", "duplicate"])
def test_missing_or_duplicate_sessions_do_not_compress_daily_returns(example, kind):
    old, sessions = example
    new = old.drop(index=sessions[5]) if kind == "missing" else pd.concat([old, old.loc[[sessions[5]]]])
    result = audit_ticker_overlap("EXAMPLE", old, new, sessions)
    assert result["classification"] == "incomplete_or_ambiguous_overlap"
    assert result["adjusted_daily_returns"]["compared_pairs"] == len(sessions) - 3
    assert result["adjusted_daily_returns"]["stable_on_all_expected_pairs"] is None
    assert result["adjusted_daily_returns"]["availability_changed_sessions"] == [s.date().isoformat() for s in sessions[5:7]]


def test_volume_revision_does_not_masquerade_as_price_base_change(example):
    old, sessions = example
    new = old.copy()
    new.loc[sessions[4], "volume"] += 100
    result = audit_ticker_overlap("EXAMPLE", old, new, sessions)
    assert result["classification"] == "local_or_nonuniform_history_revision"
    assert result["other_quote_changed_counts"]["volume"] == 1
    assert "volume_revision" in result["findings"]


def test_missing_open_is_incomplete_even_when_closing_returns_are_unchanged(example):
    old, sessions = example
    new = old.copy()
    new.loc[sessions[2], "open_adj"] = np.nan
    result = audit_ticker_overlap("EXAMPLE", old, new, sessions)
    assert result["classification"] == "incomplete_or_ambiguous_overlap"
    assert result["coverage"]["new"]["invalid_or_missing_field_sessions"]["open_adj"] == [sessions[2].date().isoformat()]


def test_numerical_tolerance_and_unchanged_evidence(example):
    old, sessions = example
    new = old.copy()
    new.loc[sessions[3], ["open_adj", "close_adj"]] *= 1 + 1e-14
    result = audit_ticker_overlap("EXAMPLE", old, new, sessions)
    assert result["classification"] == "unchanged_within_tolerance"
    assert result["adjusted_daily_returns"]["max_absolute_difference"] > 0
    assert result["adjusted_daily_returns"]["changed_pairs_over_tolerance"] == 0
