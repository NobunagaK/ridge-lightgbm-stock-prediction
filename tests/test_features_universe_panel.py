"""Offline hand calculations and temporal invariants for the formal panel."""

from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from stockrank.audit import normalize_history
from stockrank.calendar import trading_schedule
from stockrank.cli import main
from stockrank.config import load_config
from stockrank.data import _json, prepare_data, sha256_file
from stockrank.features import FEATURES, FEATURE_GROUPS, daily_features
from stockrank.panel import weekly_panel, build_panel, verify_panel
from stockrank.universe import select_universe, freeze_universe


def raw_history(sessions, close=None, volume=None):
    close = np.asarray(close if close is not None else np.arange(len(sessions)) + 100., dtype=float)
    volume = np.asarray(volume if volume is not None else np.full(len(sessions), 1000.), dtype=float)
    return pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1,
                         "Close": close, "Adj Close": close * 0.9, "Volume": volume,
                         "Dividends": 0., "Stock Splits": 0.}, index=sessions)


def candidates(tickers):
    return pd.DataFrame({"ticker": tickers, "issuer_id": tickers,
                         "security_name": tickers, "security_type": "common_stock"})


def test_feature_formulas_and_shared_warmup():
    sessions = trading_schedule("2015-01-01", "2015-06-01").index
    close = np.arange(len(sessions), dtype=float) + 100
    volume = np.arange(len(sessions), dtype=float) + 1000
    frame = normalize_history(raw_history(sessions, close, volume))
    result = daily_features(frame, sessions)
    row, c, v = result.iloc[60], close[:61] * .9, volume[:61]
    for h in (1, 5, 20, 60):
        assert row[f"ret_{h}"] == pytest.approx(c[-1] / c[-h-1] - 1)
    for h in (5, 20, 60):
        assert row[f"ma_gap_{h}"] == pytest.approx(c[-1] / c[-h:].mean() - 1)
        assert row[f"vol_{h}"] == pytest.approx(np.std((c[1:] / c[:-1] - 1)[-h:], ddof=1))
        assert row[f"rel_volume_{h}"] == pytest.approx(v[-1] / v[-h:].mean() - 1)
    assert row["price_position_20"] == pytest.approx(1)
    assert row["volume_trend_5_20"] == pytest.approx(v[-5:].mean() / v[-20:].mean() - 1)
    assert not result.iloc[:60]["eligible"].any()
    assert result.iloc[60:]["eligible"].all()
    assert [len(v) for v in FEATURE_GROUPS.values()] == [4, 11, 15]


def test_constant_price_and_zero_volume_are_explicit():
    sessions = trading_schedule("2015-01-01", "2015-06-01").index
    frame = normalize_history(raw_history(sessions, np.full(len(sessions), 100)))
    result = daily_features(frame, sessions)
    assert result.iloc[-1]["price_position_20"] == .5
    assert result.iloc[-1]["vol_60"] == 0
    frame["volume"] = 0
    result = daily_features(frame, sessions)
    assert not result["eligible"].any()
    assert result.iloc[-1]["eligibility_reason"] == "nonfinite_features_or_zero_mean_volume"


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "negative_volume", "bad_adjustment"])
def test_invalid_session_cannot_compress_the_61_session_window(corruption):
    sessions = trading_schedule("2015-01-01", "2015-10-01").index
    frame = normalize_history(raw_history(sessions))
    broken = sessions[70]
    if corruption == "missing":
        frame = frame.drop(broken)
    elif corruption == "duplicate":
        frame = pd.concat([frame, frame.loc[[broken]]]).sort_index()
    elif corruption == "negative_volume":
        frame.loc[broken, "volume"] = -1
    else:
        frame.loc[broken, "open_adj"] *= .5
    result = daily_features(frame, sessions)
    assert result.iloc[69]["eligible"]
    assert not result.iloc[70:131]["eligible"].any()
    assert result.iloc[131]["eligible"]


def test_future_quotes_never_change_earlier_features_or_eligibility():
    sessions = trading_schedule("2015-01-01", "2017-01-01").index
    frame = normalize_history(raw_history(sessions))
    changed = frame.copy()
    changed.loc[sessions[180]:, list(frame.columns)] = np.nan
    pd.testing.assert_frame_equal(daily_features(frame, sessions).iloc[:180],
                                  daily_features(changed, sessions).iloc[:180])
    pd.testing.assert_frame_equal(daily_features(frame, sessions),
                                  daily_features(frame.sample(frac=1, random_state=3), sessions))


def test_selection_uses_2015_raw_close_and_deduplicates_issuers():
    sessions = trading_schedule("2015-01-01", "2017-01-01").index
    data = {}
    for ticker, volume in [("A", 100), ("B", 200), ("C", 200), ("D", 10000), ("E", 500)]:
        data[ticker] = normalize_history(raw_history(sessions, volume=np.full(len(sessions), volume)))
    table = candidates(list(data))
    table.loc[table.ticker.isin(["A", "B"]), "issuer_id"] = "AB"
    table.loc[table.ticker.eq("D"), "security_type"] = "ETF"
    data["E"] = data["E"].iloc[100:]
    selected, audit = select_universe(table, data, size=2)
    assert list(selected.ticker) == ["B", "C"]
    assert audit.set_index("ticker").loc["A", "reason"] == "lower_liquidity_share_class"
    assert "fewer_than_200" in audit.set_index("ticker").loc["E", "reason"]
    expected = (data["B"].loc["2015", "close"] * 200).median()
    assert selected.iloc[0].median_dollar_volume_2015 == expected
    for frame in data.values():
        frame.loc[frame.index.year == 2016, :] = np.nan
    pd.testing.assert_frame_equal(selected, select_universe(table, data, size=2)[0])
    del data["C"]
    with pytest.raises(ValueError, match="Unresolved missing"):
        select_universe(table, data, size=2)


def test_panel_holiday_missing_outcomes_and_threshold_are_independent():
    sessions = trading_schedule("2019-01-01", "2021-01-01").index
    normal = normalize_history(raw_history(sessions))
    missing = normal.drop(pd.Timestamp("2020-09-08"))
    data = {"A": normal, "B": missing}
    panel, weeks = weekly_panel(data, "2019-01-01", "2021-01-01", min_stocks=2)
    rows = panel.loc[panel.signal_session.eq(pd.Timestamp("2020-09-04"))].set_index("ticker")
    assert rows["eligible"].all() and rows["ranking_eligible"].all()
    assert rows.loc["A", "entry_session"] == pd.Timestamp("2020-09-08")
    expected = normal.loc["2020-09-14", "open_adj"] / normal.loc["2020-09-08", "open_adj"] - 1
    assert rows.loc["A", "label"] == pytest.approx(expected)
    assert rows.loc["B", "label_reason"] == "missing_or_invalid_entry_open"
    assert pd.isna(rows.loc["B", "label_available_time"])
    assert not rows.loc["B", "supervised_eligible"]
    prior = panel.loc[panel.signal_session.eq(pd.Timestamp("2020-08-28"))].set_index("ticker")
    assert prior.loc["B", "label_reason"] == "missing_or_invalid_exit_open"
    later = weeks.loc[weeks.signal_session.eq(pd.Timestamp("2020-09-11"))].iloc[0]
    assert later.eligible_count == 1 and not later.ranking_eligible
    pd.testing.assert_series_equal(rows.loc["A", list(FEATURES)], rows.loc["B", list(FEATURES)], check_names=False)


@pytest.mark.parametrize("field,value,available", [
    ("open_adj", 1., False), ("close_adj", 1., True),
    ("high", np.nan, True), ("volume", -1., True),
])
def test_label_adjustment_check_never_uses_future_signal_or_closing_mask(field, value, available):
    sessions = trading_schedule("2019-01-01", "2021-01-01").index
    frame = normalize_history(raw_history(sessions))
    original, _ = weekly_panel({"A": frame}, "2019-01-01", "2021-01-01", min_stocks=1)
    frame.loc[pd.Timestamp("2020-09-08"), field] = value
    changed, _ = weekly_panel({"A": frame}, "2019-01-01", "2021-01-01", min_stocks=1)
    signal = changed.signal_session.eq(pd.Timestamp("2020-09-04"))
    row = changed.loc[signal].iloc[0]
    assert row.eligible and row.ranking_eligible
    assert row.label_available == available
    pd.testing.assert_frame_equal(changed.loc[signal, list(FEATURES)], original.loc[signal, list(FEATURES)])
    if available:
        assert row.label == original.loc[signal].iloc[0].label
    else:
        assert row.label_reason == "missing_or_invalid_entry_open"


def test_panel_year_boundary_and_no_cross_stock_rolling():
    sessions = trading_schedule("2015-01-01", "2024-01-01").index
    flat = normalize_history(raw_history(sessions, np.full(len(sessions), 100)))
    rising = normalize_history(raw_history(sessions))
    panel, _ = weekly_panel({"A": flat, "B": rising})
    assert panel.entry_session.min() == pd.Timestamp("2016-01-04")
    assert panel.signal_session.min() == pd.Timestamp("2015-12-31")
    assert panel.entry_session.max() < pd.Timestamp("2024-01-01")
    final = panel.loc[panel.signal_session.eq(pd.Timestamp("2023-12-22"))]
    assert final.exit_session.eq(pd.Timestamp("2024-01-02")).all()
    assert final.label_reason.eq("exit_outside_development").all()
    assert final.label.isna().all() and final.eligible.all()
    assert panel.loc[panel.ticker.eq("A"), "ret_60"].eq(0).all()
    assert panel.loc[panel.ticker.eq("B"), "ret_60"].gt(0).all()


def test_frozen_universe_and_panel_roundtrip(tmp_path):
    tickers = ["X" + chr(65 + i // 26) + chr(65 + i % 26) for i in range(50)]
    table = candidates(tickers)
    cp = tmp_path / "candidates.csv"
    table.to_csv(cp, index=False)
    source = tmp_path / "source.json"
    _json(source, {"candidates_sha256": sha256_file(cp), "limitations": ["synthetic test"]})
    conf = tmp_path / "select.yaml"
    conf.write_text("""purpose: universe_selection
data:
  tickers_file: candidates.csv
  start: '2015-01-01'
  end: '2016-01-01'
  calendar: XNYS
  timeout_seconds: 10
storage:
  data_dir: data
audit:
  extreme_return_threshold: 0.5
""")
    def fetch(ticker, config, directory):
        _json(directory / "chart-000.json", {"chart": {"result": [{"meta": {
            "instrumentType": "EQUITY", "currency": "USD", "firstTradeDate": 0}}]}})
        return raw_history(trading_schedule(config.start, config.end).index)
    config = load_config(conf)
    snapshot = prepare_data(config, fetcher=fetch)
    manifest_path = snapshot / "manifest.json"
    original_manifest = json.loads(manifest_path.read_text())
    broken_manifest = json.loads(manifest_path.read_text())
    broken_manifest["tickers"][tickers[0]]["error"] = "transport timeout"
    manifest_path.chmod(0o644)
    _json(manifest_path, broken_manifest)
    with pytest.raises(ValueError, match="Unresolved download"):
        freeze_universe(snapshot, cp, source, tmp_path)
    _json(manifest_path, original_manifest)
    manifest_path.chmod(0o444)
    frozen = freeze_universe(snapshot, cp, source, tmp_path)
    with pytest.raises(ValueError, match="already exist"):
        freeze_universe(snapshot, cp, source, tmp_path)
    conf.write_text(conf.read_text().replace("universe_selection", "development")
                    .replace("candidates.csv", "universe.csv").replace("2016-01-01", "2024-01-01"))
    dev = prepare_data(load_config(conf), fetcher=fetch)
    panel = build_panel(dev, frozen, tmp_path / "universe_metadata.json", tmp_path / "panels")
    manifest = verify_panel(panel)
    assert manifest["audit"]["stocks"] == 50
    assert manifest["audit"]["weeks_below_40"] == 0
    assert manifest["audit"]["missing_label_reasons"] == {"exit_outside_development": 50}
    assert main(["verify-panel", "--panel", str(panel)]) == 0
    target = panel / "panel.csv"
    target.chmod(0o644)
    with target.open("a") as stream:
        stream.write("tamper")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_panel(panel)


def test_reuse_is_offline_and_requires_identical_request(config, history, tmp_path):
    original = prepare_data(config, fetcher=lambda *args: history.copy())
    reused = prepare_data(config, reuse=original, fetcher=lambda *args: pytest.fail("unexpected network"))
    assert original != reused
    with pytest.raises(ValueError, match="identical"):
        prepare_data(replace(config, timeout_seconds=1), reuse=original)


def test_invalid_formal_acquisition_configs(config_path):
    document = config_path.read_text().replace("purpose: feasibility", "purpose: universe_selection")
    config_path.write_text(document)
    with pytest.raises(ValueError, match="2015 calendar year"):
        load_config(config_path)


def test_partial_retry_only_refetches_failures(config, history):
    def first(ticker, *_):
        if ticker == "MSFT":
            raise RuntimeError("temporary connection error")
        return history.copy()
    original = prepare_data(config, fetcher=first)
    calls = []
    def retry(ticker, *_):
        calls.append(ticker)
        return history.copy()
    reused = prepare_data(config, reuse=original, fetcher=retry)
    assert calls == ["MSFT"]
    assert json.loads((reused / "manifest.json").read_text())["status"] == "checks_passed"
    assert json.loads((original / "manifest.json").read_text())["status"] == "download_or_audit_failed"


def test_missing_future_volume_does_not_erase_an_observed_label():
    sessions = trading_schedule("2019-01-01", "2021-01-01").index
    frame = normalize_history(raw_history(sessions))
    original, _ = weekly_panel({"A": frame}, "2019-01-01", "2021-01-01")
    frame.loc["2020-09-08", "volume"] = np.nan
    changed, _ = weekly_panel({"A": frame}, "2019-01-01", "2021-01-01")
    signal = original.signal_session.eq(pd.Timestamp("2020-09-04"))
    pd.testing.assert_frame_equal(original.loc[signal], changed.loc[signal])
