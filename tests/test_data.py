import json

import numpy as np
import pandas as pd
import pytest

from stockrank.audit import audit_history, normalize_history
from stockrank.cli import main
from stockrank.config import load_config
from stockrank.data import prepare_data, verify_snapshot


def test_adjustment_once_preserves_raw_and_volume(history, config):
    original = history.copy(deep=True)
    frame = normalize_history(history)
    assert frame["open_adj"].tolist() == [50., 50., 51.]
    assert frame["volume"].tolist() == [100., 400., 420.]
    pd.testing.assert_frame_equal(history, original)
    audit = audit_history(frame, config)
    assert audit["status"] == "checks_passed"
    event = audit["corporate_actions"][0]
    assert event["split_ratio"] == 4
    assert event["adjusted_close_return"] == 0


def test_complete_synthetic_reuse_preserves_origin_and_never_downloads(history, config, monkeypatch):
    from notebooks.support import _mark_synthetic
    from stockrank import data
    source = prepare_data(config, fetcher=lambda *args: history.copy())
    _mark_synthetic(source, {"version": 1, "fixture": "offline source identity regression"})
    original = (source / "manifest.json").read_bytes()
    monkeypatch.setattr(data, "download_history", lambda *a: pytest.fail("Synthetic reuse downloaded real quotes"))
    reused = prepare_data(config, reuse=source)
    manifest = verify_snapshot(reused)
    assert manifest["synthetic"] is True and manifest["provider"].startswith("SYNTHETIC")
    assert manifest["generator"]["version"] == 1
    assert all(item["provider_metadata"]["synthetic"] for item in manifest["tickers"].values())
    assert (reused / "audit.md").read_text().startswith("# SYNTHETIC input audit")
    assert "no market data were downloaded" in (reused / "audit.md").read_text()
    assert (source / "manifest.json").read_bytes() == original


def test_partial_synthetic_reuse_is_rejected_before_creating_or_fetching(history, config, monkeypatch):
    from stockrank import data
    def fetch(ticker, *args):
        if ticker == "MSFT":
            raise RuntimeError("synthetic missing fixture")
        return history.copy()
    source = prepare_data(config, fetcher=fetch)
    manifest = verify_snapshot(source)
    # Construct an old partial synthetic fixture; never relabel production inputs.
    manifest.update(synthetic=True, provider="SYNTHETIC unit-test generator")
    path = source / "manifest.json"
    path.chmod(0o644)
    path.write_text(json.dumps(manifest))
    before = set(source.parent.iterdir())
    monkeypatch.setattr(data, "download_history", lambda *a: pytest.fail("Mixed synthetic and real downloads"))
    with pytest.raises(ValueError, match="partial synthetic"):
        prepare_data(config, reuse=source)
    assert set(source.parent.iterdir()) == before


def test_custom_fetcher_is_unknown_until_explicitly_marked_synthetic(history, config, monkeypatch):
    from stockrank import data
    from stockrank.panel import snapshot_provenance
    source = prepare_data(config, fetcher=lambda *args: history.copy())
    manifest = snapshot_provenance(source)
    assert manifest["acquisition_backend"] == "custom"
    assert manifest["data_origin"]["kind"] == "unknown" and "synthetic" not in manifest
    monkeypatch.setattr(data, "download_history", lambda *a: pytest.fail("Complete reuse must not fetch"))
    reused = prepare_data(config, reuse=source)
    assert snapshot_provenance(reused)["data_origin"]["kind"] == "unknown"
    assert verify_snapshot(reused)["acquisition_backend"] == "custom"


def test_default_downloader_keeps_market_classification(history, config, monkeypatch):
    from stockrank import data
    from stockrank.panel import snapshot_provenance
    # Mock the registered downloader, not the custom-fetcher extension point.
    monkeypatch.setattr(data, "download_history", lambda *args: history.copy())
    source = prepare_data(config)
    manifest = snapshot_provenance(source)
    assert manifest["acquisition_backend"] == "yfinance"
    assert manifest["data_origin"]["kind"] == "market" and manifest["synthetic"] is False


def test_already_split_adjusted_prices_are_not_adjusted_again(history):
    history.loc[history.index[0], ["Open", "High", "Low", "Close"]] /= 4
    frame = normalize_history(history)
    assert frame["open_adj"].tolist() == [50., 50., 51.]
    assert frame["adjustment_factor"].tolist() == [1., 1., 1.]


def test_dividend_factor_does_not_change_volume(history):
    history["Adj Close"] = history["Close"] * 0.98
    history.loc[history.index[1], "Dividends"] = 0.5
    frame = normalize_history(history)
    np.testing.assert_allclose(frame["open_adj"], history["Open"] * 0.98)
    np.testing.assert_array_equal(frame["volume"], history["Volume"])


def test_missing_action_fields_are_not_invented(history):
    with pytest.raises(ValueError, match="Stock Splits"):
        normalize_history(history.drop(columns="Stock Splits"))


def test_missing_session_is_not_filled(history, config):
    frame = normalize_history(history.drop(index=history.index[1]))
    audit = audit_history(frame, config)
    assert len(frame) == 2
    assert audit["missing_session_dates"] == ["2020-08-31"]
    assert audit["status"] == "review_required"


def test_bad_quotes_and_duplicate_dates_are_reported(history, config):
    history.loc[history.index[0], "Volume"] = -1
    history.loc[history.index[1], "Low"] = 55
    history.loc[history.index[2], "Adj Close"] = np.inf
    history = pd.concat([history, history.iloc[[0]]])
    audit = audit_history(normalize_history(history), config)
    assert audit["counts"]["duplicate_rows"] == 2
    assert audit["counts"]["negative_or_nonfinite_volume_rows"] == 2
    assert audit["counts"]["ohlc_order_error_rows"] == 1
    assert audit["nonfinite_values"]["adj_close"] == 1
    assert audit["valid_quote_rows"] == 0


def test_weekend_and_extreme_move_are_flagged(history, config):
    history.loc[pd.Timestamp("2020-08-29")] = history.iloc[0]
    history.loc[pd.Timestamp("2020-09-01"), ["Open", "High", "Low", "Close", "Adj Close"]] = 200
    audit = audit_history(normalize_history(history), config)
    assert audit["counts"]["off_calendar_or_out_of_range_rows"] == 1
    assert audit["counts"]["extreme_adjusted_return_rows"] == 1


@pytest.mark.parametrize("old,new,match", [
    ('"2020-09-02"', '"2025-01-01"', "holdout"),
    ("[AAPL, MSFT, TSLA]", "[AAPL, AAPL]", "Duplicate"),
    ("[AAPL, MSFT, TSLA]", "[../secret]", "tickers"),
    ("timeout_seconds: 10", "timeout_seconds: 0", "timeout"),
    ("calendar: XNYS", "calendar: UNKNOWN", "calendar"),
    ('"2020-09-02"', '"2020-08-01"', "start"),
])
def test_invalid_config_is_rejected(config_path, old, new, match):
    config_path.write_text(config_path.read_text().replace(old, new))
    with pytest.raises(ValueError, match=match):
        load_config(config_path)


def test_storage_is_relative_to_config_not_cwd(config_path, tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert load_config(config_path).data_dir == tmp_path / "data"


def test_malformed_yaml_returns_configuration_error_without_downloading(config_path, capsys, monkeypatch):
    config_path.write_text("purpose: feasibility\ndata: [\n")

    def unexpected_download(*args):
        pytest.fail("Invalid configuration must not start a download")

    monkeypatch.setattr("stockrank.cli.prepare_data", unexpected_download)
    assert main(["prepare-data", "--config", str(config_path)]) == 1
    error = capsys.readouterr().err
    assert "Invalid YAML configuration" in error
    assert "Traceback" not in error


def test_snapshot_round_trip_read_only_and_no_overwrite(history, config):
    def fetcher(ticker, settings, raw_dir):
        (raw_dir / "chart-000.json").write_text('{"synthetic":true}')
        assert settings.request_parameters()["repair"] is False
        return history.copy()
    snapshot = prepare_data(config, fetcher=fetcher)
    manifest = verify_snapshot(snapshot)
    assert manifest["status"] == "checks_passed"
    assert manifest["request"]["auto_adjust"] is False
    assert set(manifest["tickers"]) == set(config.tickers)
    assert "raw/AAPL/chart-000.json" in manifest["files"]
    assert not (snapshot / "raw/AAPL/yfinance.csv").stat().st_mode & 0o222
    original = (snapshot / "manifest.json").read_bytes()
    second = prepare_data(config, fetcher=fetcher)
    assert snapshot != second
    assert (snapshot / "manifest.json").read_bytes() == original
    assert main(["verify-data", "--snapshot", str(snapshot)]) == 0


def test_corruption_is_detected(history, config):
    snapshot = prepare_data(config, fetcher=lambda *_: history)
    raw = snapshot / "raw/AAPL/yfinance.csv"
    raw.chmod(0o644)
    raw.write_text("changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_snapshot(snapshot)
    assert main(["verify-data", "--snapshot", str(snapshot)]) == 1


def test_partial_failure_preserves_success_and_returns_failure(history, config):
    def fetcher(ticker, *_):
        if ticker == "MSFT":
            raise RuntimeError("Provider unavailable")
        return history
    snapshot = prepare_data(config, fetcher=fetcher)
    manifest = verify_snapshot(snapshot)
    assert manifest["status"] == "download_or_audit_failed"
    assert manifest["tickers"]["AAPL"]["audit"]["rows"] == 3
    assert "Provider unavailable" in manifest["tickers"]["MSFT"]["error"]
    assert main(["verify-data", "--snapshot", str(snapshot)]) == 2


def test_empty_response_is_failure(config):
    snapshot = prepare_data(config, fetcher=lambda *_: pd.DataFrame())
    manifest = verify_snapshot(snapshot)
    assert manifest["status"] == "download_or_audit_failed"
    assert all("no daily rows" in t["error"] for t in manifest["tickers"].values())
