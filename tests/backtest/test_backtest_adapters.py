"""Price/source/calendar boundaries, isolated from the separately tested fits."""

from dataclasses import replace
import json
import socket

import numpy as np
import pandas as pd
import pytest

from stockrank.backtest import adapters
from stockrank.calendar import trading_schedule, weekly_windows
from stockrank.data import _json, sha256_file
from stockrank.evaluation.adapters import EvaluationInput, _expected_calendar
from stockrank.panel import SOURCE_MANIFEST_NAME


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Adapter checks may not request network access")
    monkeypatch.setattr(socket, "create_connection", forbidden)


@pytest.fixture
def bound_source(tmp_path, monkeypatch):
    """Real hashes/prices; replace only the upstream fit verification boundary."""
    def make(family="mainline", kind="predictions", *, embedded=True, teaching=True):
        base = tmp_path / f"{family}-{kind}"
        snapshot, source = base / "relocated-snapshot", base / "source"
        (snapshot / "derived").mkdir(parents=True)
        prefix = "inputs/folds/" if (family, kind) == ("mainline", "validation") else "inputs/"
        (source / prefix).mkdir(parents=True)
        tickers = [f"SYN{i:03d}" for i in range(50)]
        sessions = trading_schedule("2023-01-01", "2023-02-07").index
        histories = {}
        for number, ticker in enumerate(tickers):
            values = 30 + number + np.arange(len(sessions), dtype=float) / 10
            frame = pd.DataFrame({"open": values, "close": values + .02,
                                  "adj_close": values + .02, "open_adj": values,
                                  "close_adj": values + .02, "high": values + .03,
                                  "low": values - .01, "volume": 1000.},
                                 index=sessions.rename("session"))
            frame.to_csv(snapshot / "derived" / f"{ticker}.csv", float_format="%.17g")
            histories[ticker] = frame
        snapshot_manifest = {
            "schema_version": 1, "purpose": "development", "run_id": "original-run-identity",
            "request": {"start": "2015-01-01", "end": "2024-01-01"},
            "calendar": "XNYS", "status": "checks_passed", "synthetic": True,
            "provider": "SYNTHETIC adapter fixture", "tickers_file_sha256": "a" * 64,
            "tickers": {ticker: {} for ticker in tickers},
        }
        if teaching:
            snapshot_manifest["backtest_teaching_window"] = {
                "entry_start": "2023-01-01", "entry_end_exclusive": "2023-02-07"}
        windows = weekly_windows("2022-12-20", "2023-02-07")
        windows = windows.loc[windows.entry_session.ge("2023-01-01") & windows.exit_session.lt("2023-02-07")]
        frames = []
        for ticker in tickers:
            rows = windows.copy()
            rows["ticker"] = ticker
            rows["row_id"] = ticker + "|" + rows.signal_session.dt.strftime("%Y-%m-%d")
            rows["label"] = [histories[ticker].loc[w.exit_session, "open_adj"]
                             / histories[ticker].loc[w.entry_session, "open_adj"] - 1
                             for w in rows.itertuples()]
            rows["label_available"] = True
            rows["eligible"] = True
            frames.append(rows)
        panel = pd.concat(frames).sort_values(["signal_session", "ticker"]).reset_index(drop=True)
        panel.to_csv(source / prefix / "panel.csv", index=False)
        panel_manifest = {"purpose": "development_panel", "synthetic": True,
                          "source_snapshot": "original-run-identity", "universe_sha256": "a" * 64,
                          "files": {"panel.csv": sha256_file(source / prefix / "panel.csv")}}
        purpose = "in_sample" if kind == "predictions" else "development_validation"
        inputs = EvaluationInput(panel, pd.DataFrame(), _expected_calendar(purpose).copy(),
                                 purpose, "synthetic", {"test_boundary": "upstream verifier stub"})
        state = {"snapshot": snapshot, "source": source, "snapshot_manifest": snapshot_manifest,
                 "panel_manifest": panel_manifest, "inputs": inputs, "family": family, "kind": kind,
                 "prefix": prefix, "embedded": embedded}

        def bind():
            snapshot_manifest["files"] = {
                p.relative_to(snapshot).as_posix(): sha256_file(p)
                for p in snapshot.rglob("*") if p.is_file() and p.name != "manifest.json"}
            _json(snapshot / "manifest.json", snapshot_manifest)
            digest = sha256_file(snapshot / "manifest.json")
            panel_manifest["source_manifest_sha256"] = digest
            if embedded:
                (source / prefix / SOURCE_MANIFEST_NAME).write_bytes((snapshot / "manifest.json").read_bytes())
                panel_manifest["files"][SOURCE_MANIFEST_NAME] = digest
            _json(source / prefix / "source_panel_manifest.json", panel_manifest)
            source_purpose = {("mainline", "predictions"): "development_predictions",
                              ("mainline", "validation"): "development_validation",
                              ("posttraining", "predictions"): "posttraining_predictions",
                              ("posttraining", "validation"): "posttraining_development"}[family, kind]
            _json(source / "manifest.json", {
                "schema_version": 1, "purpose": source_purpose, "status": "completed", "holdout_accessed": False,
                "files": {p.relative_to(source).as_posix(): sha256_file(p)
                          for p in source.rglob("*") if p.is_file() and p != source / "manifest.json"}})
        state["bind"] = bind
        bind()
        monkeypatch.setattr(adapters, "load_evaluation_input", lambda *args: state["inputs"])
        state["load"] = lambda: adapters.load_inputs(family, kind, source, snapshot)
        return state
    return make


@pytest.mark.parametrize("family,kind", [("mainline", "predictions"), ("mainline", "validation"),
                                        ("posttraining", "predictions"), ("posttraining", "validation")])
def test_same_snapshot_and_full_cross_sections_survive_relocation(bound_source, family, kind):
    state = bound_source(family, kind)
    before = {str(p): sha256_file(p) for p in state["snapshot"].rglob("*") if p.is_file()}
    inputs, windows, opens, closes, metadata = state["load"]()
    assert inputs is not state["inputs"] and inputs.panel.equals(state["inputs"].panel)
    assert opens.shape == closes.shape == (24, 50)
    assert opens.index.equals(trading_schedule("2023-01-01", "2023-02-07").index)
    np.testing.assert_allclose(closes - opens, .02, atol=1e-14)
    assert metadata["checked_available_labels"] == len(inputs.panel)
    assert metadata["snapshot_run_id"] != state["snapshot"].name
    assert metadata["coverage_scope"] == "synthetic_declared_window"
    assert metadata["holdout_accessed"] is False
    assert list(windows) == (["in_sample"] if kind == "predictions" else ["V1", "V2", "V3", "V4"])
    segment = "in_sample" if kind == "predictions" else "V4"
    assert windows[segment].signal_session.tolist() == inputs.panel.signal_session.drop_duplicates().tolist()
    assert metadata["segments"][segment]["status"] == "complete"
    if kind == "validation":
        assert all(metadata["segments"][s]["status"] == "outside_declared_teaching_window"
                   and windows[s].empty for s in ("V1", "V2", "V3"))
    json.dumps(metadata, allow_nan=False)
    assert before == {str(p): sha256_file(p) for p in state["snapshot"].rglob("*") if p.is_file()}


def test_legacy_hash_binding_works_without_an_embedded_snapshot_manifest(bound_source):
    state = bound_source(embedded=False)
    state["inputs"] = replace(state["inputs"], origin="unknown")
    inputs, _, _, _, metadata = state["load"]()
    assert inputs.origin == "synthetic"
    assert metadata["snapshot_manifest_sha256"] == state["panel_manifest"]["source_manifest_sha256"]


def test_preflight_reads_only_manifests_before_any_daily_copy_or_verification(bound_source, monkeypatch):
    state = bound_source()
    original = adapters.sha256_file
    def manifest_only(path):
        assert str(path).endswith(".json"), "Preflight read a daily-price payload"
        return original(path)
    monkeypatch.setattr(adapters, "sha256_file", manifest_only)
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: pytest.fail("Preflight read a daily table"))
    monkeypatch.setattr(adapters, "verify_snapshot", lambda *args: pytest.fail("Premature payload verification"))
    monkeypatch.setattr(adapters, "load_evaluation_input", lambda *args: pytest.fail("Premature full source replay"))
    source, snapshot, panel, digest, origin = adapters.preflight_binding(
        "mainline", "predictions", state["source"], state["snapshot"])
    assert source["purpose"] == "development_predictions" and origin == "synthetic"
    assert snapshot["run_id"] == panel["source_snapshot"]
    assert digest == panel["source_manifest_sha256"]


def test_exactly_bound_unknown_origin_stays_unknown_and_keeps_full_domain(bound_source):
    state = bound_source(embedded=False, teaching=False)
    state["snapshot_manifest"].pop("synthetic")
    state["snapshot_manifest"]["provider"] = "unclassified legacy provider"
    state["panel_manifest"].pop("synthetic")
    state["inputs"] = replace(state["inputs"], origin="unknown")
    state["bind"]()
    inputs, _, _, _, metadata = state["load"]()
    assert inputs.origin == metadata["origin"] == "unknown"
    assert metadata["coverage_scope"] == "full_registered_development_domain"
    state["snapshot_manifest"]["backtest_teaching_window"] = {
        "entry_start": "2023-01-01", "entry_end_exclusive": "2023-02-07"}
    state["bind"]()
    with pytest.raises(ValueError, match="synthetic"):
        state["load"]()


@pytest.mark.parametrize("field,value", [("run_id", "different-run"), ("provider", "SYNTHETIC changed bytes")])
def test_same_prices_are_not_enough_when_snapshot_identity_differs(bound_source, field, value):
    state = bound_source()
    manifest = dict(state["snapshot_manifest"], **{field: value})
    _json(state["snapshot"] / "manifest.json", manifest)
    with pytest.raises(ValueError, match="binding"):
        state["load"]()


def test_unbound_teaching_panel_cannot_adopt_a_convenient_price_table(bound_source):
    state = bound_source(embedded=False)
    state["panel_manifest"].pop("source_snapshot")
    state["bind"]()
    with pytest.raises(ValueError, match="binding"):
        state["load"]()


def test_rehashed_different_universe_is_rejected(bound_source):
    state = bound_source()
    state["snapshot_manifest"]["tickers_file_sha256"] = "b" * 64
    state["bind"]()
    with pytest.raises(ValueError, match="frozen universe"):
        state["load"]()


def test_missing_whole_week_remains_in_calendar_but_missing_stock_row_is_rejected(bound_source):
    state = bound_source()
    original = state["inputs"].panel
    missing = original.signal_session.unique()[1]
    state["inputs"] = replace(state["inputs"], panel=original.loc[original.signal_session.ne(missing)].copy())
    _, windows, _, _, metadata = state["load"]()
    assert pd.Timestamp(missing) in set(windows["in_sample"].signal_session)
    assert metadata["segments"]["in_sample"]["missing_prediction_weeks"] == [pd.Timestamp(missing).date().isoformat()]
    state["inputs"] = replace(state["inputs"], panel=original.iloc[1:].copy())
    with pytest.raises(ValueError, match="cross-section"):
        state["load"]()


def test_full_domain_is_not_inferred_from_a_short_prediction_panel(bound_source):
    state = bound_source(kind="validation", teaching=False)
    _, windows, _, _, metadata = state["load"]()
    assert metadata["coverage_scope"] == "full_registered_development_domain"
    assert metadata["entry_start"] == "2020-01-01"
    assert all(len(frame) >= 50 for frame in windows.values())
    assert metadata["segments"]["V1"]["status"] == "missing_prediction_weeks"
    for segment, frame in windows.items():
        year = metadata["segments"][segment]["entry_year"]
        assert frame.entry_session.dt.year.eq(year).all() and frame.exit_session.dt.year.eq(year).all()
        assert metadata["segments"][segment]["excluded_boundary_weeks"]


@pytest.mark.parametrize("declaration", [False, {}, {"entry_start": "2023-01-01"},
                                        {"entry_start": "2023-01-01", "entry_end_exclusive": "2024-01-02"}])
def test_invalid_or_holdout_teaching_window_is_rejected(bound_source, declaration):
    state = bound_source()
    state["snapshot_manifest"]["backtest_teaching_window"] = declaration
    state["bind"]()
    with pytest.raises(ValueError, match="[Tt]eaching"):
        state["load"]()


def test_market_data_cannot_use_a_short_teaching_window(bound_source):
    state = bound_source()
    state["snapshot_manifest"].update(provider="Yahoo Finance via yfinance", synthetic=False)
    state["panel_manifest"]["synthetic"] = False
    state["inputs"] = replace(state["inputs"], origin="market")
    state["bind"]()
    with pytest.raises(ValueError, match="teaching window"):
        state["load"]()


def test_holdout_request_is_rejected_before_any_daily_table_read(bound_source, monkeypatch):
    state = bound_source()
    state["snapshot_manifest"]["request"]["end"] = "2026-01-01"
    state["bind"]()
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: pytest.fail("Opened price data"))
    with pytest.raises(ValueError, match="development-only"):
        state["load"]()


@pytest.mark.parametrize("session", ["2024-01-02", "2023-01-07", "2023-01-03T09:00:00Z"])
def test_out_of_domain_daily_sessions_are_rejected_before_price_parse(bound_source, monkeypatch, session):
    state = bound_source()
    path = state["snapshot"] / "derived/SYN000.csv"
    with path.open("a") as stream:
        stream.write(f"{session},999,999\n")
    state["bind"]()
    original = pd.read_csv
    def dates_only(*args, **kwargs):
        assert kwargs.get("usecols") == ["session"], "Numeric prices read before the session guard"
        return original(*args, **kwargs)
    monkeypatch.setattr(pd, "read_csv", dates_only)
    with pytest.raises(ValueError, match="sessions"):
        state["load"]()


def test_snapshot_symlink_and_outside_inventory_path_are_rejected(bound_source, tmp_path):
    state = bound_source()
    path = state["snapshot"] / "derived/SYN000.csv"
    external = tmp_path / "external.csv"
    external.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(external)
    with pytest.raises(ValueError, match="regular files"):
        state["load"]()
    path.unlink()
    path.write_bytes(external.read_bytes())
    manifest = dict(state["snapshot_manifest"])
    manifest["files"] = {**manifest["files"], "../external.csv": sha256_file(external)}
    _json(state["snapshot"] / "manifest.json", manifest)
    with pytest.raises(ValueError, match="inventory"):
        state["load"]()


def test_hash_tampering_and_available_label_mismatch_are_both_detected(bound_source):
    state = bound_source()
    path = state["snapshot"] / "derived/SYN000.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "open_adj"] += 5
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="SHA-256"):
        state["load"]()
    state["bind"]()
    with pytest.raises(ValueError, match="labels disagree"):
        state["load"]()


def test_missing_quotes_stay_nan_and_masked_labels_are_not_filled(bound_source):
    state = bound_source()
    path = state["snapshot"] / "derived/SYN000.csv"
    frame = pd.read_csv(path)
    entry = state["inputs"].panel.entry_session.min()
    frame.loc[frame.session.eq(entry.date().isoformat()), "open_adj"] = np.nan
    frame.loc[1, "close_adj"] = 0
    frame.to_csv(path, index=False)
    panel = state["inputs"].panel.copy()
    row = panel.ticker.eq("SYN000") & panel.entry_session.eq(entry)
    panel.loc[row, "label_available"] = False
    panel.loc[row, "label"] = np.nan
    state["inputs"] = replace(state["inputs"], panel=panel)
    state["bind"]()
    inputs, _, opens, closes, metadata = state["load"]()
    assert np.isnan(opens.loc[entry, "SYN000"]) and np.isnan(closes.iloc[1, 0])
    assert inputs.panel.loc[row, "label"].isna().all()
    assert metadata["price_status"]["SYN000"]["missing_or_invalid_open_sessions"] == 1
    assert metadata["checked_available_labels"] == len(panel) - 1
    # A missing close is a valuation problem, not evidence that this session's
    # separately retained opening execution quote was unavailable.
    assert np.isfinite(opens.iloc[1, 0])


def test_ambiguous_duplicate_quote_is_unavailable_not_arbitrarily_selected(bound_source):
    state = bound_source()
    path = state["snapshot"] / "derived/SYN000.csv"
    frame = pd.read_csv(path)
    frame = pd.concat([frame, frame.iloc[[1]]], ignore_index=True)
    frame.to_csv(path, index=False)
    state["bind"]()
    _, _, opens, closes, metadata = state["load"]()
    assert np.isnan(opens.iloc[1, 0]) and np.isnan(closes.iloc[1, 0])
    assert metadata["price_status"]["SYN000"]["ambiguous_duplicate_rows"] == 2


@pytest.mark.parametrize("damage,expected_reason", [
    ("normal", None), ("new_open", None),
    ("held_open", "missing_held_open"), ("held_close", "missing_held_close"),
    ("unused_open", None), ("unrelated_fields", None),
])
def test_bound_adjustment_inconsistency_reaches_normal_accounting(bound_source, damage, expected_reason):
    from stockrank.backtest.accounting import simulate_account

    state = bound_source()
    panel = state["inputs"].panel.copy()
    first, second = sorted(panel.entry_session.unique())[:2]
    path = state["snapshot"] / "derived/SYN000.csv"
    frame = pd.read_csv(path)
    date = second if damage == "held_open" else first
    if damage == "unused_open":
        date = pd.Timestamp(frame.session.iloc[1])  # No trade takes place here.
    affected = frame.session.eq(pd.Timestamp(date).date().isoformat())
    if damage in {"new_open", "held_open", "unused_open"}:
        frame.loc[affected, "open_adj"] *= 2  # Still finite and positive, but inconsistent.
        missing = panel.ticker.eq("SYN000") & (panel.entry_session.eq(date) | panel.exit_session.eq(date))
        panel.loc[missing, "label"] = np.nan
        panel.loc[missing, "label_available"] = False
    elif damage == "held_close":
        frame.loc[affected, "close_adj"] *= 2
    elif damage == "unrelated_fields":
        frame.loc[affected, ["high", "low", "volume"]] = [np.nan, -1., -1.]
    frame.to_csv(path, index=False, float_format="%.17g")
    state["inputs"] = replace(state["inputs"], panel=panel)
    state["bind"]()
    inputs, windows, opens, closes, _ = state["load"]()
    signals = inputs.panel[["signal_session", "ticker", "eligible"]].copy()
    signals["score_norm"] = -signals.ticker.str.removeprefix("SYN").astype(float)
    result = simulate_account(windows["in_sample"], signals, opens, closes,
                              specification="R3", seed=None, cost_bps=10)
    assert inputs.panel.eligible.all()  # A future execution failure cannot alter the signal.
    if expected_reason is None:
        assert result["summary"]["status"] == "completed"
    else:
        assert result["summary"]["status"] == "invalid"
        assert result["summary"]["reason"] == expected_reason
        assert result["summary"]["final_nav"] is None
    if damage in {"new_open", "held_open", "unused_open"}:
        assert np.isnan(opens.loc[date, "SYN000"])
        assert np.isfinite(closes.loc[date, "SYN000"])
    elif damage == "held_close":
        assert np.isfinite(opens.loc[date, "SYN000"])
        assert np.isnan(closes.loc[date, "SYN000"])
        assert result["trades"].session.eq(date).any()  # Valid opening fills are retained.
    if damage == "new_open":
        first_rebalance = result["rebalances"].iloc[0]
        assert first_rebalance.executed_count == 9
        assert first_rebalance.cash_after / first_rebalance.post_nav == pytest.approx(.1)
