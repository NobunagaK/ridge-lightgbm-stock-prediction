"""Offline boundary/journal tests; frozen-contract unit seams never fit models."""

from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

from notebooks.lessons.stage6_inputs import prepare_backtest_data
from notebooks.lessons.stage7_inputs import create_holdout_snapshot
from stockrank.config import DataConfig
from stockrank.data import prepare_data, sha256_file, verify_snapshot
from stockrank.posttraining.artifacts import read_json, write_json
from stockrank.reproduction import holdout


@pytest.fixture(scope="module")
def prices(tmp_path_factory):
    root = tmp_path_factory.mktemp("holdout-prices")
    created = prepare_backtest_data(root / "development")
    development = Path(created["snapshot_dir"])
    future = create_holdout_snapshot(development, root / "future")
    return development, future


@pytest.fixture
def unit_gate(tmp_path, monkeypatch, prices):
    """Isolate access-state mechanics from expensive native model selection.

    Full freeze/model integration is tested by the real stage-7 factory suite.
    These two JSON files are intentionally NOT valid production bundles.
    """
    development, future = prices
    freeze, binding = tmp_path / "freeze", tmp_path / "binding"
    freeze.mkdir()
    binding.mkdir()
    write_json(freeze / "manifest.json", {"unit_contract_double": True})
    write_json(binding / "manifest.json", {"unit_contract_double": True, "id": str(tmp_path)})
    frozen = {"origin": "synthetic", "holdout_access_status": "unknown"}
    hashes = sha256_file(freeze / "manifest.json"), sha256_file(binding / "manifest.json"), sha256_file(development / "manifest.json")
    def contract(f, b, d=None):
        assert Path(f) == freeze and Path(b) == binding
        if d is not None:
            assert sha256_file(Path(d) / "manifest.json") == hashes[2]
        return frozen, {}, *hashes
    monkeypatch.setattr(holdout, "_contract", contract)
    monkeypatch.setattr("stockrank.reproduction.freeze.require_frozen_runtime", lambda *_: None)
    return freeze, binding, development, future, tmp_path / "outputs", hashes


def test_independent_calendar_and_native_development_guard(prices, monkeypatch):
    calendar, excluded = holdout.test_calendar()
    assert len(calendar) == 104
    assert calendar.groupby(calendar.entry_session.dt.year).size().to_dict() == {2024: 53, 2025: 51}
    assert calendar.iloc[0].signal_session == pd.Timestamp("2023-12-29")
    assert calendar.iloc[-1].exit_session == pd.Timestamp("2025-12-29")
    assert excluded.iloc[0].exit_session == pd.Timestamp("2026-01-05")
    crossyear = calendar.loc[calendar.entry_session.dt.year != calendar.exit_session.dt.year]
    assert len(crossyear) == 1 and crossyear.iloc[0].entry_session == pd.Timestamp("2024-12-30")
    development, _ = prices
    config = DataConfig(development / "config.yaml", ("SYN000",), pd.Timestamp("2015-01-01").date(),
                        pd.Timestamp("2024-01-01").date(), "XNYS", 30., development.parent, .5)
    calls = []
    with pytest.raises(ValueError, match="holdout"):
        prepare_data(replace(config, end=pd.Timestamp("2026-01-01").date()), fetcher=lambda *a: calls.append(a))
    assert calls == []


def test_actual_synthetic_continuation_and_overlap(prices):
    development, future = prices
    prior = verify_snapshot(development)
    source = holdout._snapshot_contract(future, prior, "synthetic")
    assert source["synthetic"] and source["request"]["end"] == "2026-01-01"
    overlap = holdout._overlap(development, future)
    assert overlap["training_inputs_replaced"] is False
    assert len(overlap["fields"]) == 50 * 9
    assert all(row["changed_rows"] == 0 for row in overlap["fields"])
    assert create_holdout_snapshot(development, future) == future


def test_actual_panel_prices_and_causal_boundary(prices):
    _, future = prices
    panel, weekly, calendar, _ = holdout._build_panel(future)
    assert len(panel) == 5200 and len(weekly) == 104
    assert panel.eligible.all() and panel.label_available.all()
    assert set(panel.entry_session.dt.year) == {2024, 2025}
    first = panel.iloc[0]
    history = pd.read_csv(future / "derived" / f"{first.ticker}.csv", index_col=0, parse_dates=True)
    expected = history.loc[first.exit_session, "open_adj"] / history.loc[first.entry_session, "open_adj"] - 1
    assert first.label == pytest.approx(expected, abs=1e-14)
    malformed = panel.copy()
    malformed.loc[0, "feature_time_max"] = first.signal_time + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="Future feature"):
        holdout.validate_holdout_panel(malformed)
    no_label = panel.copy()
    no_label.loc[0, ["label", "label_available_time"]] = [np.nan, pd.NaT]
    no_label.loc[0, ["label_available", "supervised_eligible"]] = False
    checked = holdout.validate_holdout_panel(no_label)
    assert checked.loc[0, "eligible"] and checked.loc[0, "ranking_eligible"]


def test_explicit_selection_before_any_gate_or_io(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("Default invocation touched its frozen source")
    monkeypatch.setattr(holdout, "_contract", forbidden)
    for kwargs in ({}, {"download": "False"}, {"download": True, "snapshot_dir": tmp_path}):
        with pytest.raises(ValueError, match="exactly one"):
            holdout.prepare_holdout(tmp_path, tmp_path, tmp_path, tmp_path, **kwargs)


def test_journal_precedes_price_reads_and_failed_source_is_fixed(unit_gate, monkeypatch):
    freeze, binding, development, future, outputs, hashes = unit_gate
    journal_path = binding.parent / ".holdout-access" / hashes[1] / "journal.json"
    actual = holdout._snapshot_contract
    observed = []
    def inspect(*args):
        journal = read_json(journal_path)
        assert journal["events"][0]["event"] == "access_started"
        assert journal["snapshot_manifest_sha256"] == sha256_file(future / "manifest.json")
        observed.append(True)
        raise ValueError("injected after sensitive read began")
    monkeypatch.setattr(holdout, "_snapshot_contract", inspect)
    with pytest.raises(ValueError, match="injected"):
        holdout.prepare_holdout(freeze, binding, development, outputs, snapshot_dir=future)
    assert observed and read_json(journal_path)["status"] == "failed"
    with pytest.raises(ValueError, match="cannot switch"):
        holdout.prepare_holdout(freeze, binding, development, outputs, snapshot_dir=future.parent / "replacement")
    monkeypatch.setattr(holdout, "_snapshot_contract", actual)


def test_publish_idempotent_replay_and_changed_snapshot(unit_gate, monkeypatch):
    freeze, binding, development, future, outputs, hashes = unit_gate
    source = outputs.parent / "movable_source"
    shutil.copytree(future, source)
    artifact = holdout.prepare_holdout(freeze, binding, development, outputs, snapshot_dir=source)
    assert holdout.verify_holdout(freeze, binding, artifact)["weeks"] == 104
    opens, closes = holdout.load_holdout_prices(artifact)
    assert len(opens.columns) == 50 and opens.index.equals(closes.index)
    def forbid(*args, **kwargs):
        raise AssertionError("Idempotent replay attempted acquisition")
    monkeypatch.setattr(holdout, "download_history", forbid)
    assert holdout.prepare_holdout(freeze, binding, development, outputs.parent / "another", snapshot_dir=source) == artifact
    # Simulate interruption just after atomic publication, before the final event.
    journal_path = binding.parent / ".holdout-access" / hashes[1] / "journal.json"
    journal = read_json(journal_path)
    journal["status"] = "interrupted"
    write_json(journal_path, journal)
    source.rename(source.with_name("moved_external_source"))
    assert holdout.prepare_holdout(freeze, binding, development, outputs, snapshot_dir=source) == artifact


def test_bound_source_digest_rejects_replacement(unit_gate, monkeypatch):
    freeze, binding, development, future, outputs, hashes = unit_gate
    copy = outputs.parent / "source_copy"
    shutil.copytree(future, copy)
    def fail(*args, **kwargs):
        raise ValueError("injected panel failure")
    monkeypatch.setattr(holdout, "_build_panel", fail)
    with pytest.raises(ValueError, match="injected"):
        holdout.prepare_holdout(freeze, binding, development, outputs, snapshot_dir=copy)
    manifest = read_json(copy / "manifest.json")
    manifest["note"] = "different snapshot at the same path"
    (copy / "manifest.json").chmod(0o644)
    write_json(copy / "manifest.json", manifest)
    with pytest.raises(ValueError, match="cannot replace"):
        holdout.prepare_holdout(freeze, binding, development, outputs, snapshot_dir=copy)


def test_concurrent_access_is_rejected(unit_gate):
    _, binding, _, _, _, hashes = unit_gate
    with holdout._access_lock(binding, hashes[1]):
        with pytest.raises(ValueError, match="active holdout"):
            with holdout._access_lock(binding, hashes[1]):
                pass


def test_runtime_drift_rejected_before_first_access_receipt(unit_gate, monkeypatch):
    freeze, binding, development, future, outputs, hashes = unit_gate
    def incompatible(*args):
        raise ValueError("frozen runtime differs")
    monkeypatch.setattr("stockrank.reproduction.freeze.require_frozen_runtime", incompatible)
    with pytest.raises(ValueError, match="frozen runtime"):
        holdout.prepare_holdout(freeze, binding, development, outputs, snapshot_dir=future)
    assert not (binding.parent / ".holdout-access" / hashes[1] / "journal.json").exists()


def test_download_progress_preserves_success_and_interrupted_attempt(prices, tmp_path, monkeypatch):
    development, _ = prices
    prior = verify_snapshot(development)
    tickers = sorted(prior["tickers"])[:2]
    # A two-ticker isolated acquisition seam exercises restart mechanics; it is
    # deliberately not a valid 50-stock research snapshot or frozen experiment.
    prior = {**prior, "tickers": {ticker: prior["tickers"][ticker] for ticker in tickers}}
    journal = {"binding_manifest_sha256": "a" * 64, "events": []}
    calls = []
    interrupted = [False]
    def fetch(ticker, config, raw_dir):
        calls.append(ticker)
        (raw_dir / "response.txt").write_text("retained synthetic request attempt")
        if ticker == tickers[1] and not interrupted[0]:
            interrupted[0] = True
            raise KeyboardInterrupt("injected interruption")
        return pd.read_csv(development / "raw" / ticker / "yfinance.csv", index_col=0, parse_dates=True)
    monkeypatch.setattr(holdout, "download_history", fetch)
    with pytest.raises(KeyboardInterrupt):
        holdout._capture_snapshot(tmp_path, journal, development, prior)
    progress = read_json(tmp_path / "acquisition/progress.json")
    assert list(progress["tickers"]) == [tickers[0]]
    assert progress["attempts"][-1]["status"] == "interrupted"
    completed = holdout._capture_snapshot(tmp_path, journal, development, prior)
    assert calls == [tickers[0], tickers[1], tickers[1]]
    assert len(list((completed / "raw" / tickers[1]).glob("attempt-*"))) == 2
    assert verify_snapshot(completed)["status"] == "review_required"
