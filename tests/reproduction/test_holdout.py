"""Offline boundary/journal tests; frozen-contract unit seams never fit models."""

from dataclasses import replace
from hashlib import sha256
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
    write_json(binding / "manifest.json", {"unit_contract_double": True, "id": str(tmp_path),
               "mainline_models_manifest_sha256": "a" * 64, "extension_models_manifest_sha256": "b" * 64})
    frozen = {"origin": "synthetic", "holdout_access_status": "unknown",
              "rules_sha256": sha256(str(tmp_path).encode()).hexdigest(),
              "universe_sha256": read_json(development / "manifest.json")["tickers_file_sha256"]}
    hashes = sha256_file(freeze / "manifest.json"), sha256_file(binding / "manifest.json"), sha256_file(development / "manifest.json")
    def contract(f, b, d=None):
        assert Path(f) == freeze and Path(b) == binding
        if d is not None:
            assert sha256_file(Path(d) / "manifest.json") == hashes[2]
        return frozen, read_json(binding / "manifest.json"), *hashes
    monkeypatch.setattr(holdout, "_contract", contract)
    monkeypatch.setattr("stockrank.reproduction.freeze.require_frozen_runtime", lambda *_: None)
    return freeze, binding, development, future, tmp_path / "outputs", hashes


def _journal_path(unit_gate):
    freeze, binding, development, _, _, hashes = unit_gate
    frozen = holdout._contract(freeze, binding)[0]
    return development.parent / ".holdout-access" / holdout._access_identity(frozen, hashes[2]) / "journal.json"


def _additional_bindings(unit_gate, monkeypatch):
    """Keep native holdout validation; isolate only pre-existing fitted parents."""
    original_freeze, original_binding, development, _, outputs, hashes = unit_gate
    frozen = holdout._contract(original_freeze, original_binding)[0]
    freezes = {original_freeze: frozen}
    bindings = {original_binding}
    def create(name, *, new_freeze=False, contact=None, different_models=False, same_parent=False):
        binding = outputs.parent / name if same_parent else outputs.parent / name / "binding"
        binding.mkdir(parents=True)
        header = read_json(original_binding / "manifest.json")
        header["id"] = name
        if different_models:
            header["mainline_models_manifest_sha256"] = "c" * 64
        write_json(binding / "manifest.json", header)
        bindings.add(binding)
        freeze = original_freeze
        if new_freeze:
            freeze = binding.parent / "freeze"
            freeze.mkdir()
            write_json(freeze / "manifest.json", {"unit_contract_double": True, "id": name})
            freezes[freeze] = {**frozen, "holdout_access_status": contact or "unknown"}
        return freeze, binding
    def contract(f, b, d=None):
        assert Path(f) in freezes and Path(b) in bindings
        if d is not None:
            assert sha256_file(Path(d) / "manifest.json") == hashes[2]
        return (freezes[Path(f)], read_json(Path(b) / "manifest.json"), sha256_file(Path(f) / "manifest.json"),
                sha256_file(Path(b) / "manifest.json"), hashes[2])
    monkeypatch.setattr(holdout, "_contract", contract)
    return create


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


def test_holdout_panel_and_price_loader_share_independent_adjustment_masks(prices, tmp_path):
    _, future = prices
    artifact = tmp_path / "adjustment-evidence"
    snapshot = artifact / "snapshot"
    shutil.copytree(future, snapshot)
    calendar, _ = holdout.test_calendar()
    entry, signal = calendar.iloc[0].entry_session, calendar.iloc[0].signal_session
    manifest = read_json(snapshot / "manifest.json")
    tickers = sorted(manifest["tickers"])
    changes = dict(zip(tickers, [("open_adj", 2.), ("close_adj", 2.),
                                ("high", np.nan), ("volume", -1.),
                                ("close_adj", np.nan), ("open_adj", np.nan)]))
    for ticker, (field, value) in changes.items():
        path = snapshot / "derived" / f"{ticker}.csv"
        frame = pd.read_csv(path)
        row = frame.session.eq(entry.date().isoformat())
        frame.loc[row, field] = frame.loc[row, field] * value if value == 2. else value
        path.chmod(0o644)
        frame.to_csv(path, index=False, float_format="%.17g")
        manifest["files"][path.relative_to(snapshot).as_posix()] = sha256_file(path)
    manifest["status"] = "review_required"
    (snapshot / "manifest.json").chmod(0o644)
    write_json(snapshot / "manifest.json", manifest)
    panel, _, _, _ = holdout._build_panel(snapshot)
    opens, closes = holdout.load_holdout_prices(artifact)
    first = panel.loc[panel.signal_session.eq(signal)].set_index("ticker")
    assert first.eligible.all() and first.ranking_eligible.all()
    for ticker in (tickers[0], tickers[5]):
        assert not first.loc[ticker, "label_available"]
        assert first.loc[ticker, "label_reason"] == "missing_or_invalid_entry_open"
        assert np.isnan(opens.loc[entry, ticker])
        assert np.isfinite(closes.loc[entry, ticker])
    for ticker in (tickers[1], tickers[4]):
        assert first.loc[ticker, "label_available"]
        assert np.isfinite(opens.loc[entry, ticker])
        assert np.isnan(closes.loc[entry, ticker])
    for ticker in (tickers[2], tickers[3], tickers[6]):
        assert first.loc[ticker, "label_available"]
        assert np.isfinite(opens.loc[entry, ticker]) and np.isfinite(closes.loc[entry, ticker])


def test_journal_precedes_price_reads_and_failed_source_is_fixed(unit_gate, monkeypatch):
    freeze, binding, development, future, outputs, hashes = unit_gate
    journal_path = _journal_path(unit_gate)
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
    journal_path = _journal_path(unit_gate)
    journal = read_json(journal_path)
    journal["status"] = "interrupted"
    journal["bindings"][hashes[1]]["status"] = "interrupted"
    write_json(journal_path, journal)
    source.rename(source.with_name("moved_external_source"))
    monkeypatch.setattr("stockrank.reproduction.freeze.require_frozen_runtime",
                        lambda *_: pytest.fail("Published historical artifact recovery invoked execution gate"))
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
    assert not _journal_path(unit_gate).exists()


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


def test_rebinding_shares_first_access_across_output_parents(unit_gate, monkeypatch):
    freeze, binding, development, future, outputs, hashes = unit_gate
    create = _additional_bindings(unit_gate, monkeypatch)
    first = holdout.prepare_holdout(freeze, binding, development, outputs, snapshot_dir=future)
    other_freeze, other_binding = create("rebound")
    second = holdout.prepare_holdout(other_freeze, other_binding, development, outputs / "second", snapshot_dir=future)
    a, b = (holdout.verify_holdout(f, bound, path) for f, bound, path in
            ((freeze, binding, first), (other_freeze, other_binding, second)))
    assert first != second and a["binding_manifest_sha256"] != b["binding_manifest_sha256"]
    assert a["access_identity"] == b["access_identity"]
    assert (a["access_mode"], b["access_mode"]) == ("first_access", "same_snapshot_replay")
    history = read_json(_journal_path(unit_gate))
    assert len(history["bindings"]) == 2
    assert sum(event["event"] == "access_started" for event in history["events"]) == 1
    receipt = read_json(second / "access_receipt.json")
    assert receipt["first_binding_manifest_sha256"] == hashes[1]
    assert receipt["binding_manifest_sha256"] == b["binding_manifest_sha256"]
    # A different snapshot version cannot be admitted through a new binding.
    changed = outputs.parent / "different-snapshot"
    shutil.copytree(future, changed, copy_function=shutil.copyfile)
    manifest = read_json(changed / "manifest.json")
    manifest["run_id"] += "-different"
    write_json(changed / "manifest.json", manifest)
    third_freeze, third_binding = create("third")
    with pytest.raises(ValueError, match="cannot replace"):
        holdout.prepare_holdout(third_freeze, third_binding, development, outputs / "third", snapshot_dir=changed)


def test_new_untouched_study_rejected_but_declared_reproduction_reuses_snapshot(unit_gate, monkeypatch):
    freeze, binding, development, future, outputs, _ = unit_gate
    create = _additional_bindings(unit_gate, monkeypatch)
    holdout.prepare_holdout(freeze, binding, development, outputs, snapshot_dir=future)
    new_freeze, new_binding = create("new-untouched", new_freeze=True, contact="untouched")
    with pytest.raises(ValueError, match="new untouched"):
        holdout.prepare_holdout(new_freeze, new_binding, development, outputs / "new", snapshot_dir=future)
    assert not (outputs / "new").exists()
    explored_freeze, explored_binding = create("local-retraining", new_freeze=True, contact="accessed_exploratory",
                                               different_models=True)
    replay = holdout.prepare_holdout(explored_freeze, explored_binding, development, outputs / "local", snapshot_dir=future)
    report = holdout.verify_holdout(explored_freeze, explored_binding, replay)
    assert report["holdout_access_status"] == "accessed_exploratory"
    assert report["access_mode"] == "same_snapshot_replay"
    assert read_json(replay / "access_receipt.json")["first_freeze_manifest_sha256"] != report["freeze_manifest_sha256"]


def test_second_runtime_check_prevents_publication_and_keeps_retry_source(unit_gate, monkeypatch):
    freeze, binding, development, future, outputs, _ = unit_gate
    calls = []
    def gate(*args):
        calls.append(True)
        if len(calls) == 2:
            raise ValueError("changed during acquisition")
    monkeypatch.setattr("stockrank.reproduction.freeze.require_frozen_runtime", gate)
    with pytest.raises(ValueError, match="changed during acquisition"):
        holdout.prepare_holdout(freeze, binding, development, outputs, snapshot_dir=future)
    assert not list(outputs.glob("holdout-*"))
    journal = read_json(_journal_path(unit_gate))
    assert journal["status"] == "failed"
    assert journal["snapshot_manifest_sha256"] == sha256_file(future / "manifest.json")
    artifact = holdout.prepare_holdout(freeze, binding, development, outputs, snapshot_dir=future)
    assert len(calls) == 4
    assert holdout.verify_holdout(freeze, binding, artifact)["weeks"] == 104
    monkeypatch.setattr("stockrank.reproduction.freeze.require_frozen_runtime",
                        lambda *_: pytest.fail("Historical replay consulted the execution gate"))
    assert holdout.prepare_holdout(freeze, binding, development, outputs, snapshot_dir=future) == artifact


@pytest.mark.parametrize("inside", ["freeze", "binding", "development", "snapshot"])
def test_access_directory_cannot_be_inside_immutable_inputs(unit_gate, inside):
    freeze, binding, development, future, outputs, _ = unit_gate
    inputs = dict(freeze=freeze, binding=binding, development=development, snapshot=future)
    registry = inputs[inside] / "forbidden-access-registry"
    with pytest.raises(ValueError, match="access directory must be outside"):
        holdout.prepare_holdout(freeze, binding, development, outputs, snapshot_dir=future, access_dir=registry)
    assert not registry.exists()


def test_explicit_persistent_archive_supports_read_only_development_cache(unit_gate):
    freeze, binding, development, future, outputs, hashes = unit_gate
    cache = outputs.parent / "read-only-cache"
    copied = cache / "snapshot"
    shutil.copytree(development, copied, copy_function=shutil.copyfile)
    archive = outputs.parent / "writable-access-archive"
    cache.chmod(0o555)
    try:
        artifact = holdout.prepare_holdout(freeze, binding, copied, outputs, snapshot_dir=future, access_dir=archive)
    finally:
        cache.chmod(0o755)
    identity = holdout._access_identity(holdout._contract(freeze, binding)[0], hashes[2])
    assert (archive / identity / "journal.json").is_file()
    assert not (cache / ".holdout-access").exists()
    assert holdout.verify_holdout(freeze, binding, artifact)["weeks"] == 104


def test_study_lock_blocks_second_binding(unit_gate, monkeypatch):
    freeze, binding, development, future, outputs, hashes = unit_gate
    create = _additional_bindings(unit_gate, monkeypatch)
    other_freeze, other_binding = create("parallel")
    identity = holdout._access_identity(holdout._contract(freeze, binding)[0], hashes[2])
    with holdout._access_lock(development, identity):
        with pytest.raises(ValueError, match="active holdout"):
            holdout.prepare_holdout(other_freeze, other_binding, development, outputs, snapshot_dir=future)
    assert not outputs.exists()


def _make_legacy_completed_log(unit_gate):
    """Produce native synthetic prices, then represent the old v1 receipt schema."""
    freeze, binding, development, future, outputs, hashes = unit_gate
    artifact = holdout.prepare_holdout(freeze, binding, development, outputs, snapshot_dir=future,
                                       access_dir=outputs.parent / "fixture-bootstrap-registry")
    receipt = read_json(artifact / "access_receipt.json")
    receipt["schema_version"] = 1
    for name in ("access_identity", "bindings", "first_binding_manifest_sha256", "first_freeze_manifest_sha256",
                 "first_model_manifest_sha256"):
        receipt.pop(name, None)
    target = artifact / "access_receipt.json"
    target.chmod(0o644)
    write_json(target, receipt)
    header = read_json(artifact / "manifest.json")
    header.pop("access_identity")
    header.pop("access_mode")
    header["files"]["access_receipt.json"] = sha256_file(target)
    (artifact / "manifest.json").chmod(0o644)
    write_json(artifact / "manifest.json", header)
    legacy = binding.parent / ".holdout-access" / hashes[1] / "journal.json"
    write_json(legacy, {**receipt, "status": "completed", "artifact": str(artifact)})
    return artifact, legacy


def test_completed_legacy_package_and_available_history_survive_rebinding(unit_gate, monkeypatch):
    freeze, binding, development, future, outputs, hashes = unit_gate
    create = _additional_bindings(unit_gate, monkeypatch)
    old_artifact, legacy = _make_legacy_completed_log(unit_gate)
    old_digest = sha256_file(legacy)
    assert holdout.verify_holdout(freeze, binding, old_artifact)["weeks"] == 104
    new_freeze, new_binding = create("rebound-v1", same_parent=True)
    new_artifact = holdout.prepare_holdout(new_freeze, new_binding, development, outputs / "rebound", snapshot_dir=future)
    report = holdout.verify_holdout(new_freeze, new_binding, new_artifact)
    assert report["access_mode"] == "same_snapshot_replay"
    history = read_json(_journal_path(unit_gate))
    assert history["first_binding_manifest_sha256"] == hashes[1]
    assert history["legacy_histories"][0]["sha256"] == old_digest
    assert sha256_file(legacy) == old_digest
    assert history["legacy_histories"][0]["journal"]["status"] == "completed"
    monkeypatch.setattr("stockrank.reproduction.freeze.require_frozen_runtime",
                        lambda *_: pytest.fail("Legacy completed replay invoked execution gate"))
    assert holdout.prepare_holdout(freeze, binding, development, outputs, snapshot_dir=future) == old_artifact


def test_legacy_interrupted_acquisition_is_imported_without_losing_successes(unit_gate, monkeypatch):
    freeze, binding, development, future, outputs, hashes = unit_gate
    create = _additional_bindings(unit_gate, monkeypatch)
    frozen = holdout._contract(freeze, binding)[0]
    legacy_root = binding.parent / ".holdout-access" / hashes[1]
    record = {"schema_version": 1, "binding_manifest_sha256": hashes[1], "freeze_manifest_sha256": hashes[0],
              "development_snapshot_manifest_sha256": hashes[2], "source": "download:yfinance",
              "output_parent": str(outputs), "status": "interrupted", "events": [{"event": "access_started"}]}
    write_json(legacy_root / "journal.json", record)
    write_json(legacy_root / "acquisition/progress.json", {"tickers": {"SYN000": {"persisted": True}}, "attempts": []})
    new_freeze, new_binding = create("new-during-acquisition", same_parent=True)
    with pytest.raises(ValueError, match="resume unfinished acquisition"):
        holdout.prepare_holdout(new_freeze, new_binding, development, outputs / "new", snapshot_dir=future)
    canonical = development.parent / ".holdout-access" / holdout._access_identity(frozen, hashes[2])
    assert read_json(canonical / "acquisition/progress.json")["tickers"]["SYN000"]["persisted"] is True
    assert read_json(legacy_root / "journal.json") == record


def test_bound_history_refuses_new_download_without_requesting_network(unit_gate, monkeypatch):
    freeze, binding, development, _, outputs, hashes = unit_gate
    original = holdout._contract(freeze, binding)
    frozen = {**original[0], "origin": "market"}
    # This is an access-policy seam only: no market prices or acquisition occur.
    monkeypatch.setattr(holdout, "_contract", lambda *_: (frozen, original[1], *hashes))
    identity = holdout._access_identity(frozen, hashes[2])
    journal = {"schema_version": 2, "access_identity": identity, "development_snapshot_manifest_sha256": hashes[2],
               "first_freeze_manifest_sha256": hashes[0], "first_binding_manifest_sha256": "d" * 64,
               "first_model_manifest_sha256": {"mainline": "a" * 64, "extension": "b" * 64},
               "snapshot_manifest_sha256": "e" * 64, "bindings": {}, "events": [{"event": "access_started"}]}
    archive = outputs.parent / "market-policy-unit-registry"
    write_json(archive / identity / "journal.json", journal)
    monkeypatch.setattr(holdout, "download_history", lambda *_: pytest.fail("Policy check requested prices"))
    with pytest.raises(ValueError, match="reuse the first fixed snapshot explicitly"):
        holdout.prepare_holdout(freeze, binding, development, outputs, download=True, access_dir=archive)


@pytest.mark.parametrize("identifiable", [True, False])
def test_legacy_other_study_is_skipped_but_unknown_identity_is_protected(tmp_path, identifiable):
    binding = tmp_path / "bindings/current"
    binding.mkdir(parents=True)
    frozen = {"origin": "synthetic", "rules_sha256": "a" * 64, "universe_sha256": "b" * 64}
    contract = (frozen, {}, "c" * 64, "d" * 64, "e" * 64)
    legacy = binding.parent / ".holdout-access" / ("f" * 64)
    record = {"schema_version": 1, "binding_manifest_sha256": "f" * 64,
              "freeze_manifest_sha256": "1" * 64, "development_snapshot_manifest_sha256": "e" * 64,
              "source": "old-source", "events": [{"event": "access_started"}]}
    if identifiable:
        original = tmp_path / "old-artifact/inputs/source_freeze_manifest.json"
        write_json(original, {**frozen, "rules_sha256": "2" * 64})
        record.update(artifact=str(original.parent.parent), freeze_manifest_sha256=sha256_file(original))
    write_json(legacy / "journal.json", record)
    if identifiable:
        result = holdout._registry_journal(tmp_path / "new", binding, contract, "new-source", tmp_path / "outputs")
        assert result["events"] == [] and result["source"] == "new-source"
    else:
        with pytest.raises(ValueError, match="identity cannot be established"):
            holdout._registry_journal(tmp_path / "new", binding, contract, "new-source", tmp_path / "outputs")


def test_access_identity_requires_complete_scientific_digests():
    with pytest.raises(ValueError, match="complete verified study identity"):
        holdout._access_identity({"origin": "synthetic"}, "a" * 64)
