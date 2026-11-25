"""Journaled holdout acquisition and independently rebuilt 2024–2025 panels.

The access journal is outside the immutable model binding. Its local advisory
lock supports Linux/macOS. It is an audit trail, not a remote access-control
service: moving/copying the whole workspace cannot prove a new untouched test.
"""

from contextlib import contextmanager
from copy import deepcopy
from datetime import date, datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd

from stockrank.audit import audit_history, normalize_history
from stockrank.calendar import trading_schedule, weekly_windows
from stockrank.config import DataConfig
from stockrank.data import _error, download_history, provider_metadata, sha256_file, verify_snapshot
from stockrank.features import FEATURES, FEATURE_GROUPS, daily_features, session_quotes
from stockrank.labels import opening_returns
from stockrank.prices import adjusted_prices
from stockrank.panel import _snapshot_kind
from stockrank.posttraining.artifacts import read_json, write_csv, write_json
from stockrank.splits import BOOL_COLUMNS, SESSION_COLUMNS, TIME_COLUMNS, _booleans, _timestamps
from stockrank.universe import read_history
from stockrank.reproduction.overlap import TOLERANCES, audit_ticker_overlap


START, END = "2024-01-01", "2026-01-01"
REQUEST_START = "2015-01-01"
_SNAPSHOT_PURPOSE = "holdout_snapshot"


def test_calendar():
    """Independent complete holding periods, including the late-2023 signal."""
    windows = weekly_windows("2023-12-01", END)
    windows = windows.loc[windows.entry_session.ge(START) & windows.entry_session.lt(END)].reset_index(drop=True)
    complete = windows.exit_session.lt(END)
    excluded = windows.loc[~complete].copy()
    excluded["reason"] = "exit_outside_registered_test"
    return windows.loc[complete].reset_index(drop=True), excluded.reset_index(drop=True)


def _contract(freeze_dir, binding_dir, development_snapshot=None):
    # Imported lazily to keep price primitives independent of bundle orchestration.
    from stockrank.reproduction.freeze import verify_binding
    freeze_path = Path(freeze_dir) / "manifest.json"
    freeze_hash = sha256_file(freeze_path)
    frozen = read_json(freeze_path)
    # verify_binding already replays its parent freeze and both final models.
    # Avoid re-running that expensive transitive chain a second time here.
    binding = verify_binding(freeze_dir, binding_dir)
    if sha256_file(freeze_path) != freeze_hash:
        raise ValueError("Frozen protocol changed during binding verification")
    if frozen.get("origin") not in {"market", "synthetic"} or binding.get("origin") != frozen["origin"]:
        raise ValueError("Holdout requires matching established development/model origins")
    binding_hash = sha256_file(Path(binding_dir) / "manifest.json")
    if binding.get("freeze_manifest_sha256") != freeze_hash:
        raise ValueError("Model binding belongs to another frozen protocol")
    development_hash = frozen.get("development_snapshot_manifest_sha256")
    if binding.get("development_snapshot_manifest_sha256", development_hash) != development_hash:
        raise ValueError("Model binding and protocol disagree on development prices")
    if development_snapshot is not None:
        development = verify_snapshot(development_snapshot)
        if (sha256_file(Path(development_snapshot) / "manifest.json") != development_hash
                or development.get("purpose") != "development"
                or development.get("request", {}).get("start") != REQUEST_START
                or development.get("request", {}).get("end") != START
                or _snapshot_kind(development) != frozen["origin"]):
            raise ValueError("Development snapshot differs from the frozen source")
    return frozen, binding, freeze_hash, binding_hash, development_hash


@contextmanager
def _access_lock(binding_dir, identity, *, access_dir=None):
    try:
        import fcntl
    except ImportError as exc:
        raise RuntimeError("Persistent holdout access requires Linux or macOS file locking") from exc
    registry = Path(access_dir).resolve() if access_dir is not None else (Path(binding_dir).resolve().parent / ".holdout-access").resolve()
    root = registry / identity
    if root.is_symlink():
        raise ValueError("Holdout access identity must be an ordinary local directory")
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "lock"
    if lock_path.is_symlink() or (root / "journal.json").is_symlink():
        raise ValueError("Holdout access journal must use ordinary local files")
    with lock_path.open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("This frozen study already has an active holdout operation") from exc
        try:
            yield root
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _event(root, journal, event, **details):
    journal.setdefault("events", []).append({"sequence": len(journal.get("events", [])) + 1,
        "utc": datetime.now(timezone.utc).isoformat(), "event": event, **details})
    write_json(root / "journal.json", journal)


def _access_identity(frozen, development_hash):
    """A data/rules identity survives rebinding and independent model refitting."""
    scientific = {"rules_sha256": frozen.get("rules_sha256"),
                  "development_snapshot_manifest_sha256": development_hash,
                  "universe_sha256": frozen.get("universe_sha256"), "origin": frozen.get("origin")}
    if (scientific["origin"] not in {"synthetic", "market"}
            or any(not isinstance(value, str) or len(value) != 64 or set(value) - set("0123456789abcdef")
                   for key, value in scientific.items() if key != "origin")):
        raise ValueError("A complete verified study identity is required for holdout access")
    return sha256(json.dumps(scientific, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _registry_journal(root, binding_dir, contract, source, output_parent):
    """Import available v1 logs without editing their original audit trail."""
    frozen, binding, freeze_hash, binding_hash, development_hash = contract
    model_hashes = {name: binding.get(name + "_models_manifest_sha256") for name in ("mainline", "extension")}
    identity = _access_identity(frozen, development_hash)
    path = root / "journal.json"
    if path.exists():
        journal = read_json(path)
        if (journal.get("schema_version") != 2 or journal.get("access_identity") != identity
                or journal.get("development_snapshot_manifest_sha256") != development_hash):
            raise ValueError("Holdout access registry does not match the frozen study")
        return journal
    prior = []
    legacy_registry = Path(binding_dir).resolve().parent / ".holdout-access"
    for legacy in sorted(legacy_registry.glob("*/journal.json")):
        if legacy == path:
            continue
        if legacy.is_symlink():
            raise ValueError("Legacy access journals must be ordinary local files")
        record = read_json(legacy)
        if record.get("schema_version") != 1 or record.get("development_snapshot_manifest_sha256") != development_hash:
            continue
        same = record.get("freeze_manifest_sha256") == freeze_hash
        known_other = False
        if not same and record.get("artifact"):
            original = Path(record["artifact"]) / "inputs/source_freeze_manifest.json"
            if original.is_file() and sha256_file(original) == record.get("freeze_manifest_sha256"):
                same = _access_identity(read_json(original), development_hash) == identity
                known_other = not same
        if known_other:
            continue
        if not same:
            raise ValueError("Prior holdout access exists but its study identity cannot be established; retain and review the legacy log")
        if (not record.get("events") or record["events"][0].get("event") != "access_started"
                or record.get("binding_manifest_sha256") != legacy.parent.name):
            raise ValueError("Malformed prior holdout access history")
        with _access_lock(binding_dir, legacy.parent.name):
            # Read again under the old lock, including any just-finished progress.
            prior.append((legacy.parent, read_json(legacy), sha256_file(legacy)))
    digests = {record.get("snapshot_manifest_sha256") for _, record, _ in prior if record.get("snapshot_manifest_sha256")}
    if len(digests) > 1 or len({record["source"] for _, record, _ in prior if not record.get("snapshot_manifest_sha256")}) > 1:
        raise ValueError("Conflicting prior holdout sources; access histories cannot be silently combined")
    if prior:
        prior.sort(key=lambda item: item[1]["events"][0].get("utc", ""))
        journal = deepcopy(prior[0][1])
        journal["legacy_histories"] = [{"path": str(folder / "journal.json"), "sha256": digest, "journal": record}
                                       for folder, record, digest in prior]
        journal["bindings"] = {record["binding_manifest_sha256"]: {
            key: record[key] for key in ("freeze_manifest_sha256", "source", "output_parent", "status", "artifact") if key in record}
            for _, record, _ in prior}
        first = prior[0][1]
        original_binding = None
        if first.get("artifact"):
            original_binding = Path(first["artifact"]) / "inputs/source_binding_manifest.json"
        if original_binding is None or not original_binding.is_file():
            original_binding = next((p for p in Path(binding_dir).resolve().parent.glob("*/manifest.json")
                                     if sha256_file(p) == first["binding_manifest_sha256"]), None)
        if original_binding is not None and sha256_file(original_binding) == first["binding_manifest_sha256"]:
            original = read_json(original_binding)
            journal["first_model_manifest_sha256"] = {name: original.get(name + "_models_manifest_sha256")
                                                     for name in ("mainline", "extension")}
        elif first["binding_manifest_sha256"] == binding_hash:
            journal["first_model_manifest_sha256"] = model_hashes
        else:
            journal["first_model_manifest_sha256"] = None
        if digests:
            journal["snapshot_manifest_sha256"] = next(iter(digests))
        incomplete = [(folder, record) for folder, record, _ in prior if (folder / "acquisition").exists()]
        if incomplete:
            if len(incomplete) > 1:
                raise ValueError("Multiple legacy acquisitions require explicit audit before resuming")
            from .bundle import copy_tree
            folder, _ = incomplete[0]
            with _access_lock(binding_dir, folder.name):
                if not (root / "acquisition").exists():
                    # A killed migration must leave the complete old cache usable.
                    with TemporaryDirectory(dir=root, prefix=".import-acquisition-") as temporary:
                        retained = Path(temporary) / "acquisition"
                        copy_tree(folder / "acquisition", retained)
                        retained.rename(root / "acquisition")
    else:
        journal = {"binding_manifest_sha256": binding_hash, "freeze_manifest_sha256": freeze_hash,
                   "development_snapshot_manifest_sha256": development_hash, "source": source,
                   "output_parent": str(output_parent), "status": "access_started", "events": [], "bindings": {},
                   "first_model_manifest_sha256": model_hashes}
    journal.update(schema_version=2, access_identity=identity,
                   first_binding_manifest_sha256=journal["binding_manifest_sha256"],
                   first_freeze_manifest_sha256=journal["freeze_manifest_sha256"])
    return journal


def _snapshot_contract(root, development, origin):
    manifest = verify_snapshot(root)
    if (manifest.get("purpose") != _SNAPSHOT_PURPOSE
            or manifest.get("request", {}).get("start") != REQUEST_START
            or manifest.get("request", {}).get("end") != END
            or manifest.get("calendar") != "XNYS"
            or manifest.get("status") not in {"checks_passed", "review_required"}
            or _snapshot_kind(manifest) != origin
            or set(manifest.get("tickers", {})) != set(development.get("tickers", {}))
            or len(manifest.get("tickers", {})) != 50
            or manifest.get("tickers_file_sha256") != development.get("tickers_file_sha256")
            or any("error" in item or "audit" not in item for item in manifest["tickers"].values())):
        raise ValueError("Holdout snapshot must match the frozen 50 stocks, origin and 2015–2025 range")
    expected_request = DataConfig(Path("unused"), (), date(2015, 1, 1), date(2026, 1, 1),
                                  "XNYS", 30., Path("unused"), .5).request_parameters()
    for key, value in expected_request.items():
        if key != "timeout" and manifest["request"].get(key) != value:
            raise ValueError("Holdout snapshot request differs from frozen acquisition semantics: " + key)
    for ticker in manifest["tickers"]:
        relative = f"derived/{ticker}.csv"
        if relative not in manifest["files"]:
            raise ValueError("Unregistered holdout derived price file")
        frame = read_history(Path(root), ticker)
        if (not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans
                or (frame.index < pd.Timestamp(REQUEST_START)).any()
                or (frame.index >= pd.Timestamp(END)).any()):
            raise ValueError("Holdout daily rows exceed the registered acquisition interval")
    return manifest


def _capture_snapshot(access_root, journal, development_root, development):
    """Persist each successful ticker before continuing; retries never refetch it."""
    root = access_root / "acquisition"
    root.mkdir(exist_ok=True)
    snapshot = root / "snapshot"
    if (snapshot / "manifest.json").exists():
        return snapshot
    snapshot.mkdir(exist_ok=True)
    (snapshot / "derived").mkdir(exist_ok=True)
    state_path = root / "progress.json"
    state = read_json(state_path) if state_path.exists() else {"tickers": {}, "attempts": []}
    source = snapshot / "config.json"
    tickers_path = snapshot / "tickers.csv"
    if not tickers_path.exists():
        shutil.copyfile(Path(development_root) / "tickers.csv", tickers_path)
    config = DataConfig(source, tuple(sorted(development["tickers"])), date(2015, 1, 1),
                        date(2026, 1, 1), "XNYS", 30., root, .5, _SNAPSHOT_PURPOSE, tickers_path)
    if not source.exists():
        write_json(source, {"purpose": _SNAPSHOT_PURPOSE, "request": config.request_parameters(),
                            "development_snapshot_manifest_sha256": sha256_file(Path(development_root) / "manifest.json")})
    for ticker in config.tickers:
        if ticker in state["tickers"]:
            saved = state["tickers"][ticker]
            for relative, expected in saved["files"].items():
                if sha256_file(snapshot / relative) != expected:
                    raise ValueError("Previously acquired ticker bytes changed; cannot silently refetch")
            continue
        attempt = {"ticker": ticker, "status": "started", "attempt": len(state["attempts"]) + 1}
        state["attempts"].append(attempt)
        write_json(state_path, state)
        raw_dir = snapshot / "raw" / ticker / f"attempt-{attempt['attempt']}"
        raw_dir.mkdir(parents=True, exist_ok=False)
        _event(access_root, journal, "ticker_acquisition_started", ticker=ticker, attempt=attempt["attempt"])
        try:
            raw = download_history(ticker, config, raw_dir)
            raw.to_csv(raw_dir / "yfinance.csv", index_label="Date", float_format="%.17g")
            frame = normalize_history(raw)
            if (frame.index >= pd.Timestamp(END)).any() or (frame.index < pd.Timestamp(REQUEST_START)).any():
                raise ValueError("Provider returned out-of-range daily observations")
            frame.to_csv(snapshot / "derived" / f"{ticker}.csv", float_format="%.17g")
            item = {"audit": audit_history(frame, config), "provider_metadata": provider_metadata(raw_dir)}
            paths = [snapshot / "derived" / f"{ticker}.csv", *raw_dir.rglob("*")]
            files = {p.relative_to(snapshot).as_posix(): sha256_file(p) for p in paths if p.is_file()}
            state["tickers"][ticker] = {"item": item, "files": files}
            attempt["status"] = "completed"
            write_json(state_path, state)
        except BaseException as exc:
            attempt.update(status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed",
                           error=_error(exc))
            write_json(state_path, state)
            raise
    items = {ticker: record["item"] for ticker, record in state["tickers"].items()}
    manifest = {"schema_version": 1, "purpose": _SNAPSHOT_PURPOSE,
        "run_id": "holdout-" + journal["binding_manifest_sha256"][:20],
        "provider": "Yahoo Finance via yfinance", "acquisition_backend": "yfinance",
        "calendar": "XNYS", "request": config.request_parameters(),
        "status": "review_required" if any(item["audit"]["issues"] for item in items.values()) else "checks_passed",
        "tickers_file_sha256": development["tickers_file_sha256"], "tickers": items,
        "config_sha256": sha256_file(source), "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": {p.relative_to(snapshot).as_posix(): sha256_file(p) for p in sorted(snapshot.rglob("*")) if p.is_file()}}
    write_json(snapshot / "manifest.json", manifest)
    return snapshot


def _build_panel(snapshot):
    manifest = verify_snapshot(snapshot)
    calendar, excluded = test_calendar()
    sessions = trading_schedule(REQUEST_START, END).index
    pieces = []
    for ticker in sorted(manifest["tickers"]):
        history = read_history(Path(snapshot), ticker)
        features = daily_features(history, sessions)
        grid, _ = session_quotes(history, sessions)
        adjusted = adjusted_prices(grid).open_adj
        rows = opening_returns(adjusted, calendar)
        rows = pd.concat([rows, features.reindex(calendar.signal_session).reset_index(drop=True)], axis=1)
        rows.insert(0, "ticker", ticker)
        rows["feature_time_max"] = rows.signal_time
        rows["label_maturity_time"] = rows.exit_time
        rows["label_available"] = rows.label.notna()
        rows["label_available_time"] = rows.exit_time.where(rows.label_available)
        entry = adjusted.reindex(calendar.entry_session).notna().to_numpy()
        exit_ = adjusted.reindex(calendar.exit_session).notna().to_numpy()
        rows["label_reason"] = np.select([~entry & ~exit_, ~entry, ~exit_],
            ["missing_or_invalid_entry_and_exit_open", "missing_or_invalid_entry_open", "missing_or_invalid_exit_open"], default="")
        pieces.append(rows)
    panel = pd.concat(pieces, ignore_index=True).sort_values(["signal_session", "ticker"]).reset_index(drop=True)
    weekly = panel.groupby("signal_session", sort=True).agg(
        eligible_count=("eligible", "sum"), label_available_count=("label_available", "sum"), universe_count=("ticker", "size"))
    weekly["ranking_eligible"] = weekly.eligible_count.ge(40)
    panel = panel.join(weekly[["eligible_count", "ranking_eligible"]], on="signal_session")
    panel["supervised_eligible"] = panel.eligible & panel.label_available
    panel["row_id"] = panel.ticker + "|" + panel.signal_session.dt.strftime("%Y-%m-%d")
    return validate_holdout_panel(panel), weekly.reset_index(), calendar, excluded


def validate_holdout_panel(panel):
    """Strict test-only contract; signal eligibility never consults future labels."""
    required = {"ticker", "row_id", "label", *FEATURES, *SESSION_COLUMNS, *TIME_COLUMNS, *BOOL_COLUMNS}
    if not isinstance(panel, pd.DataFrame) or not panel.columns.is_unique or not required <= set(panel) or panel.empty:
        raise ValueError("Incomplete holdout panel schema")
    result = panel.copy(deep=True).reset_index(drop=True)
    for name in SESSION_COLUMNS:
        result[name] = _timestamps(result[name], name, session=True)
    for name in TIME_COLUMNS:
        result[name] = _timestamps(result[name], name)
    for name in BOOL_COLUMNS:
        result[name] = _booleans(result[name], name)
    if not result.ticker.map(lambda x: isinstance(x, str) and bool(x) and x == x.strip() and "|" not in x).all():
        raise ValueError("Invalid holdout ticker")
    keys = result.ticker + "|" + result.signal_session.dt.strftime("%Y-%m-%d")
    if keys.duplicated().any() or not result.row_id.eq(keys).all():
        raise ValueError("Invalid holdout row keys")
    calendar, _ = test_calendar()
    lookup = calendar.set_index("signal_session")
    if (set(result.signal_session) != set(lookup.index) or result.ticker.nunique() != 50
            or not result.groupby("signal_session").size().eq(50).all()):
        raise ValueError("Holdout requires all 104 complete windows and every frozen stock row")
    for column in ("signal_time", "entry_session", "entry_time", "exit_session", "exit_time"):
        if not result[column].eq(result.signal_session.map(lookup[column])).all():
            raise ValueError("Holdout execution dates differ from the independent calendar")
    if not ((result.feature_time_max <= result.signal_time) & result.label_maturity_time.eq(result.exit_time)).all():
        raise ValueError("Future feature timestamp or incorrect maturity")
    for column in (*FEATURES, "label"):
        values = result[column]
        if values.dtype.kind in "bcmM" or values.map(lambda x: isinstance(x, (bool, np.bool_, complex))).any():
            raise ValueError("Holdout numeric values must be real, not booleans or complex")
        result[column] = pd.to_numeric(values, errors="raise").astype(float)
    available = np.isfinite(result.label)
    if np.isinf(result.label).any() or not result.label_available.eq(available).all():
        raise ValueError("Holdout label availability disagrees with finite outcomes")
    if (not result.loc[available, "label_available_time"].eq(result.loc[available, "exit_time"]).all()
            or result.loc[~available, "label_available_time"].notna().any()):
        raise ValueError("Holdout label available time must match its actual exit")
    finite = np.isfinite(result[list(FEATURES)]).all(axis=1)
    if ((result.history_61_valid & ~result.quote_valid).any()
            or not result.eligible.eq(result.history_61_valid & finite).all()
            or not result.supervised_eligible.eq(result.eligible & available).all()):
        raise ValueError("Holdout signal/outcome eligibility is inconsistent")
    counts = result.groupby("signal_session").eligible.transform("sum")
    if (not result.ranking_eligible.eq(counts.ge(40)).all()
            or "eligible_count" in result and not result.eligible_count.eq(counts).all()):
        raise ValueError("Holdout ranking gate must count signal-eligible stocks")
    return result.sort_values(["signal_session", "ticker"]).reset_index(drop=True)


def load_holdout_panel(path):
    root = Path(path)
    converters = {name: lambda value: float(value or "nan") for name in (*FEATURES, "label")}
    frame = pd.read_csv(root / "panel.csv" if root.is_dir() else root, converters=converters)
    for name in ("eligibility_reason", "label_reason"):
        if name in frame:
            frame[name] = frame[name].astype("string").fillna("")
    return validate_holdout_panel(frame)


def load_holdout_calendar(path):
    frame = pd.read_csv(Path(path) / "calendar.csv")
    for column in SESSION_COLUMNS:
        frame[column] = _timestamps(frame[column], column, session=True)
    for column in ("signal_time", "entry_time", "exit_time"):
        frame[column] = _timestamps(frame[column], column)
    return frame


def load_holdout_prices(path):
    root = Path(path) / "snapshot"
    manifest = verify_snapshot(root)
    sessions = trading_schedule(START, END).index
    opens, closes = {}, {}
    for ticker in sorted(manifest["tickers"]):
        grid, _ = session_quotes(read_history(root, ticker), sessions)
        valid_prices = adjusted_prices(grid)
        for target, name in ((opens, "open_adj"), (closes, "close_adj")):
            target[ticker] = valid_prices[name]
    return pd.DataFrame(opens, index=sessions), pd.DataFrame(closes, index=sessions)


def _overlap(development, snapshot):
    """Report revisions; never substitute new historical values into training."""
    prior = verify_snapshot(development)
    records, ticker_audits = [], []
    sessions = trading_schedule(REQUEST_START, START).index
    fields = ("open", "high", "low", "close", "adj_close", "volume", "adjustment_factor", "open_adj", "close_adj")
    for ticker in sorted(prior["tickers"]):
        old, new = read_history(Path(development), ticker), read_history(Path(snapshot), ticker)
        ticker_audits.append(audit_ticker_overlap(ticker, old, new, sessions))
        ticker_audits[-1]["source_evidence"] = {
            "derived_file": f"derived/{ticker}.csv",
            "old_file_sha256": sha256_file(Path(development) / "derived" / f"{ticker}.csv"),
            "new_file_sha256": sha256_file(Path(snapshot) / "derived" / f"{ticker}.csv"),
        }
        old = old.loc[~old.index.duplicated(keep=False)]
        new = new.loc[~new.index.duplicated(keep=False)]
        index = old.index.intersection(new.index)
        for field in fields:
            a, b = old.reindex(index)[field].to_numpy(), new.reindex(index)[field].to_numpy()
            finite = np.isfinite(a) & np.isfinite(b)
            delta = np.abs(a[finite] - b[finite])
            records.append({"ticker": ticker, "field": field, "compared_rows": int(finite.sum()),
                "changed_rows": int(np.sum(delta > 0)), "missingness_changes": int(np.sum(np.isfinite(a) != np.isfinite(b))),
                "old_only_sessions": int(len(old.index.difference(new.index))),
                "max_absolute_difference": float(delta.max()) if len(delta) else None})
    return {"schema_version": 2,
            "policy": "frozen_old_development_for_training; one_consistent_new_snapshot_for_test_features_and_prices",
            "training_inputs_replaced": False, "point_in_time_vendor_history": False,
            "overlap_window": {"start": REQUEST_START, "end_exclusive": START, "calendar": "XNYS",
                               "expected_sessions": len(sessions)}, "tolerances": TOLERANCES,
            "old_snapshot_manifest_sha256": sha256_file(Path(development) / "manifest.json"),
            "new_snapshot_manifest_sha256": sha256_file(Path(snapshot) / "manifest.json"),
            "fields": records, "tickers": ticker_audits,
            "classification_counts": {name: sum(item["classification"] == name for item in ticker_audits)
                                      for name in sorted({item["classification"] for item in ticker_audits})}}


def prepare_holdout(freeze_dir, binding_dir, development_snapshot, output_dir, *, snapshot_dir=None, download=False,
                    access_dir=None):
    """First journal access, then bind one supplied or explicitly downloaded snapshot.

    Exactly one supplied snapshot or explicit ``download=True`` is required.
    Merely omitting the snapshot never authorizes a network request.
    A shared persistent access directory keeps the study's first source fixed
    across repeated bindings and independent refits. Its default is next to the
    original development snapshot; read-only caches can use ``access_dir``.
    """
    from stockrank.reproduction.bundle import publish, copy_tree
    from stockrank.reproduction.freeze import require_frozen_runtime
    if type(download) is not bool or (snapshot_dir is None) != download:
        raise ValueError("Choose exactly one supplied snapshot or explicit download=True")
    contract = _contract(freeze_dir, binding_dir, development_snapshot)
    frozen, binding, freeze_hash, binding_hash, development_hash = contract
    development_root = Path(development_snapshot).resolve()
    output_parent = Path(output_dir).resolve()
    inputs = [Path(freeze_dir).resolve(), Path(binding_dir).resolve(), development_root]
    if snapshot_dir is not None:
        inputs.append(Path(snapshot_dir).resolve())
    if any(output_parent.is_relative_to(path) for path in inputs):
        raise ValueError("Holdout outputs must be outside their immutable input packages")
    registry = Path(access_dir).resolve() if access_dir is not None else (development_root.parent / ".holdout-access").resolve()
    if any(registry.is_relative_to(path) for path in inputs):
        raise ValueError("Holdout access directory must be outside all immutable input packages")
    development = verify_snapshot(development_root)
    source = str(Path(snapshot_dir).resolve()) if snapshot_dir is not None else "download:yfinance"
    if snapshot_dir is None and frozen["origin"] != "market":
        raise ValueError("Synthetic experiments cannot acquire market holdout prices")
    identity = _access_identity(frozen, development_hash)
    with _access_lock(development_root, identity, access_dir=access_dir) as access_root:
        journal = _registry_journal(access_root, binding_dir, contract, source, output_parent)
        operation = journal["bindings"].get(binding_hash)
        if operation is None:
            same_frozen_models = (journal["first_freeze_manifest_sha256"] == freeze_hash
                                  and journal.get("first_model_manifest_sha256") == {
                                      name: binding.get(name + "_models_manifest_sha256") for name in ("mainline", "extension")})
            if journal["events"] and not same_frozen_models and frozen.get("holdout_access_status") == "untouched":
                raise ValueError("Prior test access cannot authorize a new untouched freeze/model study; declare unknown or accessed_exploratory for fixed-snapshot reproduction")
            if journal["events"] and (download or not journal.get("snapshot_manifest_sha256")):
                raise ValueError("A new binding must reuse the first fixed snapshot explicitly; resume unfinished acquisition with its original binding")
            operation = {"freeze_manifest_sha256": freeze_hash, "source": source,
                         "output_parent": str(output_parent), "status": "access_started",
                         "access_mode": "same_snapshot_replay" if journal["events"] else "first_access"}
        elif operation.get("freeze_manifest_sha256") != freeze_hash or operation.get("source") != source:
            raise ValueError("A binding cannot switch its test source or frozen inputs after first access")
        if operation.get("status") == "completed":
            path = Path(operation["artifact"])
            _verify_holdout_payload(path, contract)
            # Persist a migrated legacy history even when no new computation is needed.
            if not (access_root / "journal.json").exists():
                write_json(access_root / "journal.json", journal)
            return path
        target = Path(operation["output_parent"]) / ("holdout-" + binding_hash[:16])
        if target.exists():
            # Publication may have succeeded before the last journal write.
            # This is a historical audit, even after the runtime has changed.
            restored = _verify_holdout_payload(target, contract)
            if restored["source_snapshot_manifest_sha256"] != journal.get("snapshot_manifest_sha256"):
                raise ValueError("Published holdout differs from the access journal's bound snapshot")
            operation.update(status="completed", artifact=str(target))
            journal["bindings"][binding_hash] = operation
            journal["status"] = "completed"
            _event(access_root, journal, "completed", binding_manifest_sha256=binding_hash,
                   artifact_manifest_sha256=sha256_file(target / "manifest.json"))
            return target
        # An unfinished operation may continue only under the code/environment
        # frozen before first access. Historical artifact audits remain separate.
        require_frozen_runtime(frozen)
        journal["bindings"][binding_hash] = operation
        event = "access_started" if not journal["events"] else "replay_started" if operation.get("access_mode") == "same_snapshot_replay" else "resume_started"
        _event(access_root, journal, event, origin=frozen["origin"], supplied_snapshot=snapshot_dir is not None,
               binding_manifest_sha256=binding_hash, freeze_manifest_sha256=freeze_hash)
        try:
            snapshot = Path(snapshot_dir).resolve() if snapshot_dir is not None else _capture_snapshot(access_root, journal, development_root, development)
            snapshot_hash = sha256_file(snapshot / "manifest.json")
            if journal.get("snapshot_manifest_sha256", snapshot_hash) != snapshot_hash:
                raise ValueError("Previously bound holdout snapshot has changed; retries cannot replace it")
            journal["snapshot_manifest_sha256"] = snapshot_hash
            _event(access_root, journal, "snapshot_manifest_observed", snapshot_manifest_sha256=snapshot_hash)
            snapshot_manifest = _snapshot_contract(snapshot, development, frozen["origin"])
            operation["status"] = journal["status"] = "snapshot_bound"
            _event(access_root, journal, "snapshot_bound", snapshot_manifest_sha256=snapshot_hash)
            def build(stage):
                copy_tree(snapshot, stage / "snapshot")
                copy_tree(development_root, stage / "inputs/development_snapshot")
                (stage / "inputs").mkdir(exist_ok=True)
                shutil.copyfile(Path(freeze_dir) / "manifest.json", stage / "inputs/source_freeze_manifest.json")
                shutil.copyfile(Path(binding_dir) / "manifest.json", stage / "inputs/source_binding_manifest.json")
                expected_sources = {"snapshot/manifest.json": snapshot_hash,
                    "inputs/development_snapshot/manifest.json": development_hash,
                    "inputs/source_freeze_manifest.json": freeze_hash,
                    "inputs/source_binding_manifest.json": binding_hash}
                if any(sha256_file(stage / name) != digest for name, digest in expected_sources.items()):
                    raise ValueError("A source manifest changed while the holdout package was retained")
                verify_snapshot(stage / "inputs/development_snapshot")
                panel, weekly, calendar, excluded = _build_panel(stage / "snapshot")
                for name, frame in (("panel", panel), ("weekly_summary", weekly), ("calendar", calendar), ("excluded_windows", excluded)):
                    write_csv(stage / f"{name}.csv", frame)
                write_json(stage / "overlap_audit.json", _overlap(stage / "inputs/development_snapshot", stage / "snapshot"))
                receipt = {**journal, "binding_manifest_sha256": binding_hash, "freeze_manifest_sha256": freeze_hash,
                           "output_parent": operation["output_parent"], "status": "snapshot_bound"}
                write_json(stage / "access_receipt.json", receipt)
                # Acquisition and panel construction can outlive an environment
                # change. Recheck before atomic publication, not only before IO.
                require_frozen_runtime(frozen)
                return {"status": "completed", "origin": frozen["origin"],
                    "holdout_access_status": frozen.get("holdout_access_status"), "holdout_accessed": True,
                    "freeze_manifest_sha256": freeze_hash, "binding_manifest_sha256": binding_hash,
                    "development_snapshot_manifest_sha256": development_hash,
                    "source_snapshot_manifest_sha256": snapshot_hash, "source_snapshot": snapshot_manifest["run_id"],
                    "feature_groups": {key: list(values) for key, values in FEATURE_GROUPS.items()},
                    "rows": len(panel), "weeks": len(calendar), "stocks": len(development["tickers"]),
                    "entry_year_weeks": {str(k): int(v) for k, v in calendar.groupby(calendar.entry_session.dt.year).size().items()},
                    "models_fitted": False, "metrics_computed": False, "access_identity": identity,
                    "access_mode": operation.get("access_mode", "first_access")}
            target = Path(operation["output_parent"]) / ("holdout-" + binding_hash[:16])
            if target.exists():
                # A process can stop after atomic publication and before the
                # journal's final write. Recheck that same artifact, never refetch.
                restored = _verify_holdout_payload(target, contract)
                if restored["source_snapshot_manifest_sha256"] != snapshot_hash:
                    raise ValueError("Published holdout differs from the access journal's bound snapshot")
            else:
                target = publish(operation["output_parent"], "holdout", build, name=target.name)
            operation.update(status="completed", artifact=str(target))
            journal["status"] = "completed"
            _event(access_root, journal, "completed", binding_manifest_sha256=binding_hash,
                   artifact_manifest_sha256=sha256_file(target / "manifest.json"))
            return target
        except BaseException as exc:
            operation["status"] = journal["status"] = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
            _event(access_root, journal, journal["status"], binding_manifest_sha256=binding_hash, error=_error(exc))
            raise


def verify_holdout(freeze_dir, binding_dir, holdout_dir):
    """Rebuild from retained source bytes without downloading, fitting or unsealing anew."""
    return _verify_holdout_payload(holdout_dir, _contract(freeze_dir, binding_dir))


def _verify_holdout_payload(holdout_dir, contract):
    """Internal reuse after this call has already verified the complete parent chain."""
    from stockrank.reproduction.bundle import verify_bundle
    frozen, _, freeze_hash, binding_hash, development_hash = contract
    root = Path(holdout_dir)
    manifest = verify_bundle(root, "holdout")
    for key, expected in (("freeze_manifest_sha256", freeze_hash), ("binding_manifest_sha256", binding_hash),
                          ("development_snapshot_manifest_sha256", development_hash), ("origin", frozen["origin"]),
                          ("holdout_access_status", frozen.get("holdout_access_status")), ("holdout_accessed", True),
                          ("models_fitted", False), ("metrics_computed", False), ("status", "completed")):
        if manifest.get(key) != expected:
            raise ValueError("Holdout binding/status mismatch: " + key)
    for kind, expected in (("freeze", freeze_hash), ("binding", binding_hash)):
        if sha256_file(root / "inputs" / f"source_{kind}_manifest.json") != expected:
            raise ValueError("Holdout source manifest binding changed")
    prior = root / "inputs/development_snapshot"
    if sha256_file(prior / "manifest.json") != development_hash:
        raise ValueError("Retained development prices differ from frozen training source")
    development = verify_snapshot(prior)
    source = _snapshot_contract(root / "snapshot", development, frozen["origin"])
    if sha256_file(root / "snapshot/manifest.json") != manifest.get("source_snapshot_manifest_sha256"):
        raise ValueError("Retained test source changed")
    receipt = read_json(root / "access_receipt.json")
    if (receipt.get("binding_manifest_sha256") != binding_hash or receipt.get("freeze_manifest_sha256") != freeze_hash
            or receipt.get("snapshot_manifest_sha256") != manifest["source_snapshot_manifest_sha256"]
            or receipt.get("status") != "snapshot_bound" or not receipt.get("events")
            or receipt["events"][0].get("event") != "access_started"):
        raise ValueError("Missing pre-access journal or snapshot receipt")
    if receipt.get("schema_version") == 2 or "access_identity" in manifest:
        identity = _access_identity(frozen, development_hash)
        operation = receipt.get("bindings", {}).get(binding_hash, {})
        if (manifest.get("access_identity") != identity or receipt.get("schema_version") != 2
                or receipt.get("access_identity") != identity
                or operation.get("freeze_manifest_sha256") != freeze_hash
                or operation.get("status") != "snapshot_bound"
                or manifest.get("access_mode") != operation.get("access_mode", "first_access")
                or not receipt.get("first_binding_manifest_sha256") or not receipt.get("first_freeze_manifest_sha256")):
            raise ValueError("Holdout receipt does not preserve its stable study access identity")
    panel, weekly, calendar, excluded = _build_panel(root / "snapshot")
    try:
        pd.testing.assert_frame_equal(load_holdout_panel(root), panel, check_dtype=False, atol=1e-13, rtol=1e-13)
        pd.testing.assert_frame_equal(load_holdout_calendar(root), calendar, check_dtype=False)
        for name, expected in (("weekly_summary", weekly), ("excluded_windows", excluded)):
            actual = pd.read_csv(root / f"{name}.csv")
            for column in expected:
                if pd.api.types.is_datetime64_any_dtype(expected[column]):
                    actual[column] = pd.to_datetime(actual[column], utc=getattr(expected[column].dt, "tz", None) is not None)
            pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    except AssertionError as exc:
        raise ValueError("Holdout panel/calendar differs from independent price reconstruction") from exc
    if read_json(root / "overlap_audit.json") != _overlap(prior, root / "snapshot"):
        raise ValueError("Overlap revision audit differs from retained prices")
    if (manifest.get("rows") != len(panel) or manifest.get("weeks") != len(calendar)
            or manifest.get("stocks") != len(source["tickers"])
            or manifest.get("source_snapshot") != source["run_id"]
            or manifest.get("feature_groups") != {k: list(v) for k, v in FEATURE_GROUPS.items()}
            or manifest.get("entry_year_weeks") != {str(k): int(v) for k, v in calendar.groupby(calendar.entry_session.dt.year).size().items()}):
        raise ValueError("Holdout dimensions or feature contract differ")
    return manifest
