"""Bind verified development predictions to the exact daily-price snapshot.

The calendar is fixed independently of prediction availability. A missing
cross-section cannot silently become a low-eligibility cash week.
"""

from pathlib import Path, PurePosixPath
import re

import numpy as np
import pandas as pd

from stockrank.calendar import trading_schedule, weekly_windows
from stockrank.data import sha256_file, verify_snapshot
from stockrank.evaluation.adapters import EvaluationInput, load_evaluation_input
from stockrank.evaluation.runner import _source_inventory
from stockrank.panel import SOURCE_MANIFEST_NAME, resolve_panel_provenance
from stockrank.persistence import _read_json


_WINDOW_COLUMNS = ["signal_session", "entry_session", "exit_session"]
_HOLDOUT = pd.Timestamp("2024-01-01")
_SYMBOL = re.compile(r"[A-Z][A-Z0-9.-]{0,14}")


def _registered(root, manifest, relative):
    """Reject aliases and symlink parents before reading a registered payload."""
    if (not isinstance(relative, str) or PurePosixPath(relative).is_absolute()
            or ".." in PurePosixPath(relative).parts
            or PurePosixPath(relative).as_posix() != relative
            or relative not in manifest.get("files", {})):
        raise ValueError("Backtest input must be an ordinary registered relative path")
    target = root / relative
    if (not target.resolve().is_relative_to(root) or not target.is_file()
            or any(p.is_symlink() for p in (target, *target.parents) if p != root.parent)):
        raise ValueError("Backtest input path escapes its artifact or follows a symlink")
    digest = manifest["files"][relative]
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("Backtest input has an invalid SHA-256 inventory")
    return target


def _snapshot_header(root):
    """Inspect declarations and paths before hashing or parsing daily prices."""
    if (root / "manifest.json").is_symlink():
        raise ValueError("Snapshot manifest must not be a symlink")
    manifest = _read_json(root / "manifest.json")
    if (manifest.get("schema_version") != 1 or manifest.get("purpose") != "development"
            or manifest.get("request", {}).get("start") != "2015-01-01"
            or manifest.get("request", {}).get("end") != "2024-01-01"
            or manifest.get("calendar") != "XNYS"
            or manifest.get("status") not in {"checks_passed", "review_required"}):
        raise ValueError("Backtest requires a development-only 2015–2023 XNYS snapshot")
    if not isinstance(manifest.get("run_id"), str) or not manifest["run_id"].strip():
        raise ValueError("Daily snapshot requires a nonempty source run_id")
    tickers = manifest.get("tickers")
    if (not isinstance(tickers, dict) or not tickers
            or any(not isinstance(t, str) or _SYMBOL.fullmatch(t) is None for t in tickers)
            or any(not isinstance(item, dict) or "error" in item for item in tickers.values())):
        raise ValueError("Snapshot must register a complete, safe ticker universe without download errors")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files or "manifest.json" in files:
        raise ValueError("Snapshot requires a registered file inventory")
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("Snapshot may only retain local regular files")
        if path.is_file() and path != root / "manifest.json":
            actual.add(path.relative_to(root).as_posix())
    if actual != set(files):
        raise ValueError("Snapshot file inventory differs from disk")
    for relative in files:
        _registered(root, manifest, relative)
    for ticker in tickers:
        _registered(root, manifest, f"derived/{ticker}.csv")
    return manifest


def _date(value, name):
    if not isinstance(value, str) or re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) is None:
        raise ValueError(f"{name} must be an explicit ISO calendar date")
    try:
        return pd.Timestamp(value)
    except ValueError as error:
        raise ValueError(f"Invalid {name}") from error


def _scope(snapshot, origin, purpose):
    start = pd.Timestamp("2016-01-01" if purpose == "in_sample" else "2020-01-01")
    end, declared = _HOLDOUT, snapshot.get("backtest_teaching_window")
    if declared is None:
        return start, end, "full_registered_development_domain"
    if (origin != "synthetic" or not isinstance(declared, dict)
            or set(declared) != {"entry_start", "entry_end_exclusive"}):
        raise ValueError("A teaching window requires synthetic provenance and explicit start/end fields")
    teaching_start = _date(declared["entry_start"], "entry_start")
    teaching_end = _date(declared["entry_end_exclusive"], "entry_end_exclusive")
    if not pd.Timestamp("2016-01-01") <= teaching_start < teaching_end <= _HOLDOUT:
        raise ValueError("Teaching window must remain inside the development domain")
    if teaching_end <= start:
        raise ValueError("Teaching window does not overlap the requested evaluation purpose")
    return max(start, teaching_start), teaching_end, "synthetic_declared_window"


def _sessions(path, expected):
    # Read dates alone first. A wrongly extended daily table is refused before
    # its numeric prices are parsed or included in an integrity replay.
    dates = pd.read_csv(path, usecols=["session"], dtype=str).session
    if dates.empty or not dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Daily-price sessions must be nonempty ISO trading dates")
    index = pd.DatetimeIndex(pd.to_datetime(dates, errors="raise"), name="session")
    if ((index < pd.Timestamp("2015-01-01")).any() or (index >= _HOLDOUT).any()
            or not index.isin(expected).all()):
        raise ValueError("Daily-price sessions escape the sealed development XNYS calendar")
    return index


def _prices(root, snapshot, tickers, scope_start, scope_end):
    calendar = trading_schedule("2015-01-01", "2024-01-01").index
    paths = {ticker: _registered(root, snapshot, f"derived/{ticker}.csv") for ticker in tickers}
    dates = {ticker: _sessions(path, calendar) for ticker, path in paths.items()}
    # Verify every retained byte only after the declared range and derived
    # session domain are checked. Integrity is not a claim of vendor accuracy.
    if verify_snapshot(root) != snapshot:
        raise ValueError("Snapshot manifest changed during verification")
    sessions = trading_schedule(scope_start, scope_end).index.rename("session")
    opens = pd.DataFrame(index=sessions, columns=tickers, dtype=float)
    closes = opens.copy()
    diagnostics = {}
    for ticker, path in paths.items():
        frame = pd.read_csv(path, usecols=["session", "open_adj", "close_adj"],
                            converters={name: lambda value: float(value or "nan")
                                        for name in ("open_adj", "close_adj")})
        if not pd.DatetimeIndex(pd.to_datetime(frame.session)).equals(dates[ticker]):
            raise ValueError("Daily-price sessions changed while reading the snapshot")
        frame = frame.set_index(dates[ticker])[["open_adj", "close_adj"]]
        ambiguous = frame.index.duplicated(keep=False)
        usable = frame.loc[~ambiguous].copy()
        valid = np.isfinite(usable) & usable.gt(0)
        usable = usable.where(valid).reindex(sessions)
        opens[ticker], closes[ticker] = usable.open_adj, usable.close_adj
        diagnostics[ticker] = {
            "source_rows": len(frame), "ambiguous_duplicate_rows": int(ambiguous.sum()),
            "missing_or_invalid_open_sessions": int(usable.open_adj.isna().sum()),
            "missing_or_invalid_close_sessions": int(usable.close_adj.isna().sum()),
        }
    return opens, closes, diagnostics


def _windows(inputs, source_kind, start, end, tickers):
    expected = weekly_windows("2015-12-01", "2024-01-01")
    first = pd.Timestamp("2016-01-01" if source_kind == "predictions" else "2020-01-01")
    expected = expected.loc[expected.entry_session.ge(first) & expected.entry_session.lt(_HOLDOUT)]
    panel = inputs.panel
    if panel.empty or not {"ticker", "signal_session", "entry_session", "exit_session", "row_id"} <= set(panel):
        raise ValueError("Backtest requires the complete original panel cross-sections")
    lookup = expected.set_index("signal_session")
    for signal, rows in panel.groupby("signal_session", sort=False):
        if len(rows) != len(tickers) or set(rows.ticker) != set(tickers) or rows.ticker.duplicated().any():
            raise ValueError("Incomplete registered ticker cross-section; missing rows are not ineligible stocks")
        if signal not in lookup.index or any(not rows[column].eq(lookup.loc[signal, column]).all()
                                            for column in ("entry_session", "exit_session")):
            raise ValueError("Panel weekly holding windows disagree with the independent XNYS calendar")
    segments = {"in_sample": (first, _HOLDOUT)} if source_kind == "predictions" else {
        f"V{i + 1}": (pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01"))
        for i, year in enumerate(range(2020, 2024))}
    frames, records = {}, {}
    present = set(panel.signal_session)
    for segment, (segment_start, segment_end) in segments.items():
        full = expected.loc[expected.entry_session.ge(segment_start) & expected.entry_session.lt(segment_end)]
        declared = full.loc[full.entry_session.ge(start) & full.entry_session.lt(end)]
        complete = declared.exit_session.lt(min(segment_end, end))
        windows = declared.loc[complete, _WINDOW_COLUMNS].reset_index(drop=True)
        excluded = declared.loc[~complete, _WINDOW_COLUMNS]
        absent = windows.loc[~windows.signal_session.isin(present), "signal_session"]
        frames[segment] = windows
        records[segment] = {
            "entry_year": None if source_kind == "predictions" else segment_start.year,
            "registered_weeks": len(full), "declared_window_weeks": len(declared),
            "complete_holding_weeks": len(windows),
            "excluded_boundary_weeks": [{**{c: row[c].date().isoformat() for c in _WINDOW_COLUMNS},
                                         "reason": "exit_outside_segment_or_declared_window"}
                                        for _, row in excluded.iterrows()],
            "missing_prediction_weeks": [date.date().isoformat() for date in absent],
            "status": ("outside_declared_teaching_window" if declared.empty else
                       "no_complete_holding_weeks" if windows.empty else
                       "missing_prediction_weeks" if len(absent) else "complete"),
        }
    return frames, records


def _check_labels(panel, opens):
    """Compare observable saved outcomes without filling deliberately masked labels."""
    if not {"label", "label_available"} <= set(panel):
        raise ValueError("Backtest source panel must retain independent outcome availability")
    observed = panel.loc[panel.label_available & panel.entry_session.isin(opens.index)
                         & panel.exit_session.isin(opens.index)]
    if observed.empty:
        return 0
    entry = opens.to_numpy()[opens.index.get_indexer(observed.entry_session),
                             opens.columns.get_indexer(observed.ticker)]
    exit_ = opens.to_numpy()[opens.index.get_indexer(observed.exit_session),
                             opens.columns.get_indexer(observed.ticker)]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        returns = exit_ / entry - 1
    if (not np.isfinite(returns).all()
            or not np.allclose(returns, observed.label.to_numpy(dtype=float), rtol=1e-12, atol=1e-12)):
        raise ValueError("Saved available labels disagree with the bound adjusted opening prices")
    return len(observed)


def preflight_binding(family, source_kind, source_dir, snapshot_dir):
    """Check manifest-only binding before copying or hashing raw daily payloads.

    Directory inventories are inspected for unsafe paths, but the only payload
    bytes read here are manifests. Price-session guards and full file hashes
    belong to ``load_inputs`` after this declaration-level boundary has passed.
    """
    source, snapshot_root = (Path(path).expanduser().resolve() for path in (source_dir, snapshot_dir))
    source_manifest = _source_inventory(source, family, source_kind)
    snapshot = _snapshot_header(snapshot_root)
    prefix = "inputs/folds/" if (family, source_kind) == ("mainline", "validation") else "inputs/"
    panel_path = _registered(source, source_manifest, prefix + "source_panel_manifest.json")
    if sha256_file(panel_path) != source_manifest["files"][prefix + "source_panel_manifest.json"]:
        raise ValueError("Retained panel manifest SHA-256 differs from its source inventory")
    panel_manifest = _read_json(panel_path)
    digest = sha256_file(snapshot_root / "manifest.json")
    resolved = resolve_panel_provenance(panel_manifest, source_manifest=snapshot, source_digest=digest)
    origin = resolved["data_origin"]["kind"]
    if origin not in {"synthetic", "market", "unknown"}:
        raise ValueError("Unsupported source-origin declaration")
    retained = prefix + SOURCE_MANIFEST_NAME
    if retained in source_manifest["files"]:
        if sha256_file(_registered(source, source_manifest, retained)) != digest:
            raise ValueError("Supplied snapshot differs from the exact retained source manifest")
    if len(snapshot["tickers"]) != 50:
        raise ValueError("Production backtest requires the registered 50-stock universe")
    universe_digest = panel_manifest.get("universe_sha256")
    if (not isinstance(universe_digest, str) or re.fullmatch(r"[0-9a-f]{64}", universe_digest) is None
            or universe_digest != snapshot.get("tickers_file_sha256")):
        raise ValueError("Panel and price snapshot must bind the exact frozen universe")
    _scope(snapshot, origin, "in_sample" if source_kind == "predictions" else "development_validation")
    return source_manifest, snapshot, panel_manifest, digest, origin


def load_inputs(family, source_kind, source_dir, snapshot_dir):
    """Load source evidence, independent segment windows and frozen adjusted prices.

    V1–V4 are independent accounts; a frozen-development package is one in-sample
    account. Short synthetic domains must be declared in the source snapshot
    before its SHA is bound by the panel. Missing whole weeks remain visible in
    the returned windows; the account engine must not concatenate over them.
    """
    source, snapshot_root = (Path(path).expanduser().resolve() for path in (source_dir, snapshot_dir))
    source_manifest, snapshot, panel_manifest, digest, origin = preflight_binding(
        family, source_kind, source, snapshot_root)
    prefix = "inputs/folds/" if (family, source_kind) == ("mainline", "validation") else "inputs/"
    panel_path = _registered(source, source_manifest, prefix + "source_panel_manifest.json")
    inputs = load_evaluation_input(family, source_kind, source)
    if inputs.origin not in {origin, "unknown"}:
        raise ValueError("Evaluation source and price snapshot have conflicting origins")
    # Explicit same-hash snapshot can resolve old packages whose panel retained
    # its source SHA/run_id but did not embed the manifest. Never rewrite them.
    inputs = EvaluationInput(inputs.panel, inputs.predictions, inputs.calendar, inputs.purpose,
                             origin, {**inputs.provenance, "backtest_bound_snapshot_origin": origin})
    tickers = sorted(snapshot["tickers"])
    universe_digest = panel_manifest["universe_sha256"]
    start, end, scope = _scope(snapshot, origin, inputs.purpose)
    windows, segments = _windows(inputs, source_kind, start, end, tickers)
    opens, closes, price_status = _prices(snapshot_root, snapshot, tickers, start, end)
    checked_labels = _check_labels(inputs.panel, opens)
    metadata = {
        "schema_version": 1, "family": family, "source_kind": source_kind,
        "purpose": inputs.purpose, "origin": origin, "coverage_scope": scope,
        "entry_start": start.date().isoformat(), "entry_end_exclusive": end.date().isoformat(),
        "teaching_window": snapshot.get("backtest_teaching_window"),
        "source_manifest_sha256": sha256_file(source / "manifest.json"),
        "source_panel_manifest_sha256": sha256_file(panel_path),
        "snapshot_manifest_sha256": digest, "snapshot_run_id": snapshot["run_id"],
        "universe_sha256": universe_digest, "tickers": tickers,
        "snapshot_status": snapshot["status"], "price_status": price_status,
        "checked_available_labels": checked_labels, "segments": segments,
        "price_basis": "open_adj and close_adj; adjustment applied once by the frozen snapshot",
        "holdout_accessed": False, "models_fitted": False,
    }
    return inputs, windows, opens, closes, metadata
