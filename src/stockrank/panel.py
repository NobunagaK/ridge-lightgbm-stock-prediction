"""Weekly feature/label panels with independent signal and outcome masks."""

from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from stockrank.calendar import trading_schedule, weekly_windows
from stockrank.data import _json, sha256_file, verify_snapshot
from stockrank.features import FEATURES, FEATURE_GROUPS, daily_features, session_quotes
from stockrank.labels import opening_returns
from stockrank.universe import load_candidates, read_history


def weekly_panel(histories: dict[str, pd.DataFrame], start="2015-01-01", end="2024-01-01",
                 *, min_stocks=40) -> tuple[pd.DataFrame, pd.DataFrame]:
    """No model fitting, filling, future-dependent eligibility or stock replacement."""
    if not histories or pd.Timestamp(end) > pd.Timestamp("2024-01-01"):
        raise ValueError("Development panel requires histories and a sealed 2024–2025 holdout")
    sessions = trading_schedule(start, end).index
    windows = weekly_windows(start, end)
    windows = windows.loc[(windows["entry_session"] >= pd.Timestamp("2016-01-01"))
                          & (windows["entry_session"] < pd.Timestamp(end))].reset_index(drop=True)
    pieces = []
    for ticker, history in sorted(histories.items()):
        features = daily_features(history, sessions)
        grid, _ = session_quotes(history, sessions)
        # Labels need an unambiguous valid adjusted open, not future volume/features.
        prices = grid[["open", "close", "adj_close", "open_adj"]]
        valid_open = np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1)
        valid_open &= np.isclose(grid["open_adj"], grid["open"] * grid["adj_close"] / grid["close"], rtol=1e-10, atol=1e-12)
        adjusted_open = grid["open_adj"].where(valid_open)
        rows = opening_returns(adjusted_open, windows)
        signal_features = features.reindex(windows["signal_session"]).reset_index(drop=True)
        rows = pd.concat([rows, signal_features], axis=1)
        rows.insert(0, "ticker", ticker)
        rows["feature_time_max"] = rows["signal_time"]
        rows["label_maturity_time"] = rows["exit_time"]
        rows["label_available"] = rows["label"].notna()
        rows["label_available_time"] = rows["exit_time"].where(rows["label_available"])
        entry_valid = adjusted_open.reindex(windows["entry_session"]).notna().to_numpy()
        exit_valid = adjusted_open.reindex(windows["exit_session"]).notna().to_numpy()
        reasons = np.select([
            rows["exit_session"] >= pd.Timestamp(end), ~entry_valid & ~exit_valid,
            ~entry_valid, ~exit_valid,
        ], ["exit_outside_development", "missing_or_invalid_entry_and_exit_open",
            "missing_or_invalid_entry_open", "missing_or_invalid_exit_open"], default="")
        rows["label_reason"] = reasons
        pieces.append(rows)
    panel = pd.concat(pieces, ignore_index=True)
    weekly = panel.groupby("signal_session", sort=True).agg(
        signal_time=("signal_time", "first"), entry_time=("entry_time", "first"),
        exit_time=("exit_time", "first"), universe_count=("ticker", "size"),
        eligible_count=("eligible", "sum"), label_available_count=("label_available", "sum"),
    )
    weekly["ranking_eligible"] = weekly["eligible_count"].ge(min_stocks)
    panel = panel.join(weekly[["eligible_count", "ranking_eligible"]], on="signal_session")
    panel["supervised_eligible"] = panel["eligible"] & panel["label_available"]
    return panel.sort_values(["signal_session", "ticker"]).reset_index(drop=True), weekly.reset_index()


def build_panel(snapshot, universe_path, metadata_path, output_dir) -> Path:
    """Verify inputs, then persist a fresh immutable panel and compact audit."""
    root, universe_path, metadata_path = Path(snapshot), Path(universe_path), Path(metadata_path)
    manifest = verify_snapshot(root)
    universe = load_candidates(universe_path)
    metadata = json.loads(metadata_path.read_text())
    digest = sha256_file(universe_path)
    if (len(universe) != 50 or universe["issuer_id"].duplicated().any()
            or digest != metadata.get("universe_sha256") or metadata.get("selection_year") != 2015):
        raise ValueError("Expected a verified, frozen 50-issuer universe selected in 2015")
    if (manifest["purpose"] != "development" or manifest["request"]["start"] != "2015-01-01"
            or manifest["request"]["end"] != "2024-01-01" or manifest["calendar"] != "XNYS"
            or manifest.get("tickers_file_sha256") != digest
            or set(manifest["tickers"]) != set(universe["ticker"])):
        raise ValueError("Development snapshot must match the frozen universe and 2015–2023 range")
    failed = [ticker for ticker, item in manifest["tickers"].items() if "error" in item]
    if failed:
        raise ValueError(f"Unresolved development downloads: {failed}; retry without replacing stocks")
    histories = {ticker: read_history(root, ticker) for ticker in universe["ticker"]}
    panel, weekly = weekly_panel(histories)
    now = datetime.now(timezone.utc)
    output = Path(output_dir) / (now.strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    panel.to_csv(output / "panel.csv", index=False, float_format="%.17g")
    weekly.to_csv(output / "weekly_summary.csv", index=False)
    (output / "universe.csv").write_bytes(universe_path.read_bytes())
    (output / "universe_metadata.json").write_bytes(metadata_path.read_bytes())
    audit = {
        "rows": len(panel), "weeks": len(weekly), "stocks": len(universe),
        "signal_eligible_rows": int(panel["eligible"].sum()),
        "label_available_rows": int(panel["label_available"].sum()),
        "supervised_eligible_rows": int(panel["supervised_eligible"].sum()),
        "weeks_below_40": int((weekly["eligible_count"] < 40).sum()),
        "minimum_weekly_eligible": int(weekly["eligible_count"].min()),
        "eligibility_reasons": {str(k): int(v) for k, v in panel.loc[~panel["eligible"], "eligibility_reason"].value_counts().items()},
        "missing_label_reasons": {str(k): int(v) for k, v in panel.loc[~panel["label_available"], "label_reason"].value_counts().items()},
        "first_signal": str(panel["signal_session"].min().date()),
        "last_signal": str(panel["signal_session"].max().date()),
        "status": "review_required" if manifest["status"] != "checks_passed" else "checks_passed",
    }
    _json(output / "audit.json", audit)
    (output / "audit.md").write_text(
        "# Development panel audit\n\n" + "\n".join(f"- {k}: {v}" for k, v in audit.items())
        + "\n\nAll rows are retained. Signal eligibility uses 61 sessions and all 15 finite features. "
        "The 40-stock threshold does not use future labels. Missing labels are never imputed. "
        "Training must additionally require label_available_time before each fit boundary. "
        "No training/backtest or 2024–2025 price acquisition was performed. "
        "Retrospective candidates and vendor-adjusted historical prices are not point-in-time data.\n")
    result = {
        "schema_version": 1, "purpose": "development_panel", "created_utc": now.isoformat(),
        "source_snapshot": manifest["run_id"], "source_manifest_sha256": sha256_file(root / "manifest.json"),
        "universe_sha256": digest, "feature_groups": FEATURE_GROUPS,
        "feature_count": len(FEATURES), "shared_history_sessions": 61,
        "volatility_ddof": 1, "minimum_weekly_eligible": 40,
        "feature_time_max_semantics": "Latest permitted source session close; vendor adjustments remain retrospective",
        "source_sha256": {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "audit": audit,
        "files": {p.name: sha256_file(p) for p in sorted(output.iterdir()) if p.is_file()},
    }
    _json(output / "manifest.json", result)
    for path in output.iterdir():
        path.chmod(0o444)
    return output


def verify_panel(path) -> dict:
    manifest = verify_snapshot(path)
    if manifest.get("purpose") != "development_panel":
        raise ValueError("Not a development panel")
    return manifest
