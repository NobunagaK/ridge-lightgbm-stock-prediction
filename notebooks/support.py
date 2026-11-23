"""Offline synthetic inputs for exercising the project's existing pipeline."""

from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import yaml

from stockrank.audit import render_report
from stockrank.calendar import trading_schedule
from stockrank.config import load_config
from stockrank.data import _json, prepare_data, sha256_file, verify_snapshot
from stockrank.universe import freeze_universe


PROVIDER = "SYNTHETIC NumPy OHLCV generator (offline; no market data)"
LIMITATIONS = [
    "SYNTHETIC: every security identity and OHLCV observation is fictional and generated locally.",
    "SYNTHETIC: this fixture validates engineering execution, not predictive performance or profitability.",
    "SYNTHETIC: no Yahoo requests, real corporate actions, delistings or market microstructure are simulated.",
]


def _mark_synthetic(snapshot: Path, generator: dict) -> None:
    """Finalize provenance before another artifact records this manifest's hash."""
    manifest = verify_snapshot(snapshot)
    manifest.update(provider=PROVIDER, synthetic=True, generator=generator,
                    limitations=LIMITATIONS)
    manifest["field_dictionary"].update({
        "raw/yfinance.csv": "Generated OHLCV in a compatibility filename; not a yfinance response",
        "raw/chart-*.json": "Generated identification fixtures; not HTTP responses",
        "volume": "Generated synthetic volume, unchanged during normalization",
    })
    for item in manifest["tickers"].values():
        item["provider_metadata"].update(provider=PROVIDER, synthetic=True)
    # Keep the production audit results; replace its vendor-specific interpretation.
    report = render_report(manifest).split("## Interpretation and remaining work", 1)[0]
    report = report.replace("# Data acquisition audit", "# SYNTHETIC input audit", 1)
    report += "## Synthetic provenance\n\nProvider: " + PROVIDER + "\n\n"
    report += "\n".join("- " + value for value in LIMITATIONS) + "\n"
    audit_path, manifest_path = snapshot / "audit.md", snapshot / "manifest.json"
    audit_path.chmod(0o644)
    audit_path.write_text(report, encoding="utf-8")
    manifest["files"]["audit.md"] = sha256_file(audit_path)
    manifest_path.chmod(0o644)
    _json(manifest_path, manifest)
    audit_path.chmod(0o444)
    manifest_path.chmod(0o444)
    verify_snapshot(snapshot)
    if manifest["status"] != "checks_passed":
        raise ValueError(f"Synthetic input audit did not pass: {snapshot}")


def create_synthetic_inputs(output_dir: str | Path) -> dict[str, str]:
    """Create a new 55-candidate/50-stock fixture without downloading any data.

    All files belong to a fresh subdirectory of output_dir. Selection, auditing,
    and downstream panel/fold construction use the normal project functions.
    The source manifest is finalized before build_panel binds and embeds it;
    no downstream caller needs to relabel a panel after it has been published.
    """
    root = Path(output_dir).expanduser().resolve() / (
        "synthetic-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        + "-" + uuid4().hex[:8])
    root.mkdir(parents=True, exist_ok=False)
    (root / "README.md").write_text(
        "# SYNTHETIC engineering inputs\n\n" + "\n".join(LIMITATIONS) + "\n",
        encoding="utf-8")
    generator = {
        "version": 1, "source_sha256": sha256_file(Path(__file__)),
        "randomness": "none; deterministic price/volume formulas indexed from 2015",
        "session_calendar": "XNYS", "start": "2015-01-01", "end_exclusive": "2024-01-01",
    }
    candidates_path, source_path = root / "candidates.csv", root / "candidate_source.json"
    candidates = pd.DataFrame({
        "ticker": [f"SYN{i:03d}" for i in range(55)],
        "issuer_id": [f"SYNTHETIC-ISSUER-{i:03d}" for i in range(55)],
        "security_name": [f"SYNTHETIC COMPANY {i:03d}" for i in range(55)],
        "security_type": "common_stock",
    })
    candidates.to_csv(candidates_path, index=False)
    _json(source_path, {"provider": PROVIDER, "synthetic": True, "generator": generator,
                        "candidates_sha256": sha256_file(candidates_path),
                        "limitations": LIMITATIONS})
    sessions = trading_schedule("2015-01-01", "2024-01-01").index
    time_index = np.arange(len(sessions), dtype=float)

    def fetch(ticker, config, raw_directory):
        number = int(ticker.removeprefix("SYN"))
        if ticker != f"SYN{number:03d}" or not 0 <= number < 55:
            raise ValueError(f"Unknown synthetic ticker: {ticker}")
        phase = number * 0.17
        close = (25 + 1.2 * number) * np.exp(
            0.00018 * time_index + 0.025 * np.sin(time_index / 37 + phase)
            + 0.01 * np.cos(time_index / 11 + number * 0.11))
        opening = close * (1 + 0.0015 * np.sin(time_index * 0.19 + phase))
        volume = np.rint((1_000_000 + number * 30_000)
                         * (1 + 0.08 * np.sin(time_index / 23 + phase)))
        history = pd.DataFrame({
            "Open": opening, "High": np.maximum(opening, close) * 1.005,
            "Low": np.minimum(opening, close) * 0.995, "Close": close,
            "Adj Close": close, "Volume": volume, "Dividends": 0., "Stock Splits": 0.,
        }, index=sessions)
        _json(raw_directory / "chart-000.json", {
            "provider": PROVIDER, "synthetic": True,
            "chart": {"result": [{"meta": {
                "symbol": ticker, "instrumentType": "EQUITY", "currency": "USD",
                "exchangeTimezoneName": "America/New_York",
            }}]},
        })
        return history.loc[(history.index >= pd.Timestamp(config.start))
                           & (history.index < pd.Timestamp(config.end))].copy()

    def config_file(name, purpose, tickers_file, end):
        path = root / name
        path.write_text(yaml.safe_dump({
            "purpose": purpose,
            "data": {"tickers_file": tickers_file, "start": "2015-01-01", "end": end,
                     "calendar": "XNYS", "timeout_seconds": 10, "request_pause_seconds": 0},
            "storage": {"data_dir": "data"}, "audit": {"extreme_return_threshold": 0.5},
        }, sort_keys=False), encoding="utf-8")
        return path

    selection_config = config_file("selection.yaml", "universe_selection", "candidates.csv", "2016-01-01")
    selection_snapshot = prepare_data(load_config(selection_config), fetcher=fetch)
    _mark_synthetic(selection_snapshot, generator)
    universe_path = freeze_universe(selection_snapshot, candidates_path, source_path, root)
    metadata_path = root / "universe_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.update(provider=PROVIDER, synthetic=True, limitations=LIMITATIONS + [
        "Screening applies production qualification/liquidity rules to fictional mathematical inputs."])
    metadata["liquidity"] = "median(synthetic Close * synthetic Volume) over valid 2015 sessions"
    _json(metadata_path, metadata)
    development_config = config_file("development.yaml", "development", "universe.csv", "2024-01-01")
    snapshot = prepare_data(load_config(development_config), fetcher=fetch)
    _mark_synthetic(snapshot, generator)
    return {name: str(path) for name, path in {
        "run_dir": root, "snapshot": snapshot, "universe": universe_path,
        "metadata": metadata_path, "selection_snapshot": selection_snapshot,
        "candidates": candidates_path, "selection": root / "universe_selection.csv",
        "source": source_path, "selection_config": selection_config,
        "development_config": development_config,
    }.items()}
