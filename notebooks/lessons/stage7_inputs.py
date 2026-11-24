"""Continue the stage-6 fictional OHLCV source through the entire test interval.

This helper generates prices only. It never invents a completed validation,
model, freeze or test record; those artifacts require their actual native APIs.
"""

from datetime import date
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from notebooks.support import LIMITATIONS, PROVIDER
from stockrank.audit import FIELD_MAP, audit_history, normalize_history
from stockrank.calendar import trading_schedule
from stockrank.config import DataConfig
from stockrank.data import sha256_file, verify_snapshot
from stockrank.panel import _snapshot_kind
from stockrank.posttraining.artifacts import read_json, write_json


def create_holdout_snapshot(development_snapshot, output_dir):
    """Generate/cache a real same-source full 2015–2025 synthetic snapshot.

    Prior rows are retained rather than replaced. The 2024–2025 continuation
    uses the original formula's absolute session index and security phase.
    Existing successful caches are verified and returned without any fitting.
    """
    prior_root, target = Path(development_snapshot).resolve(), Path(output_dir).resolve()
    prior = verify_snapshot(prior_root)
    prior_hash = sha256_file(prior_root / "manifest.json")
    if (_snapshot_kind(prior) != "synthetic" or prior.get("purpose") != "development"
            or prior.get("generator", {}).get("randomness") != "none; deterministic price/volume formulas indexed from 2015"
            or prior.get("request", {}).get("start") != "2015-01-01"
            or prior.get("request", {}).get("end") != "2024-01-01"
            or len(prior.get("tickers", {})) != 50):
        raise ValueError("Stage-7 teaching requires the actual stage-6 synthetic OHLCV source")
    if (target / "manifest.json").exists():
        manifest = verify_snapshot(target)
        if (manifest.get("purpose") != "holdout_snapshot" or manifest.get("synthetic") is not True
                or manifest.get("development_snapshot_manifest_sha256") != prior_hash
                or manifest.get("generator", {}).get("continuation_source_sha256") != sha256_file(Path(__file__))):
            raise ValueError("Cached teaching continuation has another source or recipe")
        return target
    target.mkdir(parents=True, exist_ok=False)
    (target / "derived").mkdir()
    shutil.copyfile(prior_root / "tickers.csv", target / "tickers.csv")
    config = DataConfig(target / "config.json", tuple(sorted(prior["tickers"])),
                        date(2015, 1, 1), date(2026, 1, 1), "XNYS", 30., target, .5,
                        "holdout_snapshot", target / "tickers.csv")
    write_json(config.source, {"purpose": config.purpose, "request": config.request_parameters(),
                               "development_snapshot_manifest_sha256": prior_hash})
    sessions = trading_schedule("2015-01-01", "2026-01-01").index
    time_index = np.arange(len(sessions), dtype=float)
    future = sessions >= pd.Timestamp("2024-01-01")
    tickers = {}
    for ticker in config.tickers:
        number = int(ticker.removeprefix("SYN"))
        if ticker != f"SYN{number:03d}" or not 0 <= number < 55:
            raise ValueError("Cannot extend an unknown synthetic identity")
        phase = number * .17
        close = (25 + 1.2 * number) * np.exp(.00018 * time_index
            + .025 * np.sin(time_index / 37 + phase) + .01 * np.cos(time_index / 11 + number * .11))
        opening = close * (1 + .0015 * np.sin(time_index * .19 + phase))
        volume = np.rint((1_000_000 + number * 30_000) * (1 + .08 * np.sin(time_index / 23 + phase)))
        continuation = pd.DataFrame({"Open": opening, "High": np.maximum(opening, close) * 1.005,
            "Low": np.minimum(opening, close) * .995, "Close": close, "Adj Close": close,
            "Volume": volume, "Dividends": 0., "Stock Splits": 0.}, index=sessions).loc[future]
        previous_raw = pd.read_csv(prior_root / "raw" / ticker / "yfinance.csv", index_col=0,
            parse_dates=True, converters={name: lambda value: float(value or "nan") for name in FIELD_MAP})
        raw = pd.concat([previous_raw, continuation])
        previous = pd.read_csv(prior_root / "derived" / f"{ticker}.csv", index_col=0,
            parse_dates=True, converters={name: lambda value: float(value or "nan") for name in
                (*FIELD_MAP.values(), "adjustment_factor", "open_adj", "close_adj")})
        normalized = pd.concat([previous, normalize_history(continuation)])
        raw_dir = target / "raw" / ticker
        raw_dir.mkdir(parents=True)
        raw.to_csv(raw_dir / "yfinance.csv", index_label="Date", float_format="%.17g")
        normalized.to_csv(target / "derived" / f"{ticker}.csv", index_label="session", float_format="%.17g")
        write_json(raw_dir / "generator.json", {"provider": PROVIDER, "synthetic": True,
            "source_sha256": sha256_file(Path(__file__)), "prior_raw_sha256": sha256_file(prior_root / "raw" / ticker / "yfinance.csv")})
        tickers[ticker] = {"audit": audit_history(normalized, config),
                          "provider_metadata": {"symbol": ticker, "synthetic": True, "provider": PROVIDER}}
    manifest = {"schema_version": 1, "purpose": config.purpose,
        "run_id": "synthetic-holdout-" + prior_hash[:20], "provider": PROVIDER, "synthetic": True,
        "acquisition_backend": "custom", "calendar": "XNYS", "request": config.request_parameters(),
        "config_sha256": sha256_file(config.source), "tickers_file_sha256": prior["tickers_file_sha256"],
        "development_snapshot_manifest_sha256": prior_hash,
        "generator": {**prior["generator"], "end_exclusive": "2026-01-01",
                      "continuation_source_sha256": sha256_file(Path(__file__))},
        "limitations": LIMITATIONS, "tickers": tickers,
        "status": "review_required" if any(item["audit"]["issues"] for item in tickers.values()) else "checks_passed",
        "files": {p.relative_to(target).as_posix(): sha256_file(p) for p in sorted(target.rglob("*")) if p.is_file()}}
    write_json(target / "manifest.json", manifest)
    for path in target.rglob("*"):
        if path.is_file():
            path.chmod(0o444)
    verify_snapshot(target)
    return target
