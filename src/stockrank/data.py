"""Download explicit date ranges into new, checksummed snapshots."""

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import shutil
import time
from urllib.parse import urlsplit
from uuid import uuid4

from curl_cffi import requests
from curl_cffi.requests.exceptions import RequestException
import pandas as pd
import yfinance as yf

from stockrank.audit import audit_history, normalize_history, render_report
from stockrank.config import DataConfig


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _error(exc: Exception) -> str:
    # Some HTTP errors include URLs with crumb query parameters. Never persist
    # query strings, credentials or HTTP headers as error diagnostics.
    def endpoint(match):
        parsed = urlsplit(match.group())
        return f"{parsed.scheme}://{parsed.hostname}{parsed.path}"
    message = re.sub(r"https?://[^\s'\"<>]+", endpoint, str(exc))
    return f"{type(exc).__name__}: {message[:1000]}".replace("\n", " ")


class RecordingSession(requests.Session):
    """Retain chart bodies only, excluding Yahoo's authentication exchange."""

    def __init__(self, directory: Path):
        ca = (os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
              or os.environ.get("CURL_CA_BUNDLE"))
        super().__init__(impersonate="chrome", verify=ca or True)
        self.directory = directory
        self.records = []
        self.errors = []

    def request(self, method, url, *args, **kwargs):
        try:
            response = super().request(method, url, *args, **kwargs)
        except RequestException as exc:
            self.errors.append(_error(exc))
            raise
        parsed = urlsplit(url)
        if parsed.hostname in {"query1.finance.yahoo.com", "query2.finance.yahoo.com"} and parsed.path.startswith("/v8/finance/chart/"):
            name = f"chart-{len(self.records):03d}.json"
            (self.directory / name).write_bytes(response.content)
            self.records.append({
                "file": name, "host": parsed.hostname, "path": parsed.path,
                "status_code": response.status_code,
            })
        return response


def download_history(ticker: str, config: DataConfig, raw_directory: Path) -> pd.DataFrame:
    with RecordingSession(raw_directory) as session:
        try:
            frame = yf.download(tickers=ticker, session=session, **config.request_parameters())
            if frame is None or frame.empty:
                detail = session.errors[-1] if session.errors else "No daily rows returned; inspect Yahoo access and provider availability"
                raise RuntimeError(detail)
            return frame
        finally:
            _json(raw_directory / "requests.json", {
                "chart_responses": session.records, "request_errors": session.errors,
            })


def _provenance(config: DataConfig) -> dict:
    def git(*args):
        result = subprocess.run(
            ["git", *args], cwd=config.source.parent, capture_output=True, text=True, check=False
        )
        return result.stdout.strip() if result.returncode == 0 else None
    try:
        commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain")
    except FileNotFoundError:
        commit, status = None, None
    package_dir = Path(__file__).parent
    return {
        "git_commit": commit,
        "git_worktree_dirty": status != "" if status is not None else None,
        "python": sys.version,
        "dependencies": dict(sorted(
            (d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
            if d.metadata["Name"]
        )),
        "source_sha256": {p.name: sha256_file(p) for p in sorted(package_dir.glob("*.py"))},
    }


def provider_metadata(directory: Path) -> dict:
    """Retain identification metadata, not live quotes or authentication data."""
    result = {}
    for path in sorted(directory.glob("chart-*.json")):
        try:
            payload = json.loads(path.read_text())
            for chart in payload.get("chart", {}).get("result") or []:
                meta = chart.get("meta", {})
                result.update({key: meta[key] for key in (
                    "symbol", "instrumentType", "currency", "firstTradeDate", "exchangeTimezoneName"
                ) if key in meta})
        except (ValueError, AttributeError):
            continue
    return result


def prepare_data(config: DataConfig, *, fetcher=None, reuse=None, progress=None) -> Path:
    """Save successes and failures; never overwrite an earlier snapshot.

    fetcher is injectable so integration tests can exercise the whole workflow
    offline. A failed or suspicious download is recorded and never reported as
    a successful acquisition.
    """
    # The native Python entry must enforce the same boundary as the YAML loader.
    # Test acquisition has its own frozen-protocol gate and persistent journal.
    if (config.purpose not in {"feasibility", "universe_selection", "development"}
            or pd.Timestamp(config.end) > pd.Timestamp("2024-01-01")):
        raise ValueError("Development acquisition cannot access holdout; use the gated holdout entry")
    acquisition_backend = "yfinance" if fetcher is None else "custom"
    fetcher = download_history if fetcher is None else fetcher
    prior = verify_snapshot(reuse) if reuse else None
    if prior and (prior["request"] != config.request_parameters()
                  or prior["purpose"] != config.purpose
                  or set(prior["tickers"]) != set(config.tickers)
                  or prior["calendar"] != config.calendar
                  or prior["config_sha256"] != sha256_file(config.source)
                  or prior.get("tickers_file_sha256") != (sha256_file(config.tickers_file) if config.tickers_file else None)):
        raise ValueError("Reuse requires identical request, purpose, configuration and tickers")
    synthetic_prior = bool(prior and (
        prior.get("synthetic") is True or str(prior.get("provider", "")).startswith("SYNTHETIC")
        or prior.get("generator")
        or any(item.get("provider_metadata", {}).get("synthetic") is True
               for item in prior["tickers"].values())))
    ticker_origins = [item.get("provider_metadata", {}).get("synthetic") is True
                      for item in prior["tickers"].values()] if prior else []
    if prior and (prior.get("synthetic") is not None and type(prior["synthetic"]) is not bool
                  or synthetic_prior and prior.get("synthetic") is False
                  or any(ticker_origins) and not all(ticker_origins)):
        raise ValueError("Reused snapshot has inconsistent synthetic provenance")
    if synthetic_prior and any("audit" not in item for item in prior["tickers"].values()):
        # A retry fetcher could silently mix real quotes with a mathematical
        # fixture. Regenerate a complete fixture instead of guessing its origin.
        raise ValueError("Cannot retry partial synthetic snapshots; regenerate the synthetic inputs")
    fully_reused = bool(prior and all("audit" in item for item in prior["tickers"].values()))
    if prior:
        prior_backend = prior.get("acquisition_backend", "legacy")
        if fully_reused:
            acquisition_backend = prior_backend
        elif (prior_backend not in {"legacy", acquisition_backend}
              or prior_backend == "legacy" and (
                  prior.get("provider") != "Yahoo Finance via yfinance" or acquisition_backend != "yfinance")):
            acquisition_backend = "mixed"
    provider = (prior.get("provider", "Unknown retained source") if fully_reused
                else "Yahoo Finance via yfinance" if acquisition_backend == "yfinance"
                else "Custom or mixed acquisition backend (origin not established)")
    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    snapshot = config.data_dir / "snapshots" / run_id
    snapshot.mkdir(parents=True, exist_ok=False)
    (snapshot / "derived").mkdir()
    config_copy = snapshot / "config.yaml"
    config_copy.write_bytes(config.source.read_bytes())
    if config.tickers_file:
        (snapshot / "tickers.csv").write_bytes(config.tickers_file.read_bytes())
    cache = config.data_dir / "cache" / "yfinance"
    cache.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(cache))
    manifest = {
        "schema_version": 1, "purpose": config.purpose, "run_id": run_id,
        "created_utc": now.isoformat(), "provider": provider,
        "acquisition_backend": acquisition_backend,
        "request": config.request_parameters(), "calendar": config.calendar,
        "extreme_return_threshold": config.extreme_return_threshold,
        "config_sha256": sha256_file(config_copy),
        "tickers_file_sha256": sha256_file(config.tickers_file) if config.tickers_file else None,
        "reused_snapshot": {"run_id": prior["run_id"], "manifest_sha256": sha256_file(Path(reuse) / "manifest.json")} if prior else None,
        "provenance": _provenance(config), "tickers": {},
        "field_dictionary": {
            "raw/yfinance.csv": "Unmodified yfinance daily table; not an unprocessed exchange feed",
            "raw/chart-*.json": "Provider chart HTTP response bodies; no cookies/headers saved",
            "session": "America/New_York trading date; timestamps in calendar helpers use UTC",
            "adjustment_factor": "Adj Close / Close",
            "open_adj": "Open * adjustment_factor",
            "close_adj": "Close * adjustment_factor",
            "volume": "Provider units, unchanged; never multiplied by the dividend adjustment factor",
        },
    }
    if synthetic_prior:
        for name in ("provider", "generator", "limitations", "field_dictionary"):
            if name in prior:
                manifest[name] = prior[name]
        if not str(manifest["provider"]).startswith("SYNTHETIC"):
            manifest["provider"] = "SYNTHETIC retained input (offline; inherited source provenance)"
        manifest["synthetic"] = True
    for position, ticker in enumerate(config.tickers, 1):
        raw_dir = snapshot / "raw" / ticker
        raw_dir.mkdir(parents=True)
        if prior and "audit" in prior["tickers"][ticker]:
            shutil.copytree(Path(reuse) / "raw" / ticker, raw_dir, dirs_exist_ok=True)
            shutil.copyfile(Path(reuse) / "derived" / f"{ticker}.csv", snapshot / "derived" / f"{ticker}.csv")
            manifest["tickers"][ticker] = prior["tickers"][ticker]
            if progress:
                progress(position, len(config.tickers), ticker, "reused")
            continue
        item = {}
        try:
            raw = fetcher(ticker, config, raw_dir)
            # Preserve the table before validation, including malformed fields.
            raw.to_csv(raw_dir / "yfinance.csv", index_label="Date", float_format="%.17g")
            normalized = normalize_history(raw)
            normalized.to_csv(snapshot / "derived" / f"{ticker}.csv", float_format="%.17g")
            item["audit"] = audit_history(normalized, config)
        except Exception as exc:
            item["error"] = _error(exc)
        item["provider_metadata"] = provider_metadata(raw_dir)
        manifest["tickers"][ticker] = item
        if progress:
            progress(position, len(config.tickers), ticker, "error" if "error" in item else item["audit"]["status"])
        if position < len(config.tickers) and config.request_pause_seconds:
            time.sleep(config.request_pause_seconds)
    if any("error" in item for item in manifest["tickers"].values()):
        manifest["status"] = "download_or_audit_failed"
    elif any(item["audit"]["issues"] for item in manifest["tickers"].values()):
        manifest["status"] = "review_required"
    else:
        manifest["status"] = "checks_passed"
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    report = render_report(manifest)
    if synthetic_prior:
        report = report.split("## Interpretation and remaining work", 1)[0]
        report = report.replace("# Data acquisition audit", "# SYNTHETIC input audit", 1)
        report += "## Synthetic provenance\n\nProvider: " + str(manifest["provider"]) + "\n\n"
        report += "Complete synthetic input reuse; no market data were downloaded.\n\n"
        report += "\n".join("- " + value for value in manifest.get("limitations", [])) + "\n"
    (snapshot / "audit.md").write_text(report)
    manifest["files"] = {
        str(p.relative_to(snapshot)): sha256_file(p)
        for p in sorted(snapshot.rglob("*")) if p.is_file()
    }
    _json(snapshot / "manifest.json", manifest)
    # Read-only artifacts plus digests guard against accidental local changes;
    # this is not a cryptographic signature or a backup service.
    for path in snapshot.rglob("*"):
        if path.is_file():
            path.chmod(0o444)
    return snapshot


def verify_snapshot(snapshot: str | Path) -> dict:
    """Check retained artifact integrity offline, without acquiring new data."""
    root = Path(snapshot).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema_version") != 1 or not manifest.get("files"):
        raise ValueError("Unsupported or incomplete snapshot manifest")
    for relative, expected in manifest["files"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or invalid snapshot file: {relative}")
        if sha256_file(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {relative}")
    return manifest
