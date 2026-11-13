"""Explicit acquisition boundaries for feasibility, selection and development."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import math
import re
import csv

import yaml


@dataclass(frozen=True)
class DataConfig:
    source: Path
    tickers: tuple[str, ...]
    start: date
    end: date
    calendar: str
    timeout_seconds: float
    data_dir: Path
    extreme_return_threshold: float
    purpose: str = "feasibility"
    tickers_file: Path | None = None
    request_pause_seconds: float = 0.0

    def request_parameters(self) -> dict:
        # These choices are protocol decisions, not yfinance defaults.
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "interval": "1d",
            "auto_adjust": False,
            "back_adjust": False,
            "actions": True,
            "repair": False,
            "keepna": True,
            "prepost": False,
            "rounding": False,
            "threads": False,
            "progress": False,
            "ignore_tz": True,
            "multi_level_index": False,
            "timeout": self.timeout_seconds,
        }


def _keys(value: dict, allowed: set[str], name: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    extra = value.keys() - allowed
    if extra:
        raise ValueError(f"Unknown {name} settings: {sorted(extra)}")


def load_config(path: str | Path) -> DataConfig:
    source = Path(path).resolve()
    try:
        document = yaml.safe_load(source.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML configuration: {exc}") from exc
    _keys(document, {"purpose", "data", "storage", "audit"}, "config")
    purpose = document.get("purpose")
    if purpose not in {"feasibility", "universe_selection", "development"}:
        raise ValueError("purpose must be feasibility, universe_selection or development")
    try:
        data, storage, audit = document["data"], document["storage"], document["audit"]
        _keys(data, {"tickers", "tickers_file", "start", "end", "calendar", "timeout_seconds", "request_pause_seconds"}, "data")
        _keys(storage, {"data_dir"}, "storage")
        _keys(audit, {"extreme_return_threshold"}, "audit")
        if ("tickers" in data) == ("tickers_file" in data):
            raise ValueError("Specify exactly one of tickers or tickers_file")
        tickers_file = None
        if "tickers_file" in data:
            tickers_file = (source.parent / data["tickers_file"]).resolve()
            with tickers_file.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            symbols = [row.get("ticker") for row in rows]
        else:
            symbols = data["tickers"]
        if not isinstance(symbols, list) or not symbols or not all(
            isinstance(s, str) and re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", s)
            for s in symbols
        ):
            raise ValueError("tickers must be a nonempty list of uppercase Yahoo symbols")
        if len(set(symbols)) != len(symbols):
            raise ValueError("Duplicate tickers are not allowed")
        start, end = date.fromisoformat(str(data["start"])), date.fromisoformat(str(data["end"]))
        if not start < end:
            raise ValueError("start must precede the exclusive end")
        if end > date(2024, 1, 1):
            raise ValueError("Acquisition does not access the 2024–2025 holdout")
        if purpose == "universe_selection" and (start, end) != (date(2015, 1, 1), date(2016, 1, 1)):
            raise ValueError("Universe selection must request only the 2015 calendar year")
        if purpose == "development" and (start, end) != (date(2015, 1, 1), date(2024, 1, 1)):
            raise ValueError("Development acquisition must cover 2015–2023, with end 2024-01-01")
        if purpose != "feasibility" and tickers_file is None:
            raise ValueError("Selection/development require an explicit tickers_file")
        if purpose == "development" and len(symbols) != 50:
            raise ValueError("Development requires the frozen 50-stock universe")
        if data["calendar"] != "XNYS":
            raise ValueError("The initial US-equity pilot supports the XNYS calendar")
        timeout = float(data["timeout_seconds"])
        threshold = float(audit["extreme_return_threshold"])
        pause = float(data.get("request_pause_seconds", 0))
        if not math.isfinite(timeout) or not 0 < timeout <= 120:
            raise ValueError("timeout_seconds must be in (0, 120]")
        if not math.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError("extreme_return_threshold must be in (0, 1)")
        if not math.isfinite(pause) or not 0 <= pause <= 60:
            raise ValueError("request_pause_seconds must be in [0, 60]")
        data_dir = (source.parent / storage["data_dir"]).resolve()
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing or invalid configuration: {exc}") from exc
    return DataConfig(source, tuple(symbols), start, end, data["calendar"], timeout, data_dir, threshold,
                      purpose, tickers_file, pause)
