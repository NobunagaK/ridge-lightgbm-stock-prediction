"""Validated configuration for the initial data-feasibility workflow."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import math
import re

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
    if document.get("purpose") != "feasibility":
        raise ValueError("This command currently supports purpose: feasibility only")
    try:
        data, storage, audit = document["data"], document["storage"], document["audit"]
        _keys(data, {"tickers", "start", "end", "calendar", "timeout_seconds"}, "data")
        _keys(storage, {"data_dir"}, "storage")
        _keys(audit, {"extreme_return_threshold"}, "audit")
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
            raise ValueError("The feasibility command does not access the 2024–2025 holdout")
        if data["calendar"] != "XNYS":
            raise ValueError("The initial US-equity pilot supports the XNYS calendar")
        timeout = float(data["timeout_seconds"])
        threshold = float(audit["extreme_return_threshold"])
        if not math.isfinite(timeout) or not 0 < timeout <= 120:
            raise ValueError("timeout_seconds must be in (0, 120]")
        if not math.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError("extreme_return_threshold must be in (0, 1)")
        data_dir = (source.parent / storage["data_dir"]).resolve()
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing or invalid configuration: {exc}") from exc
    return DataConfig(source, tuple(symbols), start, end, data["calendar"], timeout, data_dir, threshold)
