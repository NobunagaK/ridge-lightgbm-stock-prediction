"""Freeze a retrospective universe using only 2015 liquidity and validity."""

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stockrank.calendar import trading_schedule
from stockrank.data import _json, sha256_file, verify_snapshot
from stockrank.features import daily_features, session_quotes


def load_candidates(path: str | Path) -> pd.DataFrame:
    candidates = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"ticker", "issuer_id", "security_name", "security_type"}
    if not required <= set(candidates.columns) or candidates.empty:
        raise ValueError("Candidate table requires ticker, issuer_id, security_name, security_type")
    if candidates["ticker"].duplicated().any() or candidates[list(required)].eq("").any().any():
        raise ValueError("Candidate identities must be unique and nonempty")
    if not candidates["ticker"].str.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}").all():
        raise ValueError("Invalid Yahoo symbol in candidate table")
    return candidates


def select_universe(candidates: pd.DataFrame, histories: dict[str, pd.DataFrame], *,
                    exclusions=None, size=50, min_sessions=200) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank valid 2015 observations; later history never enters the calculation."""
    sessions = trading_schedule("2015-01-01", "2016-01-01").index
    exclusions = exclusions or {}
    rows = []
    for candidate in candidates.to_dict("records"):
        ticker = candidate["ticker"]
        row = {**candidate, "valid_sessions_2015": 0, "warmup_ready_2015": False,
               "median_dollar_volume_2015": np.nan, "reason": ""}
        if candidate["security_type"] != "common_stock":
            row["reason"] = "not_common_stock"
        elif ticker in exclusions:
            row["reason"] = exclusions[ticker]
        elif ticker not in histories:
            raise ValueError(f"Unresolved missing history: {ticker}; cannot freeze selection")
        else:
            history = histories[ticker]
            history = history.loc[(history.index >= sessions[0]) & (history.index <= sessions[-1])]
            grid, valid = session_quotes(history, sessions)
            features = daily_features(history, sessions)
            row["valid_sessions_2015"] = int(valid.sum())
            row["warmup_ready_2015"] = bool(features["eligible"].any())
            dollars = (grid["close"] * grid["volume"]).where(valid)
            if dollars.notna().any():
                row["median_dollar_volume_2015"] = float(dollars.median())
            reasons = []
            if valid.sum() < min_sessions:
                reasons.append("fewer_than_200_valid_sessions")
            if not row["warmup_ready_2015"]:
                reasons.append("no_complete_61_session_feature_window")
            if not np.isfinite(row["median_dollar_volume_2015"]):
                reasons.append("nonfinite_dollar_volume")
            row["reason"] = ";".join(reasons)
        rows.append(row)
    audit = pd.DataFrame(rows)
    ranking = audit.loc[audit["reason"].eq("")].sort_values(
        ["median_dollar_volume_2015", "ticker"], ascending=[False, True])
    duplicates = ranking.duplicated("issuer_id", keep="first")
    audit.loc[ranking.index[duplicates], "reason"] = "lower_liquidity_share_class"
    ranking = ranking.loc[~duplicates]
    if len(ranking) < size:
        raise ValueError(f"Only {len(ranking)} qualified issuers; need {size}")
    selected = ranking.head(size).copy()
    selected.insert(0, "liquidity_rank", range(1, size + 1))
    selected = selected.drop(columns="reason")
    audit.loc[ranking.index[size:], "reason"] = "below_top_50_liquidity"
    audit.loc[selected.index, "reason"] = "selected"
    return selected.reset_index(drop=True), audit.sort_values("ticker").reset_index(drop=True)


def read_history(snapshot: Path, ticker: str) -> pd.DataFrame:
    return pd.read_csv(snapshot / "derived" / f"{ticker}.csv", index_col=0, parse_dates=True)


def freeze_universe(snapshot, candidates_path, source_path, output_dir) -> Path:
    """Reject unresolved downloads instead of treating them as low liquidity."""
    root = Path(snapshot).resolve()
    manifest = verify_snapshot(root)
    candidates_path, source_path = Path(candidates_path), Path(source_path)
    candidates = load_candidates(candidates_path)
    source = json.loads(source_path.read_text())
    if (manifest["purpose"] != "universe_selection"
            or manifest["request"]["start"] != "2015-01-01"
            or manifest["request"]["end"] != "2016-01-01"
            or manifest["calendar"] != "XNYS"):
        raise ValueError("Universe requires an XNYS 2015-only selection snapshot")
    digest = sha256_file(candidates_path)
    if digest != source.get("candidates_sha256") or digest != manifest.get("tickers_file_sha256"):
        raise ValueError("Candidate provenance/hash does not match selection snapshot")
    if set(candidates["ticker"]) != set(manifest["tickers"]):
        raise ValueError("Snapshot does not cover the exact candidate list")
    histories, exclusions = {}, {}
    types = candidates.set_index("ticker")["security_type"]
    for ticker, item in manifest["tickers"].items():
        meta = item.get("provider_metadata", {})
        if types[ticker] != "common_stock":
            continue
        if not meta.get("instrumentType") or not meta.get("currency"):
            raise ValueError(f"Unresolved security type/currency for {ticker}: {meta}")
        if meta["instrumentType"] != "EQUITY" or meta["currency"] != "USD":
            exclusions[ticker] = "provider_not_USD_equity"
            continue
        if meta.get("symbol", ticker) != ticker:
            raise ValueError(f"Unresolved provider symbol mapping for {ticker}: {meta['symbol']}")
        if "error" in item:
            first_trade = meta.get("firstTradeDate")
            if first_trade and pd.to_datetime(first_trade, unit="s", utc=True) >= pd.Timestamp("2016-01-01", tz="UTC"):
                exclusions[ticker] = "provider_listing_begins_after_2015"
            else:
                raise ValueError(f"Unresolved download/audit error for {ticker}; retry before freezing")
        else:
            histories[ticker] = read_history(root, ticker)
    selected, audit = select_universe(candidates, histories, exclusions=exclusions)
    output = Path(output_dir)
    names = ("universe.csv", "universe_selection.csv", "universe_metadata.json")
    if any((output / name).exists() for name in names):
        raise ValueError("Frozen universe outputs already exist; use a new directory/version")
    output.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output / names[0], index=False, float_format="%.17g")
    audit.to_csv(output / names[1], index=False, float_format="%.17g")
    _json(output / names[2], {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_year": 2015, "size": 50, "minimum_valid_sessions": 200,
        "warmup_rule": "At least one complete 61-session window with 15 finite features during 2015",
        "liquidity": "median(Close * Volume) over valid 2015 sessions; provider split-compatible units; no dividend factor",
        "tie_break": "ticker ascending; same issuer keeps highest liquidity class first",
        "candidate_source": source, "candidate_source_sha256": sha256_file(source_path),
        "selection_snapshot": manifest["run_id"],
        "selection_manifest_sha256": sha256_file(root / "manifest.json"),
        "universe_sha256": sha256_file(output / names[0]),
        "selection_audit_sha256": sha256_file(output / names[1]),
        "reason_counts": {str(k): int(v) for k, v in audit["reason"].value_counts().items()},
        "limitations": source["limitations"] + [
            "Yahoo split-adjusted Close and split-compatible volume are vendor units, not independently reconstructed exchange turnover",
            "No historical ticker chain or delisting-return database is available; preserve current-to-vendor symbol mapping",
        ],
    })
    return output / names[0]
