"""Publish and replay portfolio ledgers from retained predictions and a bound price snapshot."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd

from stockrank.data import sha256_file
from stockrank.evaluation.runner import _files, _json_bytes, _producer, _verify_producer
from stockrank.posttraining.artifacts import clean, read_json, write_csv, write_json

from .accounting import simulate_account
from .adapters import load_inputs, preflight_binding

COST_BPS = (0, 10, 25)
PRIMARY = ("R3", "L3", "B1", "B2")
LEDGERS = ("orders", "trades", "holdings", "daily_nav", "rebalances")
METRICS = ("cumulative_return", "cagr", "max_drawdown", "mean_traded_fraction",
           "annualized_volatility", "total_cost", "mean_cash_weight")
KEYS = ("segment", "specification", "seed", "cost_bps")


def _signals(inputs, family):
    """Yield one complete source cross-section per strategy; never join on outcomes."""
    panel = inputs.panel[["row_id", "signal_session", "ticker", "eligible"]]
    for identity in inputs.provenance["roster"]:
        spec, seed = identity["specification"], identity["seed"]
        if spec == "B0":
            continue
        rows = inputs.predictions
        same_seed = rows.seed.isna() if seed is None else rows.seed.eq(seed)
        selected = rows.loc[rows.specification.eq(spec) & same_seed, ["row_id", "score_norm"]]
        yield spec, seed, panel.merge(selected, on="row_id", how="left", validate="one_to_one")
    if family == "mainline":
        yield "B2", None, panel


def _seed_statistics(accounts):
    """Summarize independent trajectories for the exact registered seeds of each method."""
    groups = {}
    for account in accounts:
        if account["seed"] is not None:
            key = tuple(account[name] for name in ("segment", "specification", "cost_bps"))
            groups.setdefault(key, []).append(account)
    result = []
    for (segment, spec, cost), group in groups.items():
        failures = [{"seed": a["seed"], "reason": a["reason"]} for a in group if a["status"] != "completed"]
        metrics = {}
        for name in METRICS:
            values = [a.get(name) for a in group]
            if failures or any(v is None for v in values):
                metrics[name] = None
                continue
            scale = max(map(abs, values))
            # A short-horizon CAGR can be finite while its square overflows.
            # Scale before summing and squaring, then restore the original units.
            scaled = np.asarray(values) / scale if scale else np.zeros(len(values))
            with np.errstate(over="ignore"):
                std = np.std(scaled, ddof=1) * scale if len(values) > 1 else None
            metrics[name] = {"mean": np.mean(scaled) * scale, "std": std,
                             "min": min(values), "max": max(values)}
            if std is not None and not np.isfinite(std):
                metrics[name].update(std=None, std_status="outside_float64_range")
        result.append({"segment": segment, "specification": spec, "cost_bps": cost,
                       "seeds": [a["seed"] for a in group], "n_completed": len(group) - len(failures),
                       "failed_seeds": failures, "metrics": metrics})
    return result


def _append_ledger(path, keys, frame):
    # Stream one account at a time; a formal daily holdings table can contain millions of rows.
    identified = pd.concat([pd.DataFrame(keys, index=frame.index), frame], axis=1)
    identified.to_csv(path, mode="a", header=not path.exists(), index=False,
                      float_format="%.17g", lineterminator="\n")


def _render_accounts(family, inputs, segments, opens, closes, output):
    """Shared ledger arithmetic for separately gated development/test callers."""
    active_segments = [(name, windows) for name, windows in segments.items() if not windows.empty]
    if not active_segments:
        raise ValueError("No complete holding period in the registered backtest domain")
    accounts = []
    for spec, seed, signals in _signals(inputs, family):
        for segment, windows in active_segments:
            segment_signals = signals.loc[signals.signal_session.isin(windows.signal_session)]
            for cost in COST_BPS:
                key = dict(segment=segment, specification=spec, seed=seed, cost_bps=cost)
                result = simulate_account(windows, segment_signals, opens, closes,
                                          specification=spec, seed=seed, cost_bps=cost)
                account = {**key, **result["summary"]}
                accounts.append(account)
                for name in LEDGERS:
                    _append_ledger(output / (name + ".csv"), key, result[name])
                if family == "mainline" and spec in PRIMARY and cost == 10:
                    # Invalid accounts retain prefix evidence in daily_nav.csv only.
                    path = result["daily_nav"]
                    if account["status"] != "completed":
                        path = path.iloc[:0]
                    _append_ledger(output / "f3.csv", key, path)
    t5 = [a for a in accounts if a["specification"] in PRIMARY]
    if family == "mainline":
        columns = [*KEYS, "status", "reason", "final_nav", *METRICS, "short_horizon_annualization"]
        write_csv(output / "t5.csv", pd.DataFrame(t5).reindex(columns=columns))
    summary = dict(accounts=accounts, seed_summary=_seed_statistics(accounts), t5=t5,
                   f3_cost_bps=10 if family == "mainline" else None)
    write_json(output / "summary.json", clean(summary))
    return clean(summary)


def _render(family, kind, source, snapshot, output):
    inputs, segments, opens, closes, evidence = load_inputs(family, kind, source, snapshot)
    summary = _render_accounts(family, inputs, segments, opens, closes, output)
    accounts = summary["accounts"]
    return clean({
        "artifact_type": "backtest", "schema_version": 1, "family": family, "source_kind": kind,
        "purpose": inputs.purpose, "origin": inputs.origin,
        "status": "completed" if all(a["status"] == "completed" for a in accounts) else "completed_with_invalid_accounts",
        "account_count": len(accounts), "source_manifest_sha256": sha256_file(source / "manifest.json"),
        "snapshot_manifest_sha256": sha256_file(snapshot / "manifest.json"), "source_provenance": inputs.provenance,
        "calendar_and_prices": evidence, "cost_bps": list(COST_BPS), "primary_specifications": list(PRIMARY)
        if family == "mainline" else [], "models_fitted": False, "holdout_accessed": False,
        "selected_on_reported_validation_folds": kind == "validation",
    })


def _inventory(root):
    return {name: sha256_file(root / name) for name in sorted(_files(root)) if name != "manifest.json"}


def run_backtest(family, source_kind, source_dir, snapshot_dir, output_dir):
    """Create a fresh, portable run from a verified upstream prediction/validation bundle."""
    source, snapshot, parent = (Path(p).resolve() for p in (source_dir, snapshot_dir, output_dir))
    if parent.is_relative_to(source) or parent.is_relative_to(snapshot):
        raise ValueError("Backtest output must be outside both input directories")
    original, daily, _, digest, _ = preflight_binding(family, source_kind, source, snapshot)
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / uuid4().hex
    with TemporaryDirectory(dir=parent, prefix=".backtest-") as temp:
        stage = Path(temp) / "run"
        retained, prices = stage / "inputs/source", stage / "inputs/snapshot"
        for before, after in ((source, retained), (snapshot, prices)):
            shutil.copytree(before, after, symlinks=True, copy_function=shutil.copyfile)
        copied, quotes, _, copied_digest, _ = preflight_binding(family, source_kind, retained, prices)
        if copied != original or quotes != daily or copied_digest != digest:
            raise ValueError("Input inventory changed while taking the retained snapshot")
        header = _render(family, source_kind, retained, prices, stage)
        write_json(stage / "manifest.json", {**header, "files": _inventory(stage), "producer": _producer()})
        for name in _files(stage):
            (stage / name).chmod(0o444)
        stage.rename(destination)
    return destination


def verify_backtest(family, backtest_dir):
    """Check file digests and independently regenerate every ledger, report and figure dataset."""
    root = Path(backtest_dir).resolve()
    files = _files(root)
    manifest = read_json(root / "manifest.json")
    if (manifest.get("artifact_type") != "backtest" or manifest.get("family") != family
            or manifest.get("schema_version") != 1 or manifest.get("holdout_accessed") is not False):
        raise ValueError("Unexpected backtest family, schema or holdout purpose")
    registered = manifest.get("files")
    if not isinstance(registered, dict) or files != set(registered) | {"manifest.json"}:
        raise ValueError("Backtest inventory or SHA-256 mismatch")
    kind = manifest["source_kind"]
    source, snapshot = root / "inputs/source", root / "inputs/snapshot"
    preflight_binding(family, kind, source, snapshot)
    if _inventory(root) != registered:
        raise ValueError("Backtest inventory or SHA-256 mismatch")
    with TemporaryDirectory(prefix="stockrank-backtest-replay-") as temp:
        replay = Path(temp)
        header = _render(family, kind, source, snapshot, replay)
        expected_paths = ({"inputs/source/" + p for p in _files(source)}
                          | {"inputs/snapshot/" + p for p in _files(snapshot)} | _files(replay))
        if set(manifest["files"]) != expected_paths:
            raise ValueError("Backtest contains missing or unexpected report files")
        for name in _files(replay):
            if sha256_file(replay / name) != manifest["files"][name]:
                raise ValueError(f"Backtest replay disagrees with {name}")
    _verify_producer(manifest.get("producer"))
    required = {"backtest/" + name + ".py" for name in ("accounting", "adapters", "rules", "runner")}
    if not required.issubset(manifest["producer"]["source_sha256"]):
        raise ValueError("Missing backtest producer source provenance")
    recorded = {key: value for key, value in manifest.items() if key not in {"producer", "files"}}
    if _json_bytes(recorded) != _json_bytes(header):
        raise ValueError("Backtest metadata differs from retained evidence")
    return manifest
