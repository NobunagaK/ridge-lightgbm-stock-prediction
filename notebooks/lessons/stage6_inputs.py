"""Genuine synthetic prices, derived labels and fitted upstream packages for stage 6.

The fixed short backtest window is declared before any model or signal exists.
Training still executes the full registered mainline grid and E teaching grid.
"""

from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from notebooks.support import create_synthetic_inputs
from stockrank.data import sha256_file, verify_snapshot
from stockrank.final_fit import fit_final_models, verify_final_models
from stockrank.folds import prepare_folds, verify_folds
from stockrank.panel import SOURCE_MANIFEST_NAME, build_panel, verify_panel
from stockrank.posttraining.artifacts import read_json, write_json
from stockrank.posttraining.runner import (
    fit_final_posttraining, predict_posttraining, run_posttraining,
    verify_final_posttraining, verify_posttraining, verify_posttraining_predictions,
)
from stockrank.prediction import predict_panel, verify_predictions
from stockrank.splits import load_panel
from stockrank.universe import read_history
from stockrank.validation import run_validation, verify_selection


TEACHING_WINDOW = {"entry_start": "2023-01-01", "entry_end_exclusive": "2023-02-28"}
RECIPE = {"version": 1, "synthetic": True, "training_weeks_per_entry_year": 8,
          "backtest_teaching_window": TEACHING_WINDOW,
          "prices": "notebooks.support.create_synthetic_inputs",
          "panel": "actual production OHLCV features and open-to-open labels; fixed first eight weeks per year",
          "posttraining": "complete teaching=True grid, not a fabricated completed package"}
_STATE = "factory_manifest.json"


def _state(root):
    if not (root / _STATE).exists():
        return {"recipe": RECIPE, "status": "building", "paths": {}, "manifest_sha256": {},
                "elapsed_seconds": {}, "holdout_accessed": False}
    state = read_json(root / _STATE)
    if state.get("recipe") != RECIPE or state.get("holdout_accessed") is not False:
        raise ValueError("Teaching input recipe changed; use a new output directory")
    if state.get("status") == "failed":
        raise ValueError("Previous teaching construction failed; retain its evidence and use a new directory")
    return state


def _path(root, state, name):
    relative = state["paths"][name]
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_dir():
        raise ValueError("Teaching input path escapes its retained directory")
    expected = state["manifest_sha256"].get(name)
    if expected is not None and sha256_file(path / "manifest.json") != expected:
        raise ValueError("Teaching cached input manifest SHA-256 changed: " + name)
    return path


def _remember(root, state, name, path, elapsed):
    path = Path(path).resolve()
    state["paths"][name] = path.relative_to(root).as_posix()
    state["manifest_sha256"][name] = sha256_file(path / "manifest.json")
    state["elapsed_seconds"][name] = elapsed
    write_json(root / _STATE, state)


def _returned(root, state):
    return {name: str(_path(root, state, name)) for name in state["paths"]} | {
        "factory_dir": str(root), "summary_path": str(root / _STATE)}


def _derive_panel(full, output):
    source = verify_panel(full)
    panel = load_panel(full / "panel.csv")
    weekly = panel[["signal_session", "entry_session"]].drop_duplicates()
    selected = weekly.groupby(weekly.entry_session.dt.year, sort=True).head(8)
    subset = panel.loc[panel.signal_session.isin(selected.signal_session)].copy()
    assert len(subset) == 64 * 50 and subset.eligible.all() and subset.label_available.all()
    output.mkdir(parents=True, exist_ok=False)
    subset.to_csv(output / "panel.csv", index=False, float_format="%.17g", lineterminator="\n")
    for name in (SOURCE_MANIFEST_NAME, "universe.csv", "universe_metadata.json"):
        shutil.copyfile(full / name, output / name)
    audit = {"status": "checks_passed", "rows": len(subset), "weeks": len(selected), "stocks": 50,
             "scope": "synthetic teaching subset, not the complete research panel",
             "selection": "first eight entry weeks of each 2016-2023 year, fixed before fitting",
             "signal_eligible_rows": int(subset.eligible.sum()),
             "label_available_rows": int(subset.label_available.sum())}
    write_json(output / "audit.json", audit)
    # This is a data artifact produced by real feature/label functions. No
    # model, search, winner, or completion record is invented here.
    write_json(output / "manifest.json", {**{key: value for key, value in source.items()
                                               if key not in {"files", "audit"}},
        "audit": audit, "teaching_subset": True,
        "full_panel_manifest_sha256": sha256_file(full / "manifest.json"),
        "files": {p.name: sha256_file(p) for p in output.iterdir() if p.is_file()}})
    for path in output.iterdir():
        if path.is_file():
            path.chmod(0o444)
    verify_panel(output)
    return output


def _verify_labels(snapshot, panel):
    manifest = verify_snapshot(snapshot)
    source = verify_panel(panel)
    if (source.get("source_snapshot") != manifest["run_id"]
            or source.get("source_manifest_sha256") != sha256_file(snapshot / "manifest.json")
            or manifest.get("synthetic") is not True
            or manifest.get("backtest_teaching_window") != TEACHING_WINDOW):
        raise ValueError("Teaching prices and derived panel have different source bindings")
    frame = load_panel(panel / "panel.csv")
    if set(frame.ticker) != set(manifest["tickers"]):
        raise ValueError("Teaching panel must retain the complete synthetic ticker universe")
    maximum_error = 0.
    for ticker, rows in frame.groupby("ticker"):
        history = read_history(snapshot, ticker)
        expected = (history.open_adj.reindex(rows.exit_session).to_numpy()
                    / history.open_adj.reindex(rows.entry_session).to_numpy() - 1.)
        error = float(np.max(np.abs(rows.label.to_numpy() - expected)))
        maximum_error = max(maximum_error, error)
        np.testing.assert_allclose(rows.label.to_numpy(), expected, atol=1e-12, rtol=1e-12)
    return {"panel_rows": len(frame), "panel_weeks": int(frame.signal_session.nunique()),
            "stocks": int(frame.ticker.nunique()), "max_label_price_error": maximum_error}


def prepare_backtest_data(output_dir):
    """Create/cache native audited OHLCV plus a predeclared, derived teaching panel."""
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    state = _state(root)
    if "snapshot_dir" not in state["paths"]:
        started = time.perf_counter()
        created = create_synthetic_inputs(root / "synthetic_data")
        snapshot = Path(created["snapshot"])
        manifest = verify_snapshot(snapshot)
        manifest["backtest_teaching_window"] = TEACHING_WINDOW
        manifest["backtest_training_subset"] = "first eight entry weeks per year; chosen before any model fit"
        (snapshot / "manifest.json").chmod(0o644)
        write_json(snapshot / "manifest.json", manifest)
        (snapshot / "manifest.json").chmod(0o444)
        snapshot_seconds = time.perf_counter() - started
        started = time.perf_counter()
        full = build_panel(snapshot, created["universe"], created["metadata"], root / "full_panel")
        full_seconds = time.perf_counter() - started
        started = time.perf_counter()
        subset = _derive_panel(full, root / "teaching_panel")
        subset_seconds = time.perf_counter() - started
        _remember(root, state, "snapshot_dir", snapshot, snapshot_seconds)
        _remember(root, state, "full_panel_dir", full, full_seconds)
        _remember(root, state, "panel_dir", subset, subset_seconds)
    state["data_checks"] = _verify_labels(_path(root, state, "snapshot_dir"), _path(root, state, "panel_dir"))
    write_json(root / _STATE, state)
    return _returned(root, state)


def verify_backtest_inputs(output_dir, *, require_posttraining=True):
    """Recheck cached upstream artifacts and same-source prices without fitting."""
    root = Path(output_dir).resolve()
    state = _state(root)
    _verify_labels(_path(root, state, "snapshot_dir"), _path(root, state, "panel_dir"))
    checks = {"folds_dir": verify_folds, "mainline_validation_dir": verify_selection,
              "mainline_models_dir": verify_final_models, "mainline_predictions_dir": verify_predictions}
    if require_posttraining:
        checks.update(posttraining_validation_dir=verify_posttraining,
                      posttraining_models_dir=verify_final_posttraining,
                      posttraining_predictions_dir=verify_posttraining_predictions)
    for name, verify in checks.items():
        if name not in state["paths"]:
            raise ValueError("Teaching inputs are not complete: " + name)
        result = verify(_path(root, state, name))
        if name != "folds_dir" and result.get("status") != "completed":
            raise ValueError("Teaching upstream artifact did not complete: " + name)
    return _returned(root, state)


def create_backtest_inputs(output_dir, *, include_posttraining=True):
    """Actually fit/cache 192+6 mainline and the full registered E teaching search.

    Repeated successful calls verify and reuse their artifacts. Failures remain
    recorded and are not silently replaced by another run or invented winner.
    """
    if type(include_posttraining) is not bool:
        raise ValueError("include_posttraining must be a boolean")
    root = Path(output_dir).resolve()
    prepare_backtest_data(root)
    state = _state(root)
    if state["status"] == "completed" or (state["status"] == "mainline_completed" and not include_posttraining):
        return verify_backtest_inputs(root, require_posttraining=include_posttraining)
    operations = [
        ("folds_dir", lambda: prepare_folds(_path(root, state, "panel_dir"), root / "folds")),
        ("mainline_validation_dir", lambda: run_validation(_path(root, state, "folds_dir"), root / "mainline_validation")),
        ("mainline_models_dir", lambda: fit_final_models(_path(root, state, "mainline_validation_dir"), root / "mainline_models")),
        ("mainline_predictions_dir", lambda: predict_panel(_path(root, state, "mainline_models_dir"),
                                                           _path(root, state, "panel_dir"), root / "mainline_predictions")),
    ]
    if include_posttraining:
        operations.extend([
            ("posttraining_validation_dir", lambda: run_posttraining(_path(root, state, "panel_dir"),
                                                                      root / "posttraining_validation", teaching=True)),
            ("posttraining_models_dir", lambda: fit_final_posttraining(_path(root, state, "posttraining_validation_dir"),
                                                                       root / "posttraining_models")),
            ("posttraining_predictions_dir", lambda: predict_posttraining(_path(root, state, "posttraining_models_dir"),
                                                                          _path(root, state, "panel_dir"), root / "posttraining_predictions")),
        ])
    try:
        for name, operation in operations:
            if name not in state["paths"]:
                started = time.perf_counter()
                result = operation()
                _remember(root, state, name, result, time.perf_counter() - started)
        result = verify_backtest_inputs(root, require_posttraining=include_posttraining)
        state["status"] = "completed" if include_posttraining else "mainline_completed"
        state["actual_runs"] = {name: {key: manifest[key] for key in
                                     ("purpose", "status", "planned_fits", "models_fitted", "trial_status_counts", "mode")
                                     if key in manifest}
                                for name in state["paths"] if name.endswith(("validation_dir", "models_dir"))
                                for manifest in [read_json(_path(root, state, name) / "manifest.json")]}
        write_json(root / _STATE, state)
        return result
    except BaseException as exc:
        state.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        write_json(root / _STATE, state)
        raise
