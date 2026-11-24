"""Synthetic freeze, held-out evaluation and genuinely independent fitting lessons.

A test package is produced once by the registered final-stage entry point.
Later plots read its retained tables; they do not fit models or change choices.
"""

import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd

from stockrank.data import sha256_file, verify_snapshot

STEPS = (
    "contracts",
    "selection_bias",
    "development_inputs",
    "freeze_protocol",
    "fit_and_bind",
    "holdout_inputs",
    "test_predictions",
    "statistical_results",
    "backtest_results",
    "report_trace",
    "failure_boundaries",
    "independent_retrain",
    "reproduction_comparison",
    "export_evidence",
)


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(item) for item in value]
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_clean(value), ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def _state(root):
    path = root / "lesson_state.json"
    return _read(path) if path.exists() else {"paths": {}, "hashes": {}, "timings": {}}


def _remember(root, name, path, seconds):
    path = Path(path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Teaching artifacts must stay inside the lesson directory")
    state = _state(root)
    state["paths"][name] = path.relative_to(root).as_posix()
    state["hashes"][name] = sha256_file(path / "manifest.json")
    state["timings"][name] = seconds
    _write(root / "lesson_state.json", state)
    return path


def _path(root, name):
    state = _state(root)
    if name not in state["paths"]:
        raise ValueError("Run the prerequisite lesson step first: " + name)
    path = (root / state["paths"][name]).resolve()
    if not path.is_relative_to(root) or sha256_file(path / "manifest.json") != state["hashes"][name]:
        raise ValueError("Cached teaching source binding changed: " + name)
    verify_snapshot(path)
    return path


def _cached(root, name, operation, *, retry_report=False):
    state = _state(root)
    if name in state["paths"]:
        return _path(root, name)
    if retry_report and name != "reference_report":
        raise ValueError("Explicit retries are limited to deterministic report rendering")
    if name in state.get("failed_operations", {}):
        if not retry_report:
            raise ValueError(
                "Previous operation failed or was interrupted; retain its evidence and start a new teaching session: "
                + name
            )
        # A report contains no new fitted choices. Retain its failed attempt,
        # then allow the user to rerun after correcting the rendering environment.
        previous = state["failed_operations"].pop(name)
        state.setdefault("retry_history", []).append(
            {"operation": name, "prior_failure": previous, "reason": "explicit_deterministic_report_rerun"}
        )
        _write(root / "lesson_state.json", state)
    started = time.perf_counter()
    try:
        result = operation()
    except BaseException as exc:
        state.setdefault("failed_operations", {})[name] = {
            "status": "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed",
            "type": type(exc).__name__,
            "message": str(exc),
        }
        _write(root / "lesson_state.json", state)
        raise
    return _remember(root, name, result, time.perf_counter() - started)


def _descriptor(root, prefix="reference"):
    return {key: str(_path(root, prefix + "_" + key)) for key in ("freeze", "binding", "holdout", "test")}


def _frame(path, limit=12):
    return pd.read_csv(path).head(limit).replace({np.nan: None}).to_dict("records")


def _contracts(root):
    return {
        "rows": [
            {
                "stage": "development",
                "observed": "2016–2023 synthetic labels",
                "allowed": "registered selection",
            },
            {
                "stage": "freeze",
                "observed": "development evidence and rules",
                "allowed": "record decisions before final fitting",
            },
            {
                "stage": "bind",
                "observed": "fresh final models",
                "allowed": "bind exact saved bytes; no tuning",
            },
            {
                "stage": "holdout",
                "observed": "synthetic 2024–2025",
                "allowed": "fixed forward evaluation and reporting",
            },
            {
                "stage": "reproduction",
                "observed": "same test already observed",
                "allowed": "repeat fixed procedure; no new confirmation",
            },
        ],
        "boundaries": {"development_end_exclusive": "2024-01-01", "test_end_exclusive": "2026-01-01"},
        "real_holdout_accessed": False,
        "synthetic_holdout_accessed": False,
        "explanation": "Calendar dates alone do not establish a market experiment: all teaching prices are generated.",
    }


def _selection_bias(root):
    """Independent zero-signal experiment: selection creates apparent winners."""
    rng = np.random.default_rng(548707)
    repetitions, candidates = 10000, 20
    validation = rng.normal(0, 1 / np.sqrt(52), (repetitions, candidates))
    test = rng.normal(0, 1 / np.sqrt(52), (repetitions, candidates))
    rows = []
    for count in (1, 5, 20):
        winner = np.argmax(validation[:, :count], axis=1)
        selected_validation = validation[np.arange(repetitions), winner]
        honest_test = test[np.arange(repetitions), winner]
        selected_on_test = np.max(test[:, :count], axis=1)
        rows.append(
            {
                "candidates": count,
                "validation_best_mean": selected_validation.mean(),
                "fixed_winner_test_mean": honest_test.mean(),
                "test_selected_best_mean": selected_on_test.mean(),
            }
        )
    return {
        "rows": rows,
        "repetitions": repetitions,
        "true_effect": 0.0,
        "example_validation": validation[0].tolist(),
        "example_test": test[0].tolist(),
        "example_frozen_winner": int(np.argmax(validation[0])),
        "mechanism_only": True,
        "interpretation": "These Gaussian averages illustrate selection, not stock Rank IC values or a fitted market model.",
    }


def _development(root, prefix, *, source_panel=None):
    from stockrank.folds import prepare_folds
    from stockrank.validation import run_validation
    from stockrank.posttraining.runner import run_posttraining
    from .stage6_inputs import prepare_backtest_data

    if source_panel is None:
        generated = prepare_backtest_data(root / "development_data")
        preparation = _read(generated["summary_path"])["elapsed_seconds"]
        for key in ("snapshot_dir", "panel_dir"):
            if key not in _state(root)["paths"]:
                _remember(root, key, Path(generated[key]), preparation[key])
        state = _state(root)
        state["timings"]["full_panel_derivation"] = preparation["full_panel_dir"]
        _write(root / "lesson_state.json", state)
        source_panel = _path(root, "panel_dir")
    folds = _cached(root, prefix + "_folds", lambda: prepare_folds(source_panel, root / prefix / "folds"))
    main = _cached(
        root,
        prefix + "_main_validation",
        lambda: run_validation(folds, root / prefix / "mainline_validation"),
    )
    extension = _cached(
        root,
        prefix + "_extension_validation",
        lambda: run_posttraining(source_panel, root / prefix / "extension_validation", teaching=True),
    )
    return {"panel": source_panel, "main": main, "extension": extension}


def _development_inputs(root):
    paths = _development(root, "reference")
    panel = pd.read_csv(paths["panel"] / "panel.csv", usecols=["row_id", "signal_session", "ticker", "label"])
    return {
        "rows": len(panel),
        "weeks": panel.signal_session.nunique(),
        "stocks": panel.ticker.nunique(),
        "panel_sha256": sha256_file(paths["panel"] / "panel.csv"),
        "mainline": _read(paths["main"] / "manifest.json"),
        "extension": _read(paths["extension"] / "manifest.json"),
        "note": "Only development fits have run. Final fitting must occur after the protocol freeze.",
    }


def _freeze(root, prefix, status):
    from stockrank.reproduction.freeze import freeze_protocol

    return _cached(
        root,
        prefix + "_freeze",
        lambda: freeze_protocol(
            _path(root, prefix + "_main_validation"),
            _path(root, prefix + "_extension_validation"),
            root / prefix / "freeze",
            holdout_access_status=status,
        ),
    )


def _freeze_protocol(root):
    path = _freeze(root, "reference", "untouched")
    return {
        "manifest": _read(path / "manifest.json"),
        "frozen_protocol": (path / "frozen_protocol.yaml").read_text(encoding="utf-8"),
        "path": path.relative_to(root).as_posix(),
    }


def _fit_bind(root, prefix):
    from stockrank.final_fit import fit_final_models
    from stockrank.posttraining.runner import fit_final_posttraining
    from stockrank.reproduction.freeze import bind_final_models

    frozen = _path(root, prefix + "_freeze")
    main = _cached(
        root,
        prefix + "_main_models",
        lambda: fit_final_models(_path(root, prefix + "_main_validation"), root / prefix / "mainline_final"),
    )
    extension = _cached(
        root,
        prefix + "_extension_models",
        lambda: fit_final_posttraining(
            _path(root, prefix + "_extension_validation"), root / prefix / "extension_final"
        ),
    )
    return _cached(
        root,
        prefix + "_binding",
        lambda: bind_final_models(frozen, main, extension, root / prefix / "binding"),
    )


def _fit_and_bind(root):
    bound = _fit_bind(root, "reference")
    return {
        "manifest": _read(bound / "manifest.json"),
        "mainline": _read(_path(root, "reference_main_models") / "manifest.json"),
        "extension": _read(_path(root, "reference_extension_models") / "manifest.json"),
        "chronology": "freeze returned before either final-fit call began",
    }


def _prepare_holdout(root, prefix):
    from stockrank.reproduction.holdout import prepare_holdout
    from .stage7_inputs import create_holdout_snapshot

    frozen, bound = (_path(root, prefix + "_" + key) for key in ("freeze", "binding"))
    development = _path(root, "snapshot_dir")
    snapshot = _cached(
        root,
        "holdout_snapshot",
        lambda: create_holdout_snapshot(development, root / "synthetic_holdout_prices"),
    )
    return _cached(
        root,
        prefix + "_holdout",
        lambda: prepare_holdout(frozen, bound, development, root / prefix / "holdout", snapshot_dir=snapshot),
    )


def _holdout_inputs(root):
    path = _prepare_holdout(root, "reference")
    return {
        "manifest": _read(path / "manifest.json"),
        "files": [p.relative_to(path).as_posix() for p in path.glob("*.csv")],
        "calendar_first": _frame(path / "calendar.csv", 3),
        "calendar_last": pd.read_csv(path / "calendar.csv").tail(3).to_dict("records"),
        "excluded_windows": _frame(path / "excluded_windows.csv"),
        "overlap": _read(path / "overlap_audit.json"),
        "synthetic_holdout_accessed": True,
        "real_holdout_accessed": False,
    }


def _evaluate(root, prefix):
    from stockrank.reproduction.evaluate import evaluate_test

    return _cached(
        root,
        prefix + "_test",
        lambda: evaluate_test(
            _path(root, prefix + "_freeze"),
            _path(root, prefix + "_binding"),
            _path(root, prefix + "_holdout"),
            root / prefix / "test",
        ),
    )


def _test_predictions(root):
    path = _evaluate(root, "reference")
    return {
        "manifest": _read(path / "manifest.json"),
        "mainline": _frame(path / "mainline/predictions.csv"),
        "extension": _frame(path / "extension/predictions.csv"),
        "synthetic_holdout_accessed": True,
        "real_holdout_accessed": False,
    }


def _statistical_results(root):
    path = _path(root, "reference_test")
    return {
        "mainline": _read(path / "mainline/evaluation/summary.json"),
        "extension": _read(path / "extension/evaluation/summary.json"),
        "mainline_bootstrap": _read(path / "mainline/evaluation/bootstrap_results.json"),
        "extension_bootstrap": _read(path / "extension/evaluation/bootstrap_results.json"),
    }


def _backtest_results(root):
    path = _path(root, "reference_test")
    result = {}
    for family in ("mainline", "extension"):
        base = path / family / "backtest"
        result[family] = {
            "summary": _read(base / "summary.json"),
            "t5": _frame(base / "t5.csv") if (base / "t5.csv").exists() else [],
        }
    return result


def _report_trace(root):
    from stockrank.reproduction.report import build_report_assets

    desc = _descriptor(root)
    path = _cached(
        root,
        "reference_report",
        lambda: build_report_assets(
            desc["freeze"], desc["binding"], desc["holdout"], desc["test"], root / "reference/report"
        ),
        retry_report=True,
    )
    trace = pd.read_csv(
        path / "trace/T4_weekly.csv", converters={"difference": lambda value: float(value or "nan")}
    )
    paired = trace.loc[trace.paired_eligible]
    summary = _read(path / "trace/T4_summary.json")
    point = float(paired.difference.mean()) if len(paired) else None
    if point is not None:
        np.testing.assert_allclose(point, summary["point_estimate"], atol=1e-12, rtol=1e-12)
    hand = []
    if len(paired):
        stocks = pd.read_csv(
            path / "trace/T4_stock_predictions.csv",
            converters={name: lambda value: float(value or "nan") for name in ("label", "score_norm")},
        )
        signal = paired.signal_session.iloc[0]
        for spec in ("R3", "L3"):
            rows = stocks.loc[
                stocks.signal_session.eq(signal) & stocks.specification.eq(spec) & stocks.used_in_paired_rank
            ]
            target = rows.label.rank(method="average").to_numpy()
            score = rows.score_norm.rank(method="average").to_numpy()
            a, b = target - target.mean(), score - score.mean()
            ic = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            expected = float(paired.iloc[0][spec + "_rank_ic"])
            np.testing.assert_allclose(ic, expected, atol=1e-12, rtol=1e-12)
            hand.append(
                {
                    "signal_session": signal,
                    "specification": spec,
                    "stocks": len(rows),
                    "rank_ic_recomputed": ic,
                    "recorded_rank_ic": expected,
                }
            )
    return {
        "manifest": _read(path / "manifest.json"),
        "mean_difference_recomputed": point,
        "mean_difference_reported": summary["point_estimate"],
        "paired_weeks": len(paired),
        "hand_rank_check": hand,
        "tables": [
            p.relative_to(path).as_posix()
            for p in path.rglob("*.csv")
            if "inputs" not in p.relative_to(path).parts
        ],
        "trace": _frame(path / "trace/T4_weekly.csv"),
        "path": path.relative_to(root).as_posix(),
        "figures": [
            "stage7_work/" + p.relative_to(root).as_posix() for p in sorted((path / "figures").glob("*.png"))
        ],
    }


def _failure_boundaries(root):
    from stockrank.reproduction.freeze import verify_binding

    frozen, bound = (_path(root, "reference_" + key) for key in ("freeze", "binding"))
    before = sha256_file(bound / "manifest.json")
    with TemporaryDirectory(dir=root, prefix="binding-tamper-") as temp:
        changed = Path(temp) / "binding"
        shutil.copytree(bound, changed)
        payload = next(p for p in (changed / "models").rglob("*.json") if p.name != "manifest.json")
        payload.chmod(0o644)
        payload.write_bytes(payload.read_bytes() + b"\n")
        try:
            verify_binding(frozen, changed)
        except ValueError as exc:
            rejection = str(exc)
        else:
            raise AssertionError("Changed bound model payload unexpectedly passed")
    assert before == sha256_file(bound / "manifest.json")
    reference = np.array([0.0, 0.02, 0.02 + 1e-12])
    candidate = np.array([1e-13, 0.02 + 2e-12, 0.02])
    atol, rtol = 1e-10, 1e-8
    return {
        "tamper_rejected": rejection,
        "original_unchanged": True,
        "numerical_example": [
            {
                "reference": a,
                "candidate": b,
                "absolute_difference": abs(a - b),
                "tolerance": atol + rtol * abs(a),
                "within_tolerance": abs(a - b) <= atol + rtol * abs(a),
            }
            for a, b in zip(reference, candidate)
        ],
        "rank_changed": np.argsort(reference).tolist() != np.argsort(candidate).tolist(),
        "interpretation": "Numerically close scores can reverse a near tie. A digest is byte identity, not proof of scientific independence.",
    }


def _independent_retrain(root):
    original_panel = _path(root, "panel_dir")
    before = sha256_file(original_panel / "panel.csv")
    _development(root, "candidate", source_panel=original_panel)
    _freeze(root, "candidate", "accessed_exploratory")
    _fit_bind(root, "candidate")
    _prepare_holdout(root, "candidate")
    _evaluate(root, "candidate")
    assert before == sha256_file(original_panel / "panel.csv")
    return {
        "descriptor": {
            k: Path(v).relative_to(root).as_posix() for k, v in _descriptor(root, "candidate").items()
        },
        "panel_sha256": before,
        "reference_panel_unchanged": True,
        "mainline": _read(_path(root, "candidate_main_models") / "manifest.json"),
        "extension": _read(_path(root, "candidate_extension_models") / "manifest.json"),
        "scope": "A real second fit in this environment, not a cross-machine experiment. Same input panel bytes, new development/final fits.",
    }


def _reproduction_comparison(root):
    from stockrank.reproduction.compare import compare_reproduction

    reference, candidate = _descriptor(root), _descriptor(root, "candidate")
    reloaded = _cached(
        root,
        "reload_comparison",
        lambda: compare_reproduction(reference, reference, root / "comparisons/reload", mode="reload"),
    )
    retrained = _cached(
        root,
        "retrain_comparison",
        lambda: compare_reproduction(reference, candidate, root / "comparisons/retrain", mode="retrain"),
    )
    return {
        "reload": _read(reloaded / "reproduction_diff.json"),
        "retrain": _read(retrained / "reproduction_diff.json"),
        "paths": [reloaded.relative_to(root).as_posix(), retrained.relative_to(root).as_posix()],
    }


def _export_evidence(root):
    # Export one canonical self-contained report, not every copied snapshot and
    # training tree from both runs. Comparisons retain explicit external references.
    report = _path(root, "reference_report")
    selected = [report, _path(root, "reload_comparison"), _path(root, "retrain_comparison")]
    paths = ["stage7_work/" + p.relative_to(root).as_posix() for p in selected]
    return {
        "artifact_paths": paths,
        "timings": _state(root)["timings"],
        "timing_scope": "Native operation wall times; environment setup, plots, archive export and between-step verification overhead are not training time.",
        "export_policy": "One primary report evidence tree plus comparison artifacts; independent candidate source bundles remain in the session and must be transferred separately for full retrain replay.",
        "not_included": [
            "duplicate development factories",
            "second full source chain",
            "virtual environments",
            "credentials",
        ],
        "candidate_sources": {
            k: Path(v).relative_to(root).as_posix() for k, v in _descriptor(root, "candidate").items()
        },
        "real_holdout_accessed": False,
        "synthetic_holdout_accessed": True,
    }


def run_step(step, *, work_dir):
    if step not in STEPS:
        raise ValueError("Unknown stage7 lesson step: " + str(step))
    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        result = globals()["_" + step](root)
    except BaseException as exc:
        _write(
            root / (step + "_failure.json"),
            {
                "step": step,
                "status": "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed",
                "type": type(exc).__name__,
                "error": str(exc),
            },
        )
        raise
    result = {
        "purpose": "teaching",
        "synthetic": True,
        "real_holdout_accessed": False,
        "seconds": time.perf_counter() - started,
        **result,
    }
    result["synthetic_holdout_accessed"] = "holdout_snapshot" in _state(root)["paths"]
    return _clean(result)
