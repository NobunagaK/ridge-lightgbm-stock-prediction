"""Backtest lessons: independent hand examples and genuine synthetic upstream artifacts.

Training belongs to the explicitly disclosed prerequisite builder. All portfolio
examples and reports call the production accounting and verification functions.
"""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd

from stockrank.calendar import trading_schedule, weekly_windows
from stockrank.data import sha256_file

STEPS = (
    "contracts",
    "hand_portfolio",
    "cost_arithmetic",
    "rebalance",
    "timing",
    "missing_quotes",
    "baseline_ties",
    "synthetic_inputs",
    "mainline_backtest",
    "extension_backtest",
    "path_metrics",
    "artifacts",
    "resources",
)


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(item) for item in value]
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_clean(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _state(root):
    path = root / "state.json"
    return _read(path) if path.exists() else {}


def _remember(root, **values):
    state = _state(root)
    state.update(values)
    _write(root / "state.json", state)


def _tables(result):
    return {
        name: value.to_dict("records") if isinstance(value, pd.DataFrame) else value
        for name, value in result.items()
    }


def _toy_inputs(weeks=2):
    windows = weekly_windows("2021-12-30", "2022-02-01").iloc[:weeks].copy()
    sessions = trading_schedule(
        windows.entry_session.iloc[0], windows.exit_session.iloc[-1] + pd.Timedelta(days=1)
    ).index
    tickers = ["SYN_A", "SYN_B"]
    opens = pd.DataFrame(100.0, index=sessions, columns=tickers)
    closes = opens.copy()
    signals = pd.DataFrame(
        [
            {
                "signal_session": date,
                "ticker": ticker,
                "eligible": True,
                "score_norm": 2.0 if ticker == "SYN_A" else 1.0,
            }
            for date in windows.signal_session
            for ticker in tickers
        ]
    )
    return windows[["signal_session", "entry_session", "exit_session"]], signals, opens, closes


def _simulate(windows, signals, opens, closes, *, specification="B2", cost_bps=0):
    from stockrank.backtest.accounting import simulate_account

    return simulate_account(
        windows,
        signals,
        opens,
        closes,
        specification=specification,
        seed=None,
        cost_bps=cost_bps,
        min_stocks=2,
    )


def _contracts(root):
    return {
        "rows": [
            {
                "layer": "prediction",
                "question": "Which stock ranks above another this week?",
                "evidence": "Rank IC / return error",
            },
            {
                "layer": "execution",
                "question": "What can the frozen order actually trade at the next open?",
                "evidence": "orders / fills / cash",
            },
            {
                "layer": "accounting",
                "question": "What is the daily marked value after fees?",
                "evidence": "holdings / daily NAV / drawdown",
            },
        ],
        "cost_bps": [0, 10, 25],
        "primary_mainline_accounts": ["R3", "L3", "B1", "B2"],
        "all_mainline_accounts": ["R1", "R2", "R3", "L1", "L2", "L3", "B1", "B2"],
        "baseline_not_traded": "B0 is a zero-return prediction benchmark, not a ranking portfolio",
        "initial_nav": 1.0,
        "cash_return": 0.0,
        "research_signal_gate": 40,
        "small_mechanism_signal_gate": 2,
        "formal_research_executed": False,
    }


def _hand_portfolio(root):
    windows, signals, opens, closes = _toy_inputs(1)
    after = opens.index[1:]
    opens.loc[after, "SYN_A"] = 120.0
    closes.loc[:, "SYN_A"] = 120.0
    result = _simulate(windows, signals, opens, closes)
    return {
        **_tables(result),
        "hand": {
            "initial_units_A": 0.5 / 100,
            "initial_units_B": 0.5 / 100,
            "ending_nav": 0.5 * 1.2 + 0.5,
            "pre_liquidation_weight_A": 6 / 11,
            "pre_liquidation_weight_B": 5 / 11,
        },
        "interpretation": "Fixed adjusted-price units drift in weight when prices move. B2 starts equal-weight; it does not remain equal-weight between trades.",
    }


def _cost_arithmetic(root):
    from stockrank.backtest.accounting import solve_post_cost_ratio, solve_post_cost_ratio_bisection

    rows = []
    for bps in (0, 10, 25):
        c = bps / 10000
        z = solve_post_cost_ratio(np.zeros(2), np.array([0.5, 0.5]), cost_rate=c)
        windows, signals, opens, closes = _toy_inputs(1)
        result = _simulate(windows, signals, opens, closes, cost_bps=bps)
        rows.append(
            {
                "cost_bps": bps,
                "exact_entry_z": 1 / (1 + c),
                "solver_entry_z": z,
                "entry_cost_fraction": c / (1 + c),
                "flat_price_roundtrip_nav": (1 - c) / (1 + c),
                "simulated_summary": result["summary"],
            }
        )
    mechanisms = []
    for name, pre, target in (
        ("60_40_to_50_50", [0.6, 0.4], [0.5, 0.5]),
        ("full_replacement", [1.0, 0.0], [0.0, 1.0]),
    ):
        z = solve_post_cost_ratio(pre, target, cost_rate=0.001)
        reference = solve_post_cost_ratio_bisection(pre, target, cost_rate=0.001)
        q = float(np.abs(z * np.asarray(target) - np.asarray(pre)).sum())
        mechanisms.append(
            {
                "case": name,
                "pre_weights": pre,
                "target_weights": target,
                "z": z,
                "bisection_z": reference,
                "traded_fraction": q,
                "equation_residual": z + 0.001 * q - 1,
            }
        )
    return {
        "rows": rows,
        "mechanisms": mechanisms,
        "equation": "z = 1 - c * sum(abs(z * target - pre_weight))",
        "not_half_turnover": "Buy and sell notionals are both charged; do not divide their sum by two.",
    }


def _rebalance(root):
    windows, signals, opens, closes = _toy_inputs(2)
    second_entry = windows.entry_session.iloc[1]
    opens.loc[opens.index >= second_entry, "SYN_A"] = 120.0
    closes.loc[closes.index >= second_entry, "SYN_A"] = 120.0
    result = _simulate(windows, signals, opens, closes)
    return {
        **_tables(result),
        "hand_pre_weights": [6 / 11, 5 / 11],
        "hand_second_rebalance_fraction": abs(0.5 - 6 / 11) + abs(0.5 - 5 / 11),
        "wrong_previous_target_fraction": 0.0,
        "interpretation": "The membership list can be unchanged while actual holdings require trades. Compute pre-trade weights from units and current executable prices.",
    }


def _timing(root):
    windows, signals, opens, closes = _toy_inputs(1)
    final = windows.exit_session.iloc[-1]
    opens.loc[final, :] = 105.0
    closes.loc[final, :] = 200.0
    result = _simulate(windows, signals, opens, closes, cost_bps=10)
    return {
        **_tables(result),
        "window": windows.to_dict("records"),
        "final_open": 105.0,
        "unused_final_day_close": 200.0,
        "hand_final_nav": 1.05 * 0.999 / 1.001,
        "interpretation": "The final open exits the position. A later close is not held and must not create a second terminal return. Initial open is a drawdown anchor.",
    }


def _missing_quotes(root):
    records = []
    for case in ("new_buy_open_missing", "held_close_missing", "held_exit_open_missing"):
        windows, signals, opens, closes = _toy_inputs(1)
        if case == "new_buy_open_missing":
            opens.loc[windows.entry_session.iloc[0], "SYN_A"] = np.nan
        elif case == "held_close_missing":
            closes.loc[closes.index[2], "SYN_A"] = np.nan
        else:
            opens.loc[windows.exit_session.iloc[0], "SYN_A"] = np.nan
        result = _simulate(windows, signals, opens, closes, specification="R3", cost_bps=10)
        records.append({"case": case, **_tables(result)})
    return {
        "rows": [{"case": row["case"], **row["summary"]} for row in records],
        "cases": records,
        "interpretation": "A blocked new purchase retains its reserved cash, without substituting tomorrow's winner. A held position lacking a required valuation invalidates the complete-account claim; retain its prefix and reason.",
    }


def _baseline_ties(root):
    windows, signals, opens, closes = _toy_inputs(1)
    signals["score_norm"] = 1.0
    ranked = _simulate(windows, signals, opens, closes, specification="B1")
    equal = _simulate(windows, signals, opens, closes, specification="B2")
    below = signals.copy()
    below.loc[below.ticker.eq("SYN_B"), "eligible"] = False
    cash = _simulate(windows, below, opens, closes, specification="B1")
    missing = signals.copy()
    missing.loc[missing.ticker.eq("SYN_A"), "score_norm"] = np.nan
    bad = _simulate(windows, missing, opens, closes, specification="B1")
    try:
        _simulate(windows, signals, opens, closes, specification="B0")
    except ValueError as exc:
        b0 = str(exc)
    else:
        raise AssertionError("B0 must not become a ranking portfolio")
    return {
        "ranked": _tables(ranked),
        "below_gate": _tables(cash),
        "missing_score": _tables(bad),
        "b0_rejection": b0,
        "equal_weight": _tables(equal),
        "expected_first_ticker": "SYN_A",
        "mechanism_gate": 2,
        "interpretation": "The accounting tie break uses ticker order, while Spearman still uses average ranks. B2 ignores scores and holds every signal-eligible stock equally.",
    }


def _synthetic_inputs(root):
    from .stage6_inputs import create_backtest_inputs

    sources = create_backtest_inputs(root / "upstream")
    paths = {
        key: Path(value).resolve().relative_to(root).as_posix()
        for key, value in sources.items()
        if key.endswith("_dir")
    }
    _remember(root, sources=paths)
    development = Path(sources["posttraining_validation_dir"])
    final = Path(sources["posttraining_models_dir"])
    development_manifest = _read(development / "manifest.json")
    final_manifest = _read(final / "manifest.json")
    return {
        "paths": paths,
        "factory_summary": _read(sources["summary_path"]),
        "extension_prerequisite": {
            "core_curves": len(_read(development / "trials.json")),
            "ablations": len(_read(development / "ablations.json")),
            "final_predictors": len(_read(final / "models.json")),
            "development_resources": development_manifest["resources"],
            "final_resources": final_manifest["resources"],
        },
        "interpretation": "This prerequisite really generates synthetic OHLC, the bound panel, fitted models and frozen predictions. Its fitting cost is separate from the zero-fit backtest.",
    }


def _source(root, name):
    state = _state(root)
    if "sources" not in state or name not in state["sources"]:
        raise ValueError("Run synthetic_inputs before the package backtest")
    path = (root / state["sources"][name]).resolve()
    if not path.is_relative_to(root) or not path.is_dir():
        raise ValueError("Prerequisite package is missing from this teaching session")
    return path


def _backtest(root, family):
    from stockrank.backtest.runner import run_backtest, verify_backtest

    state = _state(root)
    key = family + "_backtest"
    reused = key in state
    if reused:
        path = root / state[key]["path"]
        if sha256_file(path / "manifest.json") != state[key]["manifest_sha256"]:
            raise ValueError("Verified teaching backtest manifest changed")
        manifest = _read(path / "manifest.json")
    else:
        path = run_backtest(
            family,
            "predictions",
            _source(root, family + "_predictions_dir"),
            _source(root, "snapshot_dir"),
            root / "backtests" / family,
        )
        manifest = verify_backtest(family, path)
        _remember(
            root,
            **{
                key: {
                    "path": path.resolve().relative_to(root).as_posix(),
                    "manifest_sha256": sha256_file(path / "manifest.json"),
                }
            },
        )
    if manifest["source_manifest_sha256"] != sha256_file(
        _source(root, family + "_predictions_dir") / "manifest.json"
    ) or manifest["snapshot_manifest_sha256"] != sha256_file(_source(root, "snapshot_dir") / "manifest.json"):
        raise ValueError("Cached backtest no longer matches the configured source packages")
    frames, counts = {}, {}
    for name in ("orders", "trades", "holdings", "rebalances", "daily_nav", "summary"):
        relative = name + (".json" if name == "summary" else ".csv")
        if sha256_file(path / relative) != manifest["files"][relative]:
            raise ValueError("Verified teaching backtest report changed: " + relative)
        if name == "summary":
            continue
        frame = pd.read_csv(path / relative)
        counts[name] = len(frame)
        # Full ledgers remain in the verified ZIP; the teaching transport needs
        # full paths and rebalance points, not every stock-level holding row.
        frames[name] = (frame.head(16) if name in {"orders", "trades", "holdings"} else frame).to_dict(
            "records"
        )
    header = {
        key: manifest[key]
        for key in (
            "family",
            "purpose",
            "origin",
            "status",
            "account_count",
            "models_fitted",
            "holdout_accessed",
            "calendar_and_prices",
        )
    }
    return {
        "path": path.relative_to(root).as_posix(),
        "reused": reused,
        "manifest": header,
        "summary": _read(path / "summary.json"),
        "ledger_rows": counts,
        **frames,
    }


def _mainline_backtest(root):
    return _backtest(root, "mainline")


def _extension_backtest(root):
    return _backtest(root, "posttraining")


def _ranking_cost_trap():
    """An intentionally ideal ranker can lose after frequent trading costs."""
    from stockrank.backtest.accounting import simulate_account
    from stockrank.metrics import evaluate_predictions

    windows = weekly_windows("2021-12-30", "2022-02-01").iloc[:3][
        ["signal_session", "entry_session", "exit_session"]
    ]
    sessions = trading_schedule(
        windows.entry_session.iloc[0], windows.exit_session.iloc[-1] + pd.Timedelta(days=1)
    ).index
    tickers = [f"IDEAL{i:02d}" for i in range(50)]
    opens = pd.DataFrame(np.nan, index=sessions, columns=tickers)
    closes = opens.copy()
    levels = np.full(50, 100.0)
    signal_frames, weekly = [], []
    for number, window in enumerate(windows.itertuples(index=False)):
        # The score is designed together with this toy market; it is not a
        # trained predictor or a deployable information-time claim.
        returns = np.roll(np.linspace(-0.0005, 0.0005, 50), 10 * number)
        held_dates = (sessions >= window.entry_session) & (sessions < window.exit_session)
        opens.loc[held_dates, :] = levels
        closes.loc[held_dates, :] = levels
        next_levels = levels * (1 + returns)
        opens.loc[window.exit_session, :] = next_levels
        closes.loc[window.exit_session, :] = next_levels
        frame = pd.DataFrame(
            {
                "ticker": tickers,
                "signal_session": window.signal_session,
                "eligible": True,
                "score_norm": returns,
            }
        )
        signal_frames.append(frame)
        rows = pd.DataFrame(
            {
                "row_id": [f"{ticker}|{window.signal_session:%Y-%m-%d}" for ticker in tickers],
                "signal_session": window.signal_session,
                "eligible": True,
                "ranking_eligible": True,
                "label": next_levels / levels - 1,
            }
        )
        metric = evaluate_predictions(rows, returns).iloc[0]
        weekly.append(
            {
                "signal_session": window.signal_session,
                "rank_ic": metric.rank_ic,
                "top_tickers": frame.sort_values("score_norm", ascending=False).ticker.head(10).tolist(),
            }
        )
        levels = next_levels
    signals = pd.concat(signal_frames, ignore_index=True)
    scenarios = []
    for cost in (0, 10, 25):
        result = simulate_account(
            windows, signals, opens, closes, specification="R3", seed=None, cost_bps=cost, min_stocks=40
        )
        scenarios.append({"cost_bps": cost, **_tables(result)})
    return {
        "weekly": weekly,
        "scenarios": scenarios,
        "stocks": 50,
        "interpretation": "Ideal ranks are invented for this mechanism; returns are too small to pay for replacing the entire top-10 basket. No fitted or market performance is claimed.",
    }


def _daily_drawdown_trap():
    """A recovered midweek close loss disappears under weekly-only sampling."""
    windows, signals, opens, closes = _toy_inputs(1)
    closes.loc[closes.index[2], :] = 60.0
    result = _simulate(windows, signals, opens, closes, cost_bps=0)
    daily = result["daily_nav"]
    last_held_close = daily.loc[daily.event.eq("close"), "session"].iloc[-1]
    sampled = daily.loc[
        daily.event.isin(["initial_open", "final_open"])
        | (daily.event.eq("close") & daily.session.eq(last_held_close))
    ]
    nav = sampled.nav.to_numpy()
    weekly_mdd = float(np.max(1 - nav / np.maximum.accumulate(nav)))
    return {
        **_tables(result),
        "weekly_sample": sampled.to_dict("records"),
        "weekly_sample_max_drawdown": weekly_mdd,
        "daily_max_drawdown": result["summary"]["max_drawdown"],
        "interpretation": "The Wednesday close falls to .6 and recovers before Friday. Daily drawdown is 40%; weekly endpoint sampling reports 0% and misses the loss.",
    }


def _path_metrics(root):
    main = _backtest(root, "mainline")
    extension = _backtest(root, "posttraining")
    return {
        "mainline_accounts": main["summary"]["accounts"],
        "ranking_cost_trap": _ranking_cost_trap(),
        "daily_drawdown_trap": _daily_drawdown_trap(),
        "extension_seed_summary": extension["summary"]["seed_summary"],
        "hand": {
            "values": [1.0, 1.2, 0.9, 1.1],
            "running_peaks": [1.0, 1.2, 1.2, 1.2],
            "drawdown_at_trough": 0.9 / 1.2 - 1,
            "maximum_drawdown": 1 - 0.9 / 1.2,
        },
        "cagr_formula": "(ending_nav / initial_nav) ** (365.25 / actual_calendar_days) - 1",
        "interpretation": "A short synthetic span can annualize to an extreme CAGR. Read duration and cumulative return beside it; seed dispersion describes algorithm variation, not independent market histories.",
    }


def _artifacts(root):
    from stockrank.backtest.runner import verify_backtest

    rows = []
    for family in ("mainline", "posttraining"):
        result = _backtest(root, family)
        original = root / result["path"]
        before = sha256_file(original / "manifest.json")
        with TemporaryDirectory(dir=root, prefix="backtest-tamper-") as temporary:
            copied = Path(temporary) / "moved"
            shutil.copytree(original, copied)
            verify_backtest(family, copied)
            altered = copied / "daily_nav.csv"
            altered.chmod(0o644)
            altered.write_text(altered.read_text() + "\n", encoding="utf-8")
            try:
                verify_backtest(family, copied)
            except ValueError as exc:
                rejection = str(exc)
            else:
                raise AssertionError("Tampered daily NAV unexpectedly passed replay")
        assert sha256_file(original / "manifest.json") == before
        rows.append(
            {
                "family": family,
                "moved_package_verified": True,
                "tamper_rejected": rejection,
                "source_manifest_unchanged": True,
                "backtest_models_fitted": 0,
            }
        )
    return {
        "rows": rows,
        "interpretation": "Portable retained input, metadata and replay establish reproducibility, not a trusted signature or evidence of market profitability.",
    }


def _resources(root):
    files = {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path != root / "manifest.json"
    }
    _write(
        root / "manifest.json",
        {
            "purpose": "synthetic_backtest_teaching",
            "synthetic": True,
            "holdout_accessed": False,
            "files": files,
        },
    )
    return {
        "artifact_paths": [root.relative_to(root.parent).as_posix()],
        "artifact_files": len(files),
        "rows": _read(root / "ledger.json") if (root / "ledger.json").exists() else [],
        "scope": "Prerequisite fitting and backtest-only calculation are separately identified. Environment setup, plotting and browser actions are outside these step timings.",
    }


def run_step(step, *, work_dir):
    if step not in STEPS:
        raise ValueError("Unknown stage6 teaching step")
    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    result = globals()["_" + step](root)
    if step != "resources":
        path = root / "ledger.json"
        rows = _read(path) if path.exists() else []
        rows.append(
            {
                "step": step,
                "seconds": time.perf_counter() - start,
                "status": "completed",
                "scope": (
                    "synthetic_prerequisite_fitting"
                    if step == "synthetic_inputs"
                    else "backtest_or_mechanism_no_fit"
                ),
            }
        )
        _write(path, rows)
    return _clean({"purpose": "teaching", "synthetic": True, "holdout_accessed": False, **result})
