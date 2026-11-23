"""Offline statistical lessons: invented frozen scores, never fabricated fitted bundles."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from stockrank.calendar import weekly_windows
from stockrank.data import sha256_file
from stockrank.metrics import evaluate_predictions
from stockrank.evaluation.bootstrap import paired_interval
from stockrank.evaluation.statistics import analyze

STEPS = (
    "contracts",
    "hand_metrics",
    "weekly_weighting",
    "scale_policy",
    "synthetic_inputs",
    "weekly_metrics",
    "seed_hierarchy",
    "calendar_gaps",
    "mainline_interval",
    "extension_intervals",
    "ar1_simulation",
    "decision_boundaries",
    "read_only_artifacts",
    "resources",
)
SEED = 548705
SEEDS = (11, 29, 47, 71, 101)


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_clean(v) for v in value]
    if value is None or value is pd.NA or value is pd.NaT:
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


def _interval(ordinals, values, length, repetitions=500, confidence=0.95):
    return paired_interval(
        np.asarray(ordinals, dtype=int),
        np.asarray(values, dtype=float),
        block_length=length,
        repetitions=repetitions,
        seed=SEED,
        confidence=confidence,
    )


def _contracts(root):
    return {
        "rows": [
            {
                "family": "mainline",
                "identities": 8,
                "comparison": "L3-R3",
                "block": 4,
                "repetitions": 2000,
                "confidence": 0.95,
            },
            {
                "family": "posttraining",
                "identities": 17,
                "comparison": "H1=E-PG-C-SUP; H2=E-SPSA-C-SUP",
                "block": 8,
                "repetitions": 5000,
                "confidence": 0.975,
            },
        ],
        "sensitivity_blocks": [4, 13],
        "seeds": SEEDS,
        "source_role": "invented_frozen_score_mechanism",
        "models_fitted": 0,
        "interpretation": "Direct statistical core demonstration; these artificial scores are not fitted model predictions or a verified upstream experiment.",
    }


def _metric_rows(y):
    return pd.DataFrame(
        {
            "row_id": [f"TOY{i}|2022-01-07" for i in range(len(y))],
            "signal_session": pd.Timestamp("2022-01-07"),
            "eligible": True,
            "ranking_eligible": len(y) >= 40,
            "label": y,
        }
    )


def _hand_metrics(root):
    y = np.array([-0.02, 0.0, 0.01, 0.01, 0.03])
    p = np.array([-0.01, 0.02, 0.03, 0.03, 0.0])
    yr, pr = rankdata(y), rankdata(p)
    centered_y, centered_p = yr - yr.mean(), pr - pr.mean()
    hand_ic = float(centered_y @ centered_p / np.sqrt(centered_y @ centered_y * (centered_p @ centered_p)))
    # Repetition preserves these descriptive statistics, but creates no new independent data.
    weekly = evaluate_predictions(
        _metric_rows(np.tile(y, 10)), np.tile(p, 10), return_predictions=np.tile(p, 10)
    ).iloc[0]
    np.testing.assert_allclose(
        [weekly.rank_ic, weekly.mse, weekly.mae],
        [hand_ic, np.mean((p - y) ** 2), np.mean(abs(p - y))],
        atol=1e-14,
    )
    return {
        "rows": [
            {
                "label": a,
                "prediction": b,
                "label_rank": c,
                "prediction_rank": d,
                "squared_error": (b - a) ** 2,
                "absolute_error": abs(b - a),
            }
            for a, b, c, d in zip(y, p, yr, pr)
        ],
        "hand_rank_ic": hand_ic,
        "scipy_rank_ic": spearmanr(y, p).statistic,
        "production_week": weekly.to_dict(),
        "toy_stock_count": 5,
        "production_gate_rows": 50,
        "sample_std_example": np.std([0.1, 0.2, 0.3], ddof=1),
        "one_week_sample_std": None,
    }


def _weekly_weighting(root):
    rows = [{"week": "A", "stocks": 40, "mse": 0.0001}, {"week": "B", "stocks": 50, "mse": 0.0009}]
    return {
        "rows": rows,
        "equal_week_mse": 0.0005,
        "pooled_stock_week_mse": (40 * 0.0001 + 50 * 0.0009) / 90,
        "independent_market_weeks": 2,
        "interpretation": "Equal weeks answer the typical-week question. Pooling changes the estimand toward larger cross-sections.",
    }


def _scale_policy(root):
    y = np.linspace(-0.04, 0.04, 50)
    rows = []
    for scale in (1.0, 2.0, 5.0):
        metrics = evaluate_predictions(_metric_rows(y), scale * y, return_predictions=scale * y).iloc[0]
        rows.append({"scale": scale, "rank_ic": metrics.rank_ic, "mse": metrics.mse, "mae": metrics.mae})
    return {
        "rows": rows,
        "policies": [
            {"specification": "B0", "metrics": "MSE only", "constant": "intended zero return"},
            {
                "specification": "B1",
                "metrics": "Rank IC only",
                "constant": "momentum is a score, not a weekly return forecast",
            },
        ],
        "interpretation": "A positive scale preserves ranks but changes calibration. E MSE uses y_pred_return, never score_norm.",
    }


def _make_inputs():
    windows = weekly_windows("2021-12-20", "2024-01-01")
    windows = windows.loc[
        windows.entry_session.dt.year.isin([2022, 2023]) & windows.exit_session.lt(pd.Timestamp("2024-01-01"))
    ]
    rng = np.random.default_rng(SEED)
    panels, main, extension = [], [], []
    state = 0.0
    for t, window in enumerate(windows.itertuples(index=False)):
        x = rng.normal(size=(50, 3))
        state = 0.7 * state + 0.002 * rng.normal()
        latent = 0.018 * x[:, 0] + 0.006 * np.tanh(x[:, 1])
        label = latent + state + 0.012 * rng.normal(size=50)
        eligible = np.ones(50, dtype=bool)
        if t % 11 == 0:
            eligible[:2] = False
        if t % 13 == 0:
            label[3] = np.nan
        frame = pd.DataFrame(
            {
                "row_id": [f"SYN{i:03}|{window.signal_session:%Y-%m-%d}" for i in range(50)],
                "signal_session": window.signal_session,
                "entry_session": window.entry_session,
                "ticker": [f"SYN{i:03}" for i in range(50)],
                "eligible": eligible,
                "ranking_eligible": True,
                "label": label,
                "synthetic_momentum": x[:, 0],
            }
        )
        panels.append(frame)

        def add(target, spec, seed, values, normalized=False):
            values = np.asarray(values).copy()
            values[~eligible] = np.nan
            target.append(
                pd.DataFrame(
                    {
                        "row_id": frame.row_id,
                        "specification": spec,
                        "seed": seed,
                        "score_norm": values / 0.02 if normalized else values,
                        "y_pred_return": np.full(50, np.nan) if spec == "B1" else values,
                        "eligible": eligible,
                        "status": np.where(eligible, "ok", "signal_ineligible"),
                    }
                )
            )

        for i, spec in enumerate(("R1", "R2", "R3", "L1", "L2", "L3")):
            quality = (0.012, 0.009, 0.007, 0.010, 0.006, 0.004)[i]
            add(main, spec, None, latent + quality * rng.normal(size=50))
        add(main, "B0", None, np.zeros(50))
        add(main, "B1", None, x[:, 0])
        add(extension, "C-FROZEN", None, 0.018 * x[:, 0] + 0.010 * rng.normal(size=50), True)
        add(extension, "C-SUP", None, latent + 0.007 * rng.normal(size=50), True)
        for method in ("C-RANK", "E-PG", "E-SPSA"):
            for seed in SEEDS:
                noise = np.random.default_rng(seed * 10000 + t).normal(size=50)
                quality = {"C-RANK": 0.006, "E-PG": 0.004, "E-SPSA": 0.005}[method]
                scale = 1.7 if method == "C-RANK" else 1.0
                add(extension, method, seed, scale * (latent + quality * noise), True)
    panel = pd.concat(panels, ignore_index=True)
    calendar = pd.DataFrame(
        {
            "signal_session": windows.signal_session.to_numpy(),
            "entry_year": windows.entry_session.dt.year.to_numpy(),
        }
    )
    return panel, pd.concat(main, ignore_index=True), pd.concat(extension, ignore_index=True), calendar


def _synthetic_inputs(root):
    folder = root / "invented_inputs"
    if not (folder / "manifest.json").exists():
        folder.mkdir(parents=True, exist_ok=True)
        frames = _make_inputs()
        for name, frame in zip(("panel", "mainline", "posttraining", "calendar"), frames):
            frame.to_csv(folder / (name + ".csv"), index=False, float_format="%.17g", lineterminator="\n")
        _write(
            folder / "manifest.json",
            {
                "source_role": "invented_frozen_score_mechanism",
                "synthetic": True,
                "models_fitted": 0,
                "files": {p.name: sha256_file(p) for p in folder.glob("*.csv")},
            },
        )
    panel, main, extension, calendar = _inputs(root)
    return {
        "calendar_weeks": len(calendar),
        "panel_rows": len(panel),
        "mainline_prediction_rows": len(main),
        "extension_prediction_rows": len(extension),
        "seeds": SEEDS,
        "first_signal": calendar.signal_session.min(),
        "last_signal": calendar.signal_session.max(),
        "missing_labels": int(panel.label.isna().sum()),
        "ineligible_rows": int((~panel.eligible).sum()),
        "source_role": "invented_frozen_score_mechanism",
        "preview": panel.head(8).to_dict("records"),
        "models_fitted": 0,
    }


def _inputs(root):
    folder = root / "invented_inputs"
    if not (folder / "manifest.json").exists():
        raise ValueError("Run synthetic_inputs first")
    for name, digest in _read(folder / "manifest.json")["files"].items():
        if sha256_file(folder / name) != digest:
            raise ValueError("Invented input SHA-256 mismatch: " + name)
    results = []
    for name in ("panel", "mainline", "posttraining", "calendar"):
        frame = pd.read_csv(
            folder / (name + ".csv"),
            converters={n: lambda v: float(v or "nan") for n in ("label", "score_norm", "y_pred_return")},
        )
        for column in ("signal_session", "entry_session"):
            if column in frame:
                frame[column] = pd.to_datetime(frame[column])
        results.append(frame)
    return results


def _weekly_metrics(root):
    panel, main, _, calendar = _inputs(root)
    first = calendar.signal_session.iloc[0]
    rows = panel.loc[panel.signal_session.eq(first)]
    prediction = main.loc[main.specification.eq("R3")].set_index("row_id").loc[rows.row_id]
    measured = evaluate_predictions(
        rows, prediction.score_norm.to_numpy(), return_predictions=prediction.y_pred_return.to_numpy()
    )
    return {
        "rows": measured.to_dict("records"),
        "missing_label_still_predicted": int(
            (rows.label.isna().to_numpy() & np.isfinite(prediction.score_norm)).sum()
        ),
        "interpretation": "Signal eligibility is decided before observing labels. A missing label excludes a realized metric pair, not the frozen prediction.",
    }


def _seed_hierarchy(root):
    y = np.array([0.0, 1.0, 2.0])
    predictions = np.array([[0.0, 2.0, 1.0], [1.0, 0.0, 2.0]])
    seed_ic = [spearmanr(y, p).statistic for p in predictions]
    return {
        "rows": [
            {"seed": i, "rank_ic": ic, "prediction": p.tolist()}
            for i, (ic, p) in enumerate(zip(seed_ic, predictions))
        ],
        "mean_seed_ic": np.mean(seed_ic),
        "ensemble_ic": spearmanr(y, predictions.mean(axis=0)).statistic,
        "market_histories": 1,
        "required_final_seeds": SEEDS,
        "missing_seed_rule": "Any required unavailable seed makes that method-week unavailable; do not average four as though five succeeded.",
    }


def _calendar_gaps(root):
    samples = {
        "two_segments_with_short_tail": (
            np.r_[np.arange(10), np.arange(12, 15)],
            np.linspace(-0.01, 0.03, 13),
            4,
        ),
        "one_exact_block": (np.arange(4), np.arange(4) * 0.01, 4),
        "constant_but_resampleable": (np.arange(12), np.full(12, 0.01), 4),
    }
    rows = []
    for name, (axis, values, length) in samples.items():
        rows.append({"case": name, **_interval(axis, values, length)})
    holiday = pd.to_datetime(["2023-03-31", "2023-04-06", "2023-04-14"])
    mondays = holiday - pd.to_timedelta(holiday.day_of_week, unit="D")
    ordinal = (mondays - pd.Timestamp("1970-01-05")).days // 7
    return {
        "rows": rows,
        "holiday_axis": [{"signal_session": d, "week_ordinal": o} for d, o in zip(holiday, ordinal)],
        "interpretation": "Thursday before Good Friday is still the weekly signal. Calendar ordinals, not observed-row position or exact seven-day date gaps, define adjacency.",
    }


def _analysis(root, family):
    folder = root / "statistics" / family
    panel, main, extension, calendar = _inputs(root)
    if (folder / "manifest.json").exists():
        for name, digest in _read(folder / "manifest.json")["files"].items():
            if sha256_file(folder / name) != digest:
                raise ValueError("Cached teaching statistics SHA-256 mismatch: " + name)
        return _read(folder / "results.json")
    results = analyze(family, panel, main if family == "mainline" else extension, calendar, "in_sample")
    saved = {
        name: frame.to_dict("records") if isinstance(frame, pd.DataFrame) else frame
        for name, frame in results.items()
    }
    _write(folder / "results.json", saved)
    for name in ("weekly_metrics", "method_weekly_metrics", "paired_differences"):
        results[name].to_csv(folder / (name + ".csv"), index=False, float_format="%.17g", lineterminator="\n")
    _write(
        folder / "manifest.json",
        {
            "purpose": "invented_score_statistics",
            "files": {
                path.name: sha256_file(path)
                for path in folder.iterdir()
                if path.is_file() and path.name != "manifest.json"
            },
        },
    )
    return _clean(saved)


def _mainline_interval(root):
    result = _analysis(root, "mainline")
    return {
        "rows": result["summary"]["specifications"],
        "weekly": result["method_weekly_metrics"],
        "comparison": result["summary"]["primary_comparisons"][0],
        "paired": result["paired_differences"],
        "interval": result["bootstrap_results"]["comparisons"]["L3-R3"]["4"],
        "protocol": result["bootstrap_results"],
        "models_fitted": 0,
    }


def _extension_intervals(root):
    result = _analysis(root, "posttraining")
    intervals = [
        {"comparison": name, **item}
        for name, blocks in result["bootstrap_results"]["comparisons"].items()
        for item in blocks.values()
    ]
    return {
        "rows": intervals,
        "comparisons": result["summary"]["primary_comparisons"],
        "weekly": result["method_weekly_metrics"],
        "seed_rows": result["seed_breakdown"]["rows"],
        "shared_primary_sampling": intervals[0]["resampling_indices_sha256"]
        == intervals[3]["resampling_indices_sha256"],
        "required_seeds": SEEDS,
        "models_fitted": 0,
    }


def _ar1_simulation(root):
    path = root / "mechanisms/ar1.json"
    if path.exists():
        return _read(path)
    rng = np.random.default_rng(SEED)
    n, experiments, repetitions, phi = 104, 64, 500, 0.7
    output = []
    first = None
    for run in range(experiments):
        values = np.empty(n)
        values[0] = rng.normal()
        for t in range(1, n):
            values[t] = phi * values[t - 1] + np.sqrt(1 - phi**2) * rng.normal()
        if first is None:
            first = values.copy()
        for length in (1, 8):
            result = paired_interval(
                np.arange(n),
                values,
                block_length=length,
                repetitions=repetitions,
                seed=SEED + run,
                confidence=0.95,
            )
            output.append(
                {
                    "simulation": run,
                    "block_length": length,
                    "sample_mean": float(values.mean()),
                    "lower": result["lower"],
                    "upper": result["upper"],
                    "covers_true_zero": result["lower"] <= 0 <= result["upper"],
                    "width": result["upper"] - result["lower"],
                }
            )
    frame = pd.DataFrame(output)
    summaries = [
        {"block_length": length, "coverage": rows.covers_true_zero.mean(), "mean_width": rows.width.mean()}
        for length, rows in frame.groupby("block_length")
    ]
    h = np.arange(1, n)
    result = {
        "rows": output,
        "summary": summaries,
        "first_series": first,
        "phi": phi,
        "n": n,
        "simulations": experiments,
        "resamples_per_interval": repetitions,
        "actual_interval_calls": 2 * experiments,
        "actual_resampled_repetitions": 2 * experiments * repetitions,
        "exact_variance_of_mean": float((n + 2 * np.sum((n - h) * phi**h)) / n**2),
        "iid_variance_of_mean": 1 / n,
        "interpretation": "A repeated synthetic mechanism, not a formal experiment budget. Coverage is a noisy empirical frequency; MBB is not guaranteed wider or correct in every sample.",
    }
    _write(path, result)
    return result


def _decision_boundaries(root):
    result = _analysis(root, "posttraining")
    rows = result["summary"]["primary_comparisons"]
    return {
        "rows": rows,
        "coverage_boundary": [{"excluded": n, "expected": 100, "unstable": n / 100 > 0.05} for n in (5, 6)],
        "conditions": [
            "prespecified mean IC effect >= .005",
            "corrected primary lower bound > 0",
            "positive in both test years",
            "positive in >=4 of5 final seeds",
            "report MSE deterioration >5%",
        ],
        "claim_authorized": False,
        "interpretation": "These are registered project criteria, not general statistical laws. This in-sample synthetic lesson cannot satisfy final-test confirmation, whatever the numbers.",
    }


def _read_only_artifacts(root):
    from stockrank.evaluation.adapters import load_evaluation_input
    from stockrank.evaluation.runner import run_evaluation, verify_evaluation

    panel, main, extension, calendar = _inputs(root)
    settings_path = root / "package_sources.json"
    settings = _read(settings_path) if settings_path.exists() else {}
    saved_path = root / "package_runs.json"
    saved = _read(saved_path) if saved_path.exists() else {}
    rows = []
    for family in ("mainline", "posttraining"):
        source = settings.get(family, "")
        if not source:
            rows.append(
                {
                    "family": family,
                    "status": "not_requested",
                    "reason": "Configure an existing verified synthetic predictions bundle; never fabricate one from the invented score table.",
                }
            )
            continue
        inputs = load_evaluation_input(family, "predictions", Path(source))
        if inputs.origin != "synthetic":
            raise ValueError("This teaching notebook accepts only explicitly synthetic upstream packages")
        before = sha256_file(Path(source) / "manifest.json")
        if family in saved:
            destination = root / saved[family]
        else:
            destination = run_evaluation(family, "predictions", source, root / "package_evaluations" / family)
            saved[family] = destination.relative_to(root).as_posix()
            _write(saved_path, saved)
        verified = verify_evaluation(family, destination)
        if verified["source_manifest_sha256"] != before:
            raise ValueError("Configured input differs from the cached report; start a new teaching session")
        assert sha256_file(Path(source) / "manifest.json") == before
        with TemporaryDirectory(dir=root, prefix="tamper-") as temporary:
            copied = Path(temporary) / "copy"
            shutil.copytree(destination, copied)
            changed = copied / "summary.json"
            changed.chmod(0o644)
            changed.write_text(changed.read_text() + " ")
            try:
                verify_evaluation(family, copied)
            except ValueError as exc:
                rejection = {"type": type(exc).__name__, "message": str(exc)}
            else:
                raise AssertionError("Damaged report unexpectedly passed verification")
        rows.append(
            {
                "family": family,
                "status": verified["status"],
                "source_origin": inputs.origin,
                "evaluation_path": destination.relative_to(root).as_posix(),
                "input_manifest_unchanged": True,
                "tamper_rejection": rejection,
                "models_fitted": False,
                "purpose": verified["purpose"],
            }
        )
    return {
        "rows": rows,
        "default_core_verified": True,
        "source_role": "invented_frozen_score_mechanism",
        "interpretation": "Optional rows use genuine upstream bundles and the production runner/verifier. The default long-series scores exercise the statistics core and are separately labeled teaching inputs.",
    }


def _resources(root):
    _inputs(root)
    files = {
        p.relative_to(root).as_posix(): sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / "manifest.json" and p.name != "package_sources.json"
    }
    _write(
        root / "manifest.json",
        {
            "purpose": "synthetic_statistics_teaching",
            "synthetic": True,
            "models_fitted": 0,
            "holdout_accessed": False,
            "source_role": "invented_frozen_score_mechanism",
            "files": files,
        },
    )
    return {
        "artifact_paths": [root.relative_to(root.parent).as_posix()],
        "artifact_files": len(files),
        "rows": _read(root / "ledger.json") if (root / "ledger.json").exists() else [],
        "models_fitted": 0,
        "core_resampling_budget": {"mainline": 2000, "posttraining": 2 * 3 * 5000, "AR1": 64 * 2 * 500},
        "interpretation": "Verification may replay statistics. These costs are separate from upstream fitting and optional package verification; no wall-clock or training cost is fabricated.",
    }


def run_step(step, *, work_dir):
    if step not in STEPS:
        raise ValueError("Unknown stage5 teaching step")
    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    result = globals()["_" + step](root)
    if step != "resources":
        path = root / "ledger.json"
        ledger = _read(path) if path.exists() else []
        ledger.append(
            {"step": step, "status": "completed", "seconds": time.perf_counter() - start, "models_fitted": 0}
        )
        _write(path, ledger)
    return _clean({"purpose": "teaching", "synthetic": True, "holdout_accessed": False, **result})
