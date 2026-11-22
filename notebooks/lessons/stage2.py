"""Independent synthetic lessons for time splits and frozen preprocessing."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from stockrank.calendar import weekly_windows
from stockrank.data import sha256_file
from stockrank.features import FEATURES, FEATURE_GROUPS
from stockrank.folds import load_fold, prepare_folds, verify_folds
from stockrank.preprocessing import FoldPreprocessor
from stockrank.splits import split_panel, validate_panel


STEPS = (
    "timeline", "membership", "strict_cutoff", "eligibility", "quantiles",
    "variance", "frozen_transform", "leakage", "persistence", "fold_bundle",
)
NY = "America/New_York"


def _clean(value):
    """Keep unavailable values as JSON null, never the strings NaN or NaT."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(v) for v in value]
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if value is pd.NaT or value is pd.NA or value is None:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def _records(frame):
    return frame.to_dict(orient="records")


def _panel():
    """Use real session timestamps but explicitly invented feature/label values."""
    wanted = {
        "2015-12-31", "2016-01-08", "2019-12-20", "2019-12-27",
        "2020-01-03", "2020-12-24", "2020-12-31", "2021-01-08",
        "2021-07-02", "2022-01-07", "2022-07-01", "2023-01-06", "2023-12-22",
    }
    calendar = weekly_windows("2015-12-01", "2024-01-01")
    calendar = calendar[calendar.signal_session.dt.strftime("%Y-%m-%d").isin(wanted)]
    assert len(calendar) == len(wanted)
    rows = []
    for week, window in enumerate(calendar.to_dict(orient="records")):
        for stock, ticker in enumerate(("SYNAAA", "SYNBBB")):
            available = window["exit_session"] < pd.Timestamp("2024-01-01")
            rows.append({
                **window, "ticker": ticker, "feature_time_max": window["signal_time"],
                "label_maturity_time": window["exit_time"],
                "label_available_time": window["exit_time"] if available else pd.NaT,
                "label": .001 * (week + 1) * (1 if stock == 0 else -1) if available else np.nan,
                "quote_valid": True, "history_61_valid": True, "eligible": True,
                "label_available": available, "supervised_eligible": available,
                "eligible_count": 2, "ranking_eligible": False,
                "eligibility_reason": "",
                "label_reason": "" if available else "exit_outside_development",
                **{name: float((week + 1) * (column + 1) + stock * .5)
                   for column, name in enumerate(FEATURES)},
            })
    return validate_panel(pd.DataFrame(rows))


def _values():
    return pd.DataFrame({"trend": [0., 10., 20., 30., 100.], "constant": [7.] * 5})


def _future():
    return pd.DataFrame({"trend": [-1e6, 15., 1e6], "constant": [-999., 7., 999.]})


def _processor():
    return FoldPreprocessor.fit(_values(), ("trend", "constant"))


def _timeline():
    panel = _panel()
    rows = []
    for year in range(2020, 2024):
        split = split_panel(panel, year)
        assert (split.train.label_available_time < pd.Timestamp(f"{year}-01-01", tz=NY)).all()
        assert set(split.train.row_id).isdisjoint(split.validation.row_id)
        rows.append({"fold": f"V{year - 2019}", "train_start": 2016,
                     "validation_start": year, "validation_end": year + 1,
                     "train_rows": len(split.train), "validation_rows": len(split.validation),
                     "excluded_rows": split.metadata["excluded_rows"]})
    return {"folds": rows, "test_start": 2024, "test_end": 2026,
            "panel_rows": len(panel), "holdout_accessed": False}


def _membership():
    panel = _panel()
    split = split_panel(panel, 2020)
    decisions = split.assignments.copy()
    decisions["signal_year"] = decisions.signal_session.dt.year
    decisions["entry_year"] = decisions.entry_session.dt.year
    by_key = decisions.set_index("row_id")
    assert by_key.loc["SYNAAA|2015-12-31", "split"] == "train"
    assert by_key.loc["SYNAAA|2019-12-27", "exclusion_reason"] == "label_not_mature_before_validation"
    assert by_key.loc["SYNAAA|2020-12-24", "exclusion_reason"] == "holding_period_crosses_validation_end"
    v2 = split_panel(panel, 2021)
    assert "SYNAAA|2020-12-31" in set(v2.validation.row_id)
    assert len(decisions) == len(panel)
    return {"rows": _records(decisions[["row_id", "signal_session", "entry_session", "exit_session",
                                         "signal_year", "entry_year", "candidate_role", "split",
                                         "exclusion_reason"]]),
            "counts": _records(decisions.groupby("split").size().rename("rows").reset_index()),
            "v2_cross_year": _records(v2.assignments.loc[
                v2.assignments.row_id.str.endswith("2020-12-31"),
                ["row_id", "candidate_role", "split"]]),
            "metadata": split.metadata}


def _strict_cutoff():
    # Midnight probes test the comparator; they are not actual exchange opens.
    source = _panel()
    source = source[source.signal_session.eq(pd.Timestamp("2019-12-27"))].copy()
    cutoff = pd.Timestamp("2020-01-01", tz=NY).tz_convert("UTC")
    cases = []
    for seconds in (-1, 0, 1):
        frame = source.copy(deep=True)
        maturity = cutoff + pd.Timedelta(seconds=seconds)
        frame["exit_time"] = maturity
        frame["exit_session"] = maturity.tz_convert(NY).tz_localize(None).normalize()
        frame["label_maturity_time"] = maturity
        frame["label_available_time"] = maturity
        split = split_panel(frame, 2020)
        assert len(split.train) == (2 if seconds < 0 else 0)
        cases.append({"offset_seconds": seconds, "maturity_utc": maturity,
                      "maturity_ny": maturity.tz_convert(NY), "train_rows": len(split.train),
                      "strict_before": maturity < cutoff, "incorrect_less_equal": maturity <= cutoff,
                      "reason": split.assignments.exclusion_reason.iloc[0]})
    wrong_cutoff = pd.Timestamp("2020-01-01", tz="UTC")
    winter = pd.Timestamp("2020-01-01", tz=NY)
    summer = pd.Timestamp("2020-07-01", tz=NY)
    return {"cutoff_utc": cutoff, "cutoff_ny": cutoff.tz_convert(NY), "cases": cases,
            "wrong_utc_cutoff": wrong_cutoff, "cutoff_error_hours": (cutoff - wrong_cutoff).total_seconds() / 3600,
            "timezone_examples": [
                {"ny": stamp, "utc": stamp.tz_convert("UTC")}
                for stamp in (winter, summer)],
            "boundary_probe_not_market_timestamps": True}


def _eligibility():
    panel = _panel()
    for signal in ("2019-12-20", "2020-01-03"):
        mask = panel.ticker.eq("SYNBBB") & panel.signal_session.eq(pd.Timestamp(signal))
        panel.loc[mask, ["label_available", "supervised_eligible"]] = False
        panel.loc[mask, "label"] = np.nan
        panel.loc[mask, "label_available_time"] = pd.NaT
        panel.loc[mask, "label_reason"] = "synthetic_missing_exit_open"
    # All feature groups share the 15-feature signal gate, including F1.
    bad = panel.ticker.eq("SYNBBB") & panel.signal_session.eq(pd.Timestamp("2016-01-08"))
    panel.loc[bad, "rel_volume_60"] = np.nan
    panel.loc[bad, ["eligible", "supervised_eligible"]] = False
    panel["eligible_count"] = panel.groupby("signal_session")["eligible"].transform("sum")
    split = split_panel(panel, 2020)
    train_ids = set(split.train.row_id)
    assert "SYNBBB|2019-12-20" not in train_ids
    assert "SYNBBB|2016-01-08" not in train_ids
    assert "SYNBBB|2020-01-03" in set(split.validation.row_id)
    assert split.validation.label.isna().sum() == 1
    assert not split.train.ranking_eligible.any() and not split.train.empty
    joined = split.assignments.merge(panel[["row_id", "label", "supervised_eligible"]], on="row_id")
    chosen = joined[joined.row_id.isin([
        "SYNBBB|2016-01-08", "SYNAAA|2019-12-20", "SYNBBB|2019-12-20",
        "SYNAAA|2020-01-03", "SYNBBB|2020-01-03",
    ])]
    return {"rows": _records(chosen[["row_id", "eligible", "label_available", "label",
                                     "supervised_eligible", "ranking_eligible", "candidate_role",
                                     "split", "exclusion_reason"]]),
            "counts": [{"split": "train", "rows": len(split.train), "labels": len(split.train)},
                       {"split": "validation", "rows": len(split.validation),
                        "labels": int(split.validation.label_available.sum())}],
            "feature_group_sizes": {key: len(names) for key, names in FEATURE_GROUPS.items()}}


def _quantiles():
    values = _values()["trend"].to_numpy()
    processor = _processor()
    # Independent hand values for NumPy's zero-based linear interpolation.
    expected_lower, expected_upper = .4, 97.2
    assert np.isclose(processor.lower[0], expected_lower)
    assert np.isclose(processor.upper[0], expected_upper)
    clipped = processor.transform(_values(), model="lightgbm")["trend"].to_numpy()
    np.testing.assert_allclose(clipped, [.4, 10., 20., 30., 97.2])
    return {"raw": values, "clipped": clipped,
            "lower": processor.lower[0], "upper": processor.upper[0],
            "interpolation": [
                {"q": .01, "h": .04, "left_index": 0, "right_index": 1,
                 "right_weight": .04, "left_value": 0., "right_value": 10., "result": .4},
                {"q": .99, "h": 3.96, "left_index": 3, "right_index": 4,
                 "right_weight": .96, "left_value": 30., "right_value": 100., "result": 97.2}],
            "training_rows_before": len(values), "training_rows_after": len(clipped)}


def _variance():
    training = pd.DataFrame({"x": [0., 2., 4.]})
    processor = FoldPreprocessor.fit(training, ("x",))
    clipped = processor.transform(training, model="lightgbm")["x"].to_numpy()
    centered = clipped - 2.
    sum_squares = float(sum(float(value) ** 2 for value in centered))
    population, sample = sum_squares / 3, sum_squares / 2
    np.testing.assert_allclose(clipped, [.04, 2., 3.96])
    assert np.isclose(processor.mean[0], 2.)
    assert np.isclose(processor.variance[0], population)
    z = processor.transform(training, model="ridge")["x"].to_numpy()
    np.testing.assert_allclose(z.mean(), 0., atol=1e-14)
    np.testing.assert_allclose(z.var(ddof=0), 1., atol=1e-14)
    return {"raw": training.x.tolist(), "clipped": clipped, "centered": centered, "z": z,
            "mean": 2., "sum_squares": sum_squares,
            "comparison": [
                {"ddof": 0, "denominator": 3, "variance": population, "std": np.sqrt(population)},
                {"ddof": 1, "denominator": 2, "variance": sample, "std": np.sqrt(sample)}],
            "z_variance_ddof0": z.var(ddof=0), "z_variance_ddof1": z.var(ddof=1)}


def _frozen_transform():
    processor = _processor()
    before = processor.to_dict()
    future = _future()
    clipped = processor.transform(future, model="lightgbm")
    standardized = processor.transform(future, model="ridge")
    assert processor.to_dict() == before
    assert clipped["constant"].eq(7.).all()
    assert standardized["constant"].eq(0.).all()
    assert clipped.trend.tolist() == [processor.lower[0], 15., processor.upper[0]]
    rows = [{"row": i, "feature": name, "raw": future.loc[i, name],
             "clipped": clipped.loc[i, name], "standardized": standardized.loc[i, name]}
            for name in processor.feature_names for i in range(len(future))]
    return {"rows": rows, "state": before, "statistics_unchanged": True,
            "validation_z_mean": float(standardized.trend.mean()),
            "validation_z_variance": float(standardized.trend.var(ddof=0))}


def _leakage():
    training = _values()[["trend"]]
    validation = pd.DataFrame({"trend": [500., 1000.]})
    safe = FoldPreprocessor.fit(training, ("trend",))
    # Deliberately incorrect only inside this isolated counterexample.
    leaky = FoldPreprocessor.fit(pd.concat([training, validation], ignore_index=True), ("trend",))
    safe_z = safe.transform(training, model="ridge").trend.to_numpy()
    leaky_z = leaky.transform(training, model="ridge").trend.to_numpy()
    assert safe.training_rows == 5 and leaky.training_rows == 7
    assert safe.mean != leaky.mean
    assert not np.allclose(safe_z, leaky_z)
    return {"training_raw": training.trend.tolist(), "validation_raw": validation.trend.tolist(),
            "training_safe_z": safe_z, "training_leaky_z": leaky_z,
            "statistics": [
                {"procedure": label, "rows_used_to_fit": proc.training_rows,
                 "lower": proc.lower[0], "upper": proc.upper[0],
                 "mean": proc.mean[0], "std": proc.scale[0]}
                for label, proc in (("train_only", safe), ("train_plus_validation_INCORRECT", leaky))],
            "predictive_scores_computed": False}


def _persistence():
    processor = _processor()
    expected = processor.transform(_future(), model="ridge")
    with TemporaryDirectory(prefix="stockrank-stage2-state-") as directory:
        target = Path(directory) / "preprocessor.json"
        target.write_text(json.dumps(processor.to_dict(), indent=2, allow_nan=False) + "\n")
        digest = sha256_file(target)
        with patch.object(FoldPreprocessor, "fit", side_effect=AssertionError("Reload must not fit")):
            restored = FoldPreprocessor.from_dict(json.loads(target.read_text()))
            observed = restored.transform(_future(), model="ridge")
        pd.testing.assert_frame_equal(expected, observed, check_exact=True)
        state = restored.to_dict()
    return {"state": state, "state_sha256": digest, "restored_without_fit": True,
            "rows": [{"row": i, "expected": expected.trend.iloc[i],
                      "restored": observed.trend.iloc[i], "difference": observed.trend.iloc[i] - expected.trend.iloc[i]}
                     for i in range(len(expected))],
            "temporary_file_removed": True,
            "note": "The runner retains this JSON payload; the local demonstration file was temporary."}


def _fold_bundle():
    panel = _panel()
    with TemporaryDirectory(prefix="stockrank-stage2-folds-") as directory:
        root = Path(directory)
        source = root / "synthetic-panel"
        source.mkdir()
        panel.to_csv(source / "panel.csv", index=False, float_format="%.17g")
        manifest = {
            "schema_version": 1, "purpose": "development_panel", "provider": "SYNTHETIC",
            "synthetic": True, "feature_groups": {k: list(v) for k, v in FEATURE_GROUPS.items()},
            "audit": {"status": "checks_passed", "rows": len(panel), "synthetic": True,
                      "scope": "validate_panel contract on invented feature and label values"},
            "limitations": ["SYNTHETIC interface fixture; no market data or price-derived features"],
            "universe_sha256": sha256(b"SYNTHETIC:SYNAAA,SYNBBB").hexdigest(),
            "files": {"panel.csv": sha256_file(source / "panel.csv")},
        }
        (source / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        output = prepare_folds(source, root / "folds")
        saved_manifest = verify_folds(output)
        assert not saved_manifest["models_trained"] and not saved_manifest["holdout_accessed"]
        loaded = []
        # Every load must consume stored statistics, not learn them again.
        with patch.object(FoldPreprocessor, "fit", side_effect=AssertionError("load_fold must not fit")):
            for year in range(2020, 2024):
                identities = None
                for group, names in FEATURE_GROUPS.items():
                    ridge = load_fold(output, year, group, model="ridge")
                    tree = load_fold(output, year, group, model="lightgbm")
                    keys = (ridge.train.row_id.tolist(), ridge.validation.row_id.tolist())
                    assert identities is None or identities == keys
                    identities = keys
                    assert keys == (tree.train.row_id.tolist(), tree.validation.row_id.tolist())
                    assert ridge.x_train.columns.tolist() == list(names)
                    loaded.append({"fold": f"V{year - 2019}", "feature_group": group,
                                   "features": len(names), "train_rows": len(ridge.train),
                                   "validation_rows": len(ridge.validation),
                                   "same_rows_for_both_models": True, "refitted_on_load": False})
        files = sorted(saved_manifest["files"])
    return {"rows": loaded, "files": files, "source_metadata": manifest,
            "models_trained": False, "holdout_accessed": False,
            "temporary_bundle_removed": True,
            "note": "The synthetic source metadata stays explicitly marked; no raw-market audit was performed."}


def run_step(step: str) -> dict:
    """Run one standalone lesson; no network, financial fitting or shared state."""
    functions = {name: globals()[f"_{name}"] for name in STEPS}
    if step not in functions:
        raise ValueError(f"Unknown stage2 step {step!r}; expected one of {STEPS}")
    result = _clean({"stage": "stage2", "step": step, "synthetic": True,
                     "data_notice": "SYNTHETIC teaching inputs; real exchange calendar only.",
                     **functions[step]()})
    json.dumps(result, allow_nan=False)
    return result
