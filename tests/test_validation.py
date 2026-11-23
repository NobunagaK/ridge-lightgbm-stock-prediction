"""Development search integration on fictional features, without market access."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from stockrank.calendar import weekly_windows
from stockrank.cli import main
from stockrank.data import _json, sha256_file
from stockrank.features import FEATURES, FEATURE_GROUPS
from stockrank.folds import prepare_folds
from stockrank import validation
from stockrank.validation import run_validation, select_candidate, validation_plan, verify_validation, verify_selection


@pytest.fixture(scope="module")
def folded_inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic-search")
    source = root / "panel"
    source.mkdir()
    windows = weekly_windows("2015-01-01", "2024-01-01")
    windows = windows.loc[windows.entry_session.dt.year.between(2016, 2023)]
    windows = windows.groupby(windows.entry_session.dt.year, sort=True).head(4)
    rng = np.random.default_rng(5487)
    pieces = []
    for window in windows.to_dict("records"):
        frame = pd.DataFrame({name: [value] * 50 for name, value in window.items()})
        frame["ticker"] = [f"SYN{i:03d}" for i in range(50)]
        for name in FEATURES:
            values = rng.normal(size=50)
            frame[name] = np.abs(values) if name.startswith("vol_") else values
        frame["label"] = .01 * frame["ret_1"]
        frame["quote_valid"] = frame["history_61_valid"] = frame["eligible"] = True
        frame["feature_time_max"] = frame["signal_time"]
        frame["label_maturity_time"] = frame["exit_time"]
        frame["label_reason"] = ""
        pieces.append(frame)
    panel = pd.concat(pieces, ignore_index=True)
    weeks = panel.groupby(panel.entry_session.dt.year).signal_session.unique()
    # Include one invisible outcome, a no-signal week, and a 39-stock week.
    missing = panel.signal_session.eq(weeks[2020][0]) & panel.ticker.eq("SYN000")
    panel.loc[missing, "label"] = np.nan
    panel.loc[missing, "label_reason"] = "synthetic_missing_label"
    no_signal = panel.signal_session.eq(weeks[2021][0])
    insufficient = panel.signal_session.eq(weeks[2022][0]) & panel.ticker.isin(
        [f"SYN{i:03d}" for i in range(11)])
    invalid = no_signal | insufficient
    panel.loc[invalid, "history_61_valid"] = False
    panel.loc[invalid, "eligible"] = False
    panel.loc[invalid, list(FEATURES)] = np.nan
    panel["label_available"] = panel.label.notna()
    panel["label_available_time"] = panel.exit_time.where(panel.label_available)
    panel["supervised_eligible"] = panel.eligible & panel.label_available
    panel["eligible_count"] = panel.groupby("signal_session").eligible.transform("sum")
    panel["ranking_eligible"] = panel.eligible_count.ge(40)
    panel.to_csv(source / "panel.csv", index=False, float_format="%.17g")
    _json(source / "manifest.json", {
        "schema_version": 1, "purpose": "development_panel", "synthetic": True,
        "feature_groups": FEATURE_GROUPS, "audit": {"status": "checks_passed", "rows": len(panel)},
        "files": {"panel.csv": sha256_file(source / "panel.csv")},
    })
    return prepare_folds(source, root / "folds")


@pytest.fixture(autouse=True)
def no_acquisition(monkeypatch):
    monkeypatch.setattr("stockrank.data.yf.download",
                        lambda *a, **k: pytest.fail("Development search must stay offline"))


def test_plan_has_exactly_192_unique_registered_fits(capsys, monkeypatch):
    plan = validation_plan()
    assert len(plan) == len({t["trial_id"] for t in plan}) == 192
    assert {t["validation_year"] for t in plan} == {2020, 2021, 2022, 2023}
    for model in ("ridge", "lightgbm"):
        for group in FEATURE_GROUPS:
            trials = [t for t in plan if t["model"] == model and t["feature_group"] == group]
            assert len(trials) == 32
            assert len({t["candidate_id"] for t in trials}) == 8
    monkeypatch.setattr(validation, "fit_model", lambda *a, **k: pytest.fail("Planning cannot fit"))
    assert main(["plan-validation"]) == 0
    assert "192" in capsys.readouterr().out


def test_ties_are_relative_to_the_best_not_chained():
    candidates = [
        {"status": "valid", "mean_rank_ic": .5, "parameters": {"lambda_normalized": .01}},
        {"status": "valid", "mean_rank_ic": .5 - .8e-6, "parameters": {"lambda_normalized": .1}},
        {"status": "valid", "mean_rank_ic": .5 - 1.6e-6, "parameters": {"lambda_normalized": 10}},
    ]
    assert select_candidate("ridge", candidates) is candidates[1]
    trees = [
        {"status": "valid", "mean_rank_ic": .5, "parameters": p}
        for p in (
            {"num_leaves": 15, "min_child_samples": 200, "n_estimators": 100},
            {"num_leaves": 7, "min_child_samples": 50, "n_estimators": 100},
            {"num_leaves": 7, "min_child_samples": 200, "n_estimators": 300},
            {"num_leaves": 7, "min_child_samples": 200, "n_estimators": 100},
        )
    ]
    assert select_candidate("lightgbm", trees) is trees[-1]
    assert select_candidate("ridge", [{"status": "invalid", "mean_rank_ic": 1.0}]) is None


def test_scores_pool_weeks_instead_of_averaging_annual_means():
    records = [{**trial, "status": "completed"} for trial in validation_plan()]
    values = {2020: [.1, .3], 2021: [.5], 2022: [.7], 2023: [-.2]}
    weekly = {r["trial_id"]: pd.DataFrame({
        "rank_ic": values[r["validation_year"]], "mse": .01,
        "common_rank_eligible": True, "prediction_constant": False,
    }) for r in records}
    candidates, selected = validation._summary(records, weekly)
    expected = np.array([.1, .3, .5, .7, -.2])
    assert all(c["defined_rank_weeks"] == 5 for c in candidates)
    assert all(c["mean_rank_ic"] == pytest.approx(expected.mean()) for c in candidates)
    assert all(c["rank_ic_std"] == pytest.approx(expected.std(ddof=1)) for c in candidates)
    assert selected["status"] == "completed"


def test_real_estimators_complete_the_fixed_search_on_synthetic_features(folded_inputs, tmp_path):
    output = run_validation(folded_inputs, tmp_path / "validation")
    manifest = verify_validation(output)
    assert manifest["status"] == "completed"
    assert manifest["trial_status_counts"]["completed"] == manifest["models_fitted"] == 192
    assert not manifest["holdout_accessed"] and not manifest["final_models_fitted"]
    assert main(["verify-validation", "--validation", str(output)]) == 0
    records = json.loads((output / "trials.json").read_text())
    assert len(json.loads((output / "candidate_summary.json").read_text())) == 48
    selected = json.loads((output / "selection.json").read_text())["selected"]
    assert set(selected) == {"R1", "R2", "R3", "L1", "L2", "L3"}
    assert verify_selection(output)["selected"] == selected
    reference_keys = {}
    for record in records:
        year = record["validation_year"]
        predicted = pd.read_csv(output / record["predictions_path"])
        keys = predicted.row_id.tolist()
        assert keys == reference_keys.setdefault(year, keys)
        if record["model"] == "ridge":
            assert record["effective_params"]["alpha"] == pytest.approx(
                record["train_rows"] * record["parameters"]["lambda_normalized"])
    a_trial = next(r for r in records if r["model"] == "ridge" and r["validation_year"] == 2021)
    weeks = pd.read_csv(output / a_trial["weekly_metrics_path"])
    assert (weeks.eligible_count == 0).sum() == 1
    assert weeks.loc[weeks.eligible_count.eq(0), "rank_status"].eq("below_minimum_stocks").all()
    missing = next(r for r in records if r["validation_year"] == 2020)
    predictions = pd.read_csv(output / missing["predictions_path"])
    assert predictions.loc[predictions.label.isna(), "prediction"].notna().all()
    assert not (output / "selection.json").stat().st_mode & 0o222
    moved = output.with_name(output.name + "-moved")
    output.rename(moved)
    assert verify_validation(moved)["status"] == "completed"
    target = moved / records[0]["predictions_path"]
    target.chmod(0o644)
    target.write_text(target.read_text() + "\n")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_validation(moved)


def _fake_fit(model, params, x, y):
    if model == "ridge" and params["lambda_normalized"] == 1e-6:
        raise RuntimeError("deliberate synthetic fit failure")
    constant = model == "ridge" and params["lambda_normalized"] == 1e-5
    return SimpleNamespace(
        effective_params={"fixture": True}, library_version="test",
        predict=lambda frame: np.zeros(len(frame)) if constant else frame.iloc[:, 0].to_numpy(),
    )


def test_failed_and_constant_candidates_cannot_win_or_drop_weeks(folded_inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "fit_model", _fake_fit)
    def bad_callback(record):
        record["status"] = "tampered"
        record["parameters"].clear()
    output = run_validation(folded_inputs, tmp_path / "failed-candidates", progress=bad_callback)
    assert verify_validation(output)["status"] == "completed"
    records = json.loads((output / "trials.json").read_text())
    assert sum(r["status"] == "failed" for r in records) == 12
    candidates = json.loads((output / "candidate_summary.json").read_text())
    failed = [r for r in candidates if r["candidate_id"] == "ridge_01"]
    constant = [r for r in candidates if r["candidate_id"] == "ridge_02"]
    assert all(c["status"] == "invalid" and c["mean_rank_ic"] is None
               and c["mean_weekly_mse"] is None for c in failed)
    assert all("constant_predictions_in_common_week" in c["reasons"]
               and c["mean_rank_ic"] is None for c in constant)
    selected = json.loads((output / "selection.json").read_text())["selected"]
    assert all(selected[key]["parameters"]["lambda_normalized"] == 10 for key in ("R1", "R2", "R3"))
    assert verify_selection(output)["selected"] == selected
    # Hash integrity alone does not excuse a trial whose parameters violate its plan.
    records[0]["parameters"]["lambda_normalized"] = 999
    trial_path, manifest_path = output / "trials.json", output / "manifest.json"
    trial_path.chmod(0o644)
    _json(trial_path, records)
    manifest_path.chmod(0o644)
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["trials.json"] = sha256_file(trial_path)
    _json(manifest_path, manifest)
    with pytest.raises(ValueError, match="registered"):
        verify_validation(output)


def test_cancelled_search_retains_all_192_trial_statuses(folded_inputs, tmp_path, monkeypatch):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(validation, "fit_model", interrupt)
    destination = tmp_path / "cancelled"
    with pytest.raises(KeyboardInterrupt):
        run_validation(folded_inputs, destination)
    output = next(destination.iterdir())
    manifest = verify_validation(output)
    assert manifest["status"] == "cancelled"
    with pytest.raises(ValueError, match="completed"):
        verify_selection(output)
    assert manifest["trial_status_counts"]["cancelled"] == 1
    assert manifest["trial_status_counts"]["not_run"] == 191
    assert json.loads((output / "selection.json").read_text())["selected"] == {}


def test_no_usable_year_is_a_recorded_selection_failure(folded_inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "fit_model", _fake_fit)
    real_evaluate = validation.evaluate_predictions
    def no_year(rows, predictions):
        table = real_evaluate(rows, predictions)
        if rows.entry_session.dt.year.iloc[0] == 2023:
            table["common_rank_eligible"] = False
            table["rank_ic"] = np.nan
            table["rank_status"] = "constant_target"
        return table
    monkeypatch.setattr(validation, "evaluate_predictions", no_year)
    output = run_validation(folded_inputs, tmp_path / "no-year")
    assert verify_validation(output)["status"] == "failed"
    assert json.loads((output / "selection.json").read_text())["selected"] == {}
    assert main(["verify-validation", "--validation", str(output)]) == 2


def test_output_cannot_be_nested_inside_frozen_inputs(folded_inputs):
    with pytest.raises(ValueError, match="outside"):
        run_validation(folded_inputs, folded_inputs / "outputs")


def test_selection_rejects_rehashed_wrong_winners_scores_and_labels(folded_inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "fit_model", _fake_fit)
    root = run_validation(folded_inputs, tmp_path / "semantic-checks")
    manifest_path = root / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest_path.chmod(0o644)

    def check(relative, alter, message):
        path = root / relative
        original = path.read_bytes()
        path.chmod(0o644)
        try:
            alter(path)
            manifest = json.loads(manifest_bytes)
            manifest["files"][relative] = sha256_file(path)
            _json(manifest_path, manifest)
            # Relative hash integrity passes; semantic checks must still reject it.
            verify_validation(root)
            with pytest.raises(ValueError, match=message):
                verify_selection(root)
        finally:
            path.write_bytes(original)
            manifest_path.write_bytes(manifest_bytes)

    def swap_winner(path):
        selection = json.loads(path.read_text())
        candidates = json.loads((root / "candidate_summary.json").read_text())
        selection["selected"]["R1"] = next(c for c in candidates if c["model"] == "ridge"
            and c["feature_group"] == "F1" and c["status"] == "valid" and c["candidate_id"] == "ridge_03")
        _json(path, selection)

    def change_score(path):
        candidates = json.loads(path.read_text())
        next(c for c in candidates if c["status"] == "valid")["mean_rank_ic"] += .01
        _json(path, candidates)

    records = json.loads((root / "trials.json").read_text())
    record = next(r for r in records if r["status"] == "completed")

    def change_csv(path, column):
        frame = pd.read_csv(path)
        frame.loc[frame[column].first_valid_index(), column] += .1
        frame.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")

    check("selection.json", swap_winner, "Selection winners")
    check("candidate_summary.json", change_score, "Candidate summaries")
    check(record["weekly_metrics_path"], lambda p: change_csv(p, "mse"), "Weekly metrics")
    check(record["predictions_path"], lambda p: change_csv(p, "label"), "metadata")
