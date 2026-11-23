"""Registered searches and replay from one genuine, offline synthetic experiment."""

from copy import deepcopy
import json
import shutil
import socket
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from stockrank.data import sha256_file
from stockrank.features import FEATURE_GROUPS
from stockrank.posttraining.protocol import (
    CONTROLS, FINAL_SEEDS, METHODS,
    ablation_plan, budget, configurations, posttraining_plan, steps,
)


def _forbidden(*args, **kwargs):
    raise AssertionError("This offline/read-only path must not download or fit")


@pytest.fixture(scope="module", autouse=True)
def no_network():
    # Module scope includes the expensive fixture, not just individual test bodies.
    with patch("stockrank.data.yf.download", _forbidden), \
            patch.object(socket.socket, "connect", _forbidden), patch.object(socket, "create_connection", _forbidden):
        yield


def _write_json(path, value):
    if path.exists():
        path.chmod(0o644)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _panel(root, *, synthetic=True):
    from notebooks.lessons.stage4 import _make_panel
    root.mkdir()
    frame = _make_panel()
    frame.to_csv(root / "panel.csv", index=False, float_format="%.17g", lineterminator="\n")
    _write_json(root / "manifest.json", {
        "schema_version": 1, "purpose": "development_panel", "synthetic": synthetic,
        "feature_groups": FEATURE_GROUPS,
        "audit": {"status": "checks_passed", "rows": len(frame), "scope": "synthetic schema/timing fixture"},
        "files": {"panel.csv": sha256_file(root / "panel.csv")},
    })
    return frame


def _rehash(root):
    path = root / "manifest.json"
    manifest = _read_json(path)
    manifest["files"] = {p.relative_to(root).as_posix(): sha256_file(p)
                         for p in sorted(root.rglob("*")) if p.is_file() and p != path}
    _write_json(path, manifest)


def _selection_inputs():
    """Manual unit-test tables, never serialized as completed experiment artifacts."""
    plan = posttraining_plan(teaching=True)
    records, tables = [], {}
    for row in plan["curves"]:
        record = {**row, "status": "completed", "nodes": []}
        year = row["validation_year"]
        count = year - 2019
        seeds_offset = {11: -.01, 29: 0., 47: .01}[row["seed"]]
        for step in row["checkpoints"]:
            record["nodes"].append({"step": step, "status": "valid"})
            tables[(row["trial_id"], step)] = pd.DataFrame({
                "signal_session": pd.date_range(f"{year}-01-03", periods=count, freq="7D"),
                "common_rank_eligible": True,
                "rank_ic": (year - 2020) / 10 + seeds_offset,
            })
        records.append(record)
    return plan, records, tables


def test_registered_plan_retains_full_identities_and_exact_reward_budgets():
    formal, teaching = posttraining_plan(), posttraining_plan(teaching=True)
    assert formal["curve_count"] == teaching["curve_count"] == 144
    assert formal["validation_nodes"] == teaching["validation_nodes"] == 576
    assert formal["ablation_count"] == 18 and formal["final_stochastic_fits"] == 15
    assert formal["training_reward_call_limit"] == 3_145_728
    assert teaching["training_reward_call_limit"] == formal["training_reward_call_limit"] // 8
    assert formal["ridge_development_fit_limit"] == 72 and formal["ridge_final_fit_limit"] == 18
    assert formal["holdout_accessed"] is False and formal["purpose"] == "research"
    assert teaching["purpose"] == "teaching"
    assert {r["trial_id"] for r in formal["curves"]} == {r["trial_id"] for r in teaching["curves"]}
    assert len({r["trial_id"] for r in formal["curves"]}) == 144
    for method in METHODS:
        assert len(configurations(method)) == 4
        assert [budget(method, n) for n in steps(method)] == [4096, 8192, 16384, 32768]
        assert steps(method, teaching=True) == tuple(n // 8 for n in steps(method))
    assert formal["sampling"] == "without_replacement_within_update; independent_between_updates"
    for value in ("False", 1, None):
        with pytest.raises(ValueError):
            posttraining_plan(teaching=value)


def test_plan_cli_never_fits_and_prints_the_formal_plan(monkeypatch, capsys):
    from sklearn.linear_model import Ridge
    from stockrank.cli import main
    monkeypatch.setattr(Ridge, "fit", _forbidden)
    assert main(["plan-posttraining"]) == 0
    assert json.loads(capsys.readouterr().out) == posttraining_plan()


def test_selection_averages_seeds_then_weeks_and_applies_global_ties():
    from stockrank.posttraining.runner import summarize_candidates
    plan, records, tables = _selection_inputs()
    # Configuration 04 is only 0.8e-6 ahead, so budget/KL/rate decide the tie.
    for (identity, _), table in tables.items():
        if identity.split("-")[-3] == "04":
            table["rank_ic"] += .8e-6
    summary, selection = summarize_candidates(plan, records, tables)
    assert len(summary) == 48 and selection["status"] == "completed"
    expected_mean = (1 * 0 + 2 * .1 + 3 * .2 + 4 * .3) / 10
    for method, winner in selection["selected"].items():
        assert winner["configuration"] == f"{method}-02"
        assert winner["step"] == steps(method, teaching=True)[0]
        assert winner["beta_kl"] == .1
        assert winner["mean_rank_ic"] == pytest.approx(expected_mean)
        assert winner["common_week_count"] == 10
    assert expected_mean != pytest.approx(np.mean([0., .1, .2, .3]))
    rows = ablation_plan(selection["selected"])
    assert len(rows) == 18
    assert {(r["method"], r["variant"]) for r in rows} == {
        ("E-PG", "no_kl"), ("E-SPSA", "no_kl"), ("E-PG", "no_loo")}
    assert {r["validation_year"] for r in rows} == {2022, 2023}
    for row in rows:
        assert row["max_steps"] == selection["selected"][row["method"]]["step"]
        if row["variant"] == "no_kl":
            assert row["beta_kl"] == 0
        if row["variant"] == "no_loo":
            assert row["baseline"] == "zero"


def test_failed_late_checkpoint_does_not_erase_earlier_valid_candidate():
    from stockrank.posttraining.runner import summarize_candidates
    plan, records, tables = _selection_inputs()
    trial = next(row for row in records if row["trial_id"] == "E-PG-02-2022-29")
    trial["status"] = "failed"
    late = trial["nodes"][-1]
    late["status"] = "invalid"
    tables.pop((trial["trial_id"], late["step"]))
    summary, selection = summarize_candidates(plan, records, tables)
    assert selection["selected"]["E-PG"]["configuration"] == "E-PG-02"
    assert selection["selected"]["E-PG"]["step"] == 8
    late_summary = next(r for r in summary if r["configuration"] == "E-PG-02" and r["step"] == 64)
    assert late_summary["status"] == "invalid" and late_summary["mean_rank_ic"] is None
    # A failure at the early endpoint invalidates that candidate globally.
    trial["nodes"][0]["status"] = "invalid"
    summary, selection = summarize_candidates(plan, records, tables)
    assert selection["selected"]["E-PG"]["configuration"] == "E-PG-04"
    early = next(r for r in summary if r["configuration"] == "E-PG-02" and r["step"] == 8)
    assert early["status"] == "invalid"
    assert "incomplete_or_invalid:2022:29" in early["reasons"]


def test_selection_rejects_missing_seed_and_nonfinite_common_week():
    from stockrank.posttraining.runner import summarize_candidates
    plan, records, tables = _selection_inputs()
    with pytest.raises(ValueError, match="identities"):
        summarize_candidates(plan, records[:-1], tables)
    with pytest.raises(ValueError, match="identities"):
        summarize_candidates(plan, records + [deepcopy(records[-1])], tables)
    tables[("E-SPSA-02-2020-11", 1)].loc[0, "rank_ic"] = np.nan
    summary, selection = summarize_candidates(plan, records, tables)
    invalid = next(r for r in summary if r["configuration"] == "E-SPSA-02" and r["step"] == 1)
    assert invalid["status"] == "invalid" and invalid["mean_rank_ic"] is None
    assert selection["selected"]["E-SPSA"]["configuration"] != "E-SPSA-02"


@pytest.mark.parametrize("change", [
    "equal_cost_batch", "baseline", "directions", "maximum", "checkpoints", "purpose", "reference_sigma",
])
def test_checkpoint_binds_complete_configuration_and_initial_reference(change):
    from stockrank.posttraining.policy import LinearPolicy
    from stockrank.posttraining.runner import _check_checkpoint, _config
    row = next(r for r in posttraining_plan(teaching=True)["curves"] if r["method"] == "E-PG")
    reference = SimpleNamespace(policy=LinearPolicy([.2, -.1], [.2, -.1], .01, .5))
    step = row["checkpoints"][0]
    state = {"step": step, "seed": row["seed"], "config": _config(row, "teaching").to_dict(),
             "initial_policy": reference.policy.to_dict(), "policy": reference.policy.to_dict(),
             "budget": {"training_reward_calls": step * 64}}
    assert _check_checkpoint(state, reference, row, step, "teaching").to_dict() == reference.policy.to_dict()
    if change == "equal_cost_batch":
        state["config"].update(batch_size=16, samples=4)
        assert state["config"]["batch_size"] * state["config"]["samples"] == 64
    elif change == "baseline":
        state["config"]["baseline"] = "zero"
    elif change == "directions":
        state["config"]["directions"] = 2
    elif change == "maximum":
        state["config"]["max_steps"] = 32
    elif change == "checkpoints":
        state["config"]["checkpoints"] = [step]
    elif change == "purpose":
        state["config"]["purpose"] = "research"
    else:
        # Internal current/reference agreement cannot substitute for the retained A reference.
        state["initial_policy"]["sigma"] = state["policy"]["sigma"] = .6
    with pytest.raises(ValueError, match="identity|reference"):
        _check_checkpoint(state, reference, row, step, "teaching")


def test_teaching_refuses_a_panel_without_explicit_synthetic_provenance(tmp_path, monkeypatch):
    from stockrank.posttraining import runner
    source = tmp_path / "source"
    _panel(source, synthetic=False)
    monkeypatch.setattr(runner, "fit_reference", _forbidden)
    with pytest.raises(ValueError, match="synthetic"):
        runner.run_posttraining(source, tmp_path / "runs", teaching=True)
    assert not (tmp_path / "runs").exists()


@pytest.fixture(scope="module")
def completed_experiment(tmp_path_factory):
    """One true 144-curve teaching search + 18 ablations + 17 final predictors."""
    from stockrank.posttraining import runner
    root = tmp_path_factory.mktemp("posttraining-complete-synthetic")
    source = root / "panel"
    panel = _panel(source)
    original_hash = sha256_file(source / "panel.csv")
    development = runner.run_posttraining(source, root / "development", teaching=True)
    development_manifest = runner.verify_posttraining(development)
    assert development_manifest["status"] == "completed", _read_json(development / "failures.json")
    final = runner.fit_final_posttraining(development, root / "final")
    final_manifest = runner.verify_final_posttraining(final)
    assert final_manifest["status"] == "completed", _read_json(final / "models.json")
    predictions = runner.predict_posttraining(final, source, root / "predictions")
    prediction_manifest = runner.verify_posttraining_predictions(predictions)
    assert prediction_manifest["status"] == "completed"
    assert sha256_file(source / "panel.csv") == original_hash
    return SimpleNamespace(root=root, source=source, panel=panel, development=development,
                           final=final, predictions=predictions)


def test_complete_artifacts_keep_all_trials_checkpoints_seeds_and_unlabeled_predictions(completed_experiment):
    run = completed_experiment
    trials = _read_json(run.development / "trials.json")
    assert len(trials) == 144 and sum(len(r["nodes"]) for r in trials) == 576
    assert all(r["status"] == "completed" for r in trials)
    assert len(_read_json(run.development / "candidate_summary.json")) == 48
    ablations = _read_json(run.development / "ablations.json")
    assert len(ablations) == 18 and all(r["status"] == "completed" for r in ablations)
    assert all(len(r["nodes"]) == 1 for r in ablations)
    assert sum(r["budget"]["training_reward_calls"] for r in trials) == 3_145_728 // 8
    inventory = _read_json(run.final / "models.json")
    expected = {(method, None) for method in CONTROLS} | {(method, seed) for method in METHODS for seed in FINAL_SEEDS}
    assert len(inventory) == 17 and {(r["method"], r["seed"]) for r in inventory} == expected
    assert all(r["status"] == "completed" for r in inventory)
    predictions = pd.read_csv(run.predictions / "predictions.csv", float_precision="round_trip")
    assert len(predictions) == len(run.panel) * 17
    assert predictions.groupby(["specification", "seed"], dropna=False).ngroups == 17
    eligible_missing = set(run.panel.loc[run.panel.eligible & ~run.panel.label_available, "row_id"])
    assert eligible_missing
    assert np.isfinite(predictions.loc[predictions.row_id.isin(eligible_missing), ["score_norm", "y_pred_return"]]).all().all()
    for folder in (run.development, run.final, run.predictions):
        manifest = _read_json(folder / "manifest.json")
        assert manifest["holdout_accessed"] is False and manifest["mode"] == "teaching"
        assert manifest["synthetic"] is True
    manifest = _read_json(run.predictions / "manifest.json")
    assert manifest["models_fitted"] is False and manifest["metrics_computed"] is False
    assert not _read_json(run.development / "selection.json")["joint_protocol_frozen"]


def test_completed_resume_reload_and_cli_verification_never_refit(completed_experiment, monkeypatch, capsys):
    from sklearn.linear_model import Ridge
    from stockrank.cli import main
    from stockrank.posttraining import runner
    from stockrank.preprocessing import FoldPreprocessor
    run = completed_experiment
    for name in ("fit_reference", "fit_supervised_control", "run_curve"):
        monkeypatch.setattr(runner, name, _forbidden)
    monkeypatch.setattr(Ridge, "fit", _forbidden)
    monkeypatch.setattr(FoldPreprocessor, "fit", classmethod(_forbidden))
    before = sha256_file(run.development / "manifest.json")
    assert runner.run_posttraining(run.source, run.root / "unused", teaching=True, resume=run.development) == run.development
    assert sha256_file(run.development / "manifest.json") == before
    assert not (run.root / "unused").exists()
    assert runner.verify_final_posttraining(run.final)["status"] == "completed"
    assert runner.verify_posttraining_predictions(run.predictions)["status"] == "completed"
    for command, flag, path in (("verify-final-posttraining", "--models", run.final),
                                ("verify-predictions-posttraining", "--predictions", run.predictions)):
        assert main([command, flag, str(path)]) == 0
    assert "holdout not accessed" in capsys.readouterr().out


def test_rehashed_selection_edit_cannot_replace_reconstructed_winner(completed_experiment, tmp_path):
    from stockrank.posttraining.runner import verify_posttraining
    copy = tmp_path / "changed-selection"
    shutil.copytree(completed_experiment.development, copy)
    selection = _read_json(copy / "selection.json")
    selection["selected"]["E-PG"]["mean_rank_ic"] += .125
    _write_json(copy / "selection.json", selection)
    _rehash(copy)
    with pytest.raises(ValueError, match="Selection"):
        verify_posttraining(copy)


def test_rehashed_final_inventory_cannot_drop_a_seed(completed_experiment, tmp_path):
    from stockrank.posttraining.runner import verify_final_posttraining
    copy = tmp_path / "missing-seed"
    shutil.copytree(completed_experiment.final, copy)
    models = _read_json(copy / "models.json")
    removed = models.pop()
    assert removed["seed"] in FINAL_SEEDS
    _write_json(copy / "models.json", models)
    _rehash(copy)
    with pytest.raises(ValueError, match="fifteen|seventeen|inventory"):
        verify_final_posttraining(copy)


@pytest.mark.parametrize("change", ["weights", "sampling"])
def test_final_predictor_must_match_its_actual_completed_curve(completed_experiment, tmp_path, change):
    from stockrank.posttraining.runner import verify_final_posttraining
    copied = tmp_path / change
    shutil.copytree(completed_experiment.final, copied)
    package = copied / "models/E-PG-11"
    if change == "weights":
        path = package / "policy.json"
        value = _read_json(path)
        value["theta"][0] += .125
    else:
        path = package / "metadata.json"
        value = _read_json(path)
        # The product remains 64, so only checking reward totals would miss this.
        value["config"].update(batch_size=16, samples=4)
    _write_json(path, value)
    _rehash(package)
    _rehash(copied)
    with pytest.raises(ValueError, match="completed selected-budget curve"):
        verify_final_posttraining(copied)


def test_final_curve_replay_binds_actual_b_data_even_after_rehash(completed_experiment, tmp_path):
    from stockrank.posttraining import trainer
    from stockrank.posttraining.runner import verify_final_posttraining
    copied = tmp_path / "wrong-b-input"
    shutil.copytree(completed_experiment.final, copied)
    path = copied / "curves/E-PG-11/latest.json"
    value = _read_json(path)
    value["input_fingerprint"] = "0" * 64
    value["payload_sha256"] = trainer._checksum(value)
    _write_json(path, value)
    _rehash(copied)
    with pytest.raises(ValueError, match="actual B samples"):
        verify_final_posttraining(copied)


def test_final_and_prediction_packages_keep_measured_runtime(completed_experiment):
    for folder in (completed_experiment.final, completed_experiment.predictions):
        manifest = _read_json(folder / "manifest.json")
        assert manifest["review_version"] == 2
        assert manifest["runtime"]["attempt_count"] == 1
        assert manifest["runtime"]["elapsed_seconds_known"] > 0
        assert manifest["runtime"]["phase_seconds_known"]["data_loading"] > 0
    final = _read_json(completed_experiment.final / "manifest.json")
    assert final["runtime"]["phase_seconds_known"]["initialization"] > 0
    assert final["runtime"]["phase_seconds_known"]["curve_execution"] > 0


def test_prediction_forwards_bound_source_and_rejects_relabeling_before_inference(tmp_path, monkeypatch):
    from stockrank.posttraining import runner
    # Isolated preflight control-flow test; no synthetic completed artifact is built.
    seen = []
    monkeypatch.setattr(runner, "verify_final_posttraining", lambda path: {"status": "completed", "mode": "research"})
    def panel_input(path, *, source_snapshot=None):
        seen.append(source_snapshot)
        return pd.DataFrame(), {"synthetic": True}
    monkeypatch.setattr(runner, "panel_input", panel_input)
    monkeypatch.setattr(runner, "load_policy", _forbidden)
    with pytest.raises(ValueError, match="provenance"):
        runner.predict_posttraining(tmp_path / "models", tmp_path / "panel", tmp_path / "output",
                                    source_snapshot=tmp_path / "bound-snapshot")
    assert seen == [tmp_path / "bound-snapshot"]
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(("kind", "role", "predictors"),
                         [("validation", "development_validation", 11), ("predictions", "in_sample", 17)])
def test_evaluate_posttraining_cli_keeps_real_seed_roster(completed_experiment, tmp_path, monkeypatch,
                                                          kind, role, predictors):
    """Reuse the registered synthetic search; an evaluation must never re-train it."""
    from stockrank.cli import main
    from stockrank.posttraining import runner

    for name in ("fit_reference", "fit_supervised_control", "run_curve"):
        monkeypatch.setattr(runner, name, _forbidden)
    source = completed_experiment.development if kind == "validation" else completed_experiment.predictions
    output = tmp_path / "evaluated"
    assert main(["evaluate-posttraining", f"--{kind}", str(source), "--output", str(output)]) == 0
    report = next(output.iterdir())
    assert main(["verify-evaluation-posttraining", "--evaluation", str(report)]) == 0
    manifest = _read_json(report / "manifest.json")
    assert manifest["purpose"] == role and manifest["origin"] == "synthetic"
    assert manifest["holdout_accessed"] is manifest["models_fitted"] is False
    assert manifest["source_manifest_sha256"] == sha256_file(source / "manifest.json")
    weekly = pd.read_csv(report / "weekly_metrics.csv")
    assert len(weekly[["specification", "seed"]].drop_duplicates()) == predictors
    assert (report / "seed_breakdown.json").is_file()
