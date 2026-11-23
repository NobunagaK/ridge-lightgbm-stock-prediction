"""Simulated relationship controls retrain production models without market access."""

from pathlib import Path
import shutil
import socket
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from stockrank.data import sha256_file
from stockrank.features import FEATURES
from stockrank.posttraining import diagnostics as diagnostic
from stockrank.posttraining.artifacts import read_json, write_json
from stockrank.posttraining.initialization import Reference
from stockrank.posttraining.protocol import DEVELOPMENT_SEEDS
from stockrank.posttraining.splits import split_posttraining
from stockrank.splits import load_panel


def forbidden(*args, **kwargs):
    raise AssertionError("Simulated diagnostics must not download or fit during verification")


@pytest.fixture(scope="module", autouse=True)
def offline():
    with patch("stockrank.data.yf.download", forbidden), patch.object(socket.socket, "connect", forbidden), \
            patch.object(socket, "create_connection", forbidden):
        yield


def test_registered_diagnostic_scope_is_simulated_and_separate_from_search():
    formal, teaching = diagnostic.diagnostic_plan(), diagnostic.diagnostic_plan(teaching=True)
    assert formal["synthetic"] is formal["simulated"] is True
    assert formal["selection_created"] is formal["holdout_accessed"] is False
    assert formal["curve_count"] == 54 and formal["trial_count"] == 90
    assert formal["ridge_fit_limit"] == 324
    assert formal["training_reward_call_limit"] == 147456
    assert teaching["training_reward_call_limit"] == 18432
    assert formal["seeds"] == [11, 29, 47]
    assert formal["configs"]["E-PG"]["max_steps"] == 64
    assert formal["configs"]["E-SPSA"]["max_steps"] == 8
    assert all(config["purpose"] == "teaching" for config in formal["configs"].values())
    with pytest.raises(ValueError):
        diagnostic.diagnostic_plan(teaching="False")
    with pytest.raises(ValueError):
        diagnostic.diagnostic_plan(scenarios=("linear", "linear"))


def test_relationships_share_features_noise_and_have_registered_regime_change():
    linear = diagnostic.synthetic_panel("linear")
    nonlinear = diagnostic.synthetic_panel("nonlinear")
    shift = diagnostic.synthetic_panel("regime_shift")
    pd.testing.assert_frame_equal(linear[list(FEATURES)], nonlinear[list(FEATURES)])
    pd.testing.assert_frame_equal(linear[list(FEATURES)], shift[list(FEATURES)])
    finite = linear.label.notna()
    expected_nonlinear_difference = .025 * (linear.ret_1 ** 2 - 1) - .02 * linear.ret_1
    np.testing.assert_allclose((nonlinear.label - linear.label)[finite], expected_nonlinear_difference[finite], atol=1e-15)
    post = linear.entry_session.dt.year.ge(2020)
    expected_shift = -.04 * linear.ret_1.where(post, 0.)
    np.testing.assert_allclose((shift.label - linear.label)[finite], expected_shift[finite], atol=1e-15)
    # Independent noise is present, rather than a deterministic relabeling fit.
    residual = linear.label - .02 * linear.ret_1 - .01 * linear.ret_5
    assert residual.std() > .005


def test_shuffle_refits_all_training_knowledge_but_preserves_masks_and_validation():
    original = diagnostic.synthetic_panel("linear")
    before = original.copy(deep=True)
    shuffled = diagnostic.shuffled_training_panel(original, 11)
    pd.testing.assert_frame_equal(original.drop(columns="label"), shuffled.drop(columns="label"))
    pd.testing.assert_frame_equal(original, before)
    reference_split = split_posttraining(original, 2022)
    shuffled_split = split_posttraining(shuffled, 2022)
    pd.testing.assert_frame_equal(reference_split.validation, shuffled_split.validation)
    for source, changed in ((reference_split.a, shuffled_split.a), (reference_split.b, shuffled_split.b)):
        usable = source.eligible & source.label_available
        assert not np.array_equal(source.label[usable], changed.label[usable])
        for _, group in source.groupby("signal_session"):
            selected = group.index[group.eligible & group.label_available]
            np.testing.assert_array_equal(np.sort(source.loc[selected, "label"]), np.sort(changed.loc[selected, "label"]))
    with pytest.raises(ValueError):
        diagnostic.shuffled_training_panel(original, True)


@pytest.fixture(scope="module")
def simulated_runs(tmp_path_factory):
    from stockrank.cli import main
    # Exercise the public command once: every relationship, label condition,
    # seed and all five groups really use the production fitting/training APIs.
    parent = tmp_path_factory.mktemp("diagnostic-relationships")
    assert main(["diagnose-posttraining", "--output-dir", str(parent), "--teaching"]) == 0
    path, = parent.iterdir()
    return path


def test_real_multiseed_retraining_retains_controls_inputs_and_separate_budget(simulated_runs):
    path = simulated_runs
    manifest, trials = read_json(path / "manifest.json"), read_json(path / "trials.json")
    assert len(trials) == 90 and all(r["status"] == "completed" for r in trials)
    assert manifest["resources"]["training"]["training_reward_calls"] == 36 * 512
    actual_ridge_fits = 0
    for scenario in diagnostic.SCENARIOS:
        for seed in DEVELOPMENT_SEEDS:
            processors = []
            a_policy = []
            for condition in diagnostic.CONDITIONS:
                folder = path / "runs" / f"{scenario}-{condition}-{seed}"
                for name in ("reference", "supervised"):
                    reference = Reference.from_dict(read_json(folder / f"{name}.json"))
                    actual_ridge_fits += reference.metadata["ridge_fit_count"]["attempted"]
                    assert len(reference.selection["candidates"]) == 8
                    if name == "reference":
                        processors.append(reference.preprocessor.to_dict())
                        a_policy.append(reference.policy.theta)
                source = load_panel(path / "scenarios" / scenario / "panel.csv")
                changed = load_panel(folder / "panel.csv")
                pd.testing.assert_frame_equal(split_posttraining(source, 2022).validation,
                                              split_posttraining(changed, 2022).validation)
            assert processors[0] == processors[1]
            assert not np.array_equal(a_policy[0], a_policy[1])
    assert actual_ridge_fits == 324
    summary = read_json(path / "summary.json")
    assert len(summary) == 30 and all(r["valid_seed_count"] == 3 for r in summary)
    assert not (path / "selection.json").exists()
    assert manifest["synthetic"] is manifest["simulated"] is True


def test_completed_reuse_verify_and_cli_are_fit_free(simulated_runs, monkeypatch, capsys):
    from stockrank.cli import main
    from stockrank.posttraining import trainer
    for name in ("fit_reference", "fit_supervised_control", "run_curve"):
        monkeypatch.setattr(diagnostic, name, forbidden)
    before = sha256_file(simulated_runs / "manifest.json")
    assert diagnostic.run_diagnostics(teaching=True, resume=simulated_runs) == simulated_runs
    # Audit binds sources to the retained owner, not to an unrelated reader checkout.
    monkeypatch.setattr(trainer, "_source_hashes", lambda: {"changed.py": "0" * 64})
    monkeypatch.setattr(diagnostic, "provenance", lambda: {"source_sha256": {}})
    assert main(["verify-posttraining-diagnostics", "--run", str(simulated_runs)]) == 0
    assert "Simulated" in capsys.readouterr().out
    assert sha256_file(simulated_runs / "manifest.json") == before
    with pytest.raises(ValueError, match="identical plan, sources"):
        diagnostic.run_diagnostics(teaching=True, resume=simulated_runs)


def _rehash(root):
    manifest = read_json(root / "manifest.json")
    manifest["files"] = {p.relative_to(root).as_posix(): sha256_file(p)
                         for p in root.rglob("*") if p.is_file() and p != root / "manifest.json"}
    write_json(root / "manifest.json", manifest)


def test_rehashed_validation_tamper_and_missing_seed_cannot_pass(simulated_runs, tmp_path):
    missing = tmp_path / "missing"
    shutil.copytree(simulated_runs, missing)
    trials = read_json(missing / "trials.json")
    trials.pop()
    write_json(missing / "trials.json", trials)
    _rehash(missing)
    with pytest.raises(ValueError, match="inventory"):
        diagnostic.verify_diagnostics(missing)
    changed = tmp_path / "changed-validation"
    shutil.copytree(simulated_runs, changed)
    panel_path = changed / "runs/linear-shuffled_A_B-11/panel.csv"
    panel = load_panel(panel_path)
    selected = panel.entry_session.dt.year.eq(2022) & panel.label_available
    panel.loc[selected, "label"] += .5
    panel.to_csv(panel_path, index=False, float_format="%.17g", lineterminator="\n")
    _rehash(changed)
    with pytest.raises(ValueError, match="shuffle"):
        diagnostic.verify_diagnostics(changed)


def test_interrupted_retraining_resumes_and_keeps_failed_seed(tmp_path, monkeypatch):
    original_curve = diagnostic.run_curve
    original_fit = diagnostic.fit_reference
    original_sup = diagnostic.fit_supervised_control
    calls = {"curve": 0, "fit": 0, "sup": 0}
    def count_fit(split):
        calls["fit"] += 1
        return original_fit(split)
    def count_sup(split, reference):
        calls["sup"] += 1
        return original_sup(split, reference)
    def fail_then_interrupt(policy, weeks, config, seed, path, **kwargs):
        calls["curve"] += 1
        if calls["curve"] == 1:
            raise ValueError("synthetic failed seed, never replace it")
        if calls["curve"] == 2:
            original_curve(policy, weeks, config, seed, path, stop_after=1, **kwargs)
            # A durable sidecar must retain known work even without latest.json.
            (path / "latest.json").rename(path / "interruption.json")
            raise KeyboardInterrupt("synthetic interruption after an actual completed update")
        return original_curve(policy, weeks, config, seed, path, **kwargs)
    monkeypatch.setattr(diagnostic, "fit_reference", count_fit)
    monkeypatch.setattr(diagnostic, "fit_supervised_control", count_sup)
    monkeypatch.setattr(diagnostic, "run_curve", fail_then_interrupt)
    with pytest.raises(KeyboardInterrupt) as interrupted:
        diagnostic.run_diagnostics(tmp_path, teaching=True, scenarios=("linear",), methods=("E-PG",))
    path = Path(interrupted.value.artifact_path)
    before = diagnostic.verify_diagnostics(path)
    assert before["status"] == "interrupted"
    assert before["resources"]["training"]["training_reward_calls"] == 64
    monkeypatch.setattr(diagnostic, "run_curve", original_curve)
    resumed = diagnostic.run_diagnostics(teaching=True, scenarios=("linear",), methods=("E-PG",), resume=path)
    manifest = diagnostic.verify_diagnostics(resumed)
    assert manifest["status"] == "failed"  # A failure is not hidden by otherwise successful seeds.
    assert calls["fit"] == calls["sup"] == 6
    assert manifest["resources"]["training"]["training_reward_calls"] == 5 * 512
    summary = read_json(path / "summary.json")
    control = next(r for r in summary if r["method"] == "E-PG" and r["condition"] == "original")
    assert control["valid_seed_count"] == 2 and control["mean_rank_ic"] is None
    assert any(r["status"] == "failed" for r in control["seed_results"])
