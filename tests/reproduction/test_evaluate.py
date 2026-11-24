"""Controlled test boundaries, real shared statistics and fixed-inference rosters."""

from copy import deepcopy
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from stockrank.evaluation import statistics
from stockrank.features import FEATURE_GROUPS, FEATURES
from stockrank.posttraining.protocol import CONTROLS, FINAL_SEEDS, METHODS
from stockrank.reproduction import evaluate
from stockrank.reproduction.holdout import test_calendar as registered_test_calendar
from stockrank.reproduction.bundle import manifest_hash, publish, verify_bundle
from stockrank.posttraining.artifacts import read_json, write_csv, write_json
from stockrank.data import sha256_file
from stockrank.calendar import trading_schedule


def panel_fixture():
    windows, _ = registered_test_calendar()
    frames = []
    for stock in range(50):
        frame = windows.copy()
        frame["ticker"] = f"SYN{stock:03d}"
        frame["row_id"] = frame.ticker + "|" + frame.signal_session.dt.strftime("%Y-%m-%d")
        for index, feature in enumerate(FEATURES):
            frame[feature] = (stock + 1) / 100 + index / 1000 + np.arange(len(windows)) / 10000
        frame["feature_time_max"] = frame.signal_time
        for name in ("eligible", "quote_valid", "history_61_valid", "ranking_eligible", "label_available", "supervised_eligible"):
            frame[name] = True
        frame["eligible_count"] = 50
        frame["label"] = .001 * stock + np.sin(np.arange(len(windows))) * .01
        frame["label_reason"] = ""
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True).sort_values(["signal_session", "ticker"]).reset_index(drop=True)
    return panel, windows


@pytest.fixture
def fixed_models(monkeypatch):
    """Replace only native model loading; inference loops and baselines are real."""
    calls = []
    def main(path):
        specification = path.name
        def predict(raw):
            expected = list(FEATURE_GROUPS["F" + specification[1]])
            assert raw.columns.tolist() == expected
            calls.append((specification, None, len(raw)))
            return raw.ret_1.to_numpy() * .1
        return SimpleNamespace(metadata={"specification": specification}, predict=predict)
    def extra(path):
        identity = path.name
        if identity in CONTROLS:
            method, seed = identity, None
        else:
            method, number = identity.rsplit("-", 1)
            seed = int(number)
        def scores(raw):
            assert raw.columns.tolist() == list(FEATURES)
            calls.append((method, seed, len(raw)))
            return raw.ret_1.to_numpy()
        return SimpleNamespace(metadata={"method": method, "seed": seed}, predict_scores=scores,
                               predict_returns=lambda raw: raw.ret_1.to_numpy() * .1)
    monkeypatch.setattr(evaluate, "load_model", main)
    monkeypatch.setattr(evaluate, "load_policy", extra)
    return calls


def test_fixed_inference_preserves_eight_and_seventeen_full_rosters(fixed_models, tmp_path):
    panel, _ = panel_fixture()
    predictions = evaluate.predict_fixed(tmp_path, panel)
    assert len(predictions["mainline"]) == 8 * 5200
    assert len(predictions["extension"]) == 17 * 5200
    assert len(fixed_models) == 23
    assert set(predictions["mainline"].specification) == set(statistics.MAIN_SPECIFICATIONS)
    extra = predictions["extension"]
    for method in METHODS:
        assert set(extra.loc[extra.specification.eq(method), "seed"]) == set(FINAL_SEEDS)
    for frame in predictions.values():
        assert frame.status.eq("ok").all()
        for _, rows in frame.groupby(["specification", "seed"], dropna=False, sort=False):
            assert rows.row_id.tolist() == panel.row_id.tolist()
    original = {name: frame.copy() for name, frame in predictions.items()}
    panel["label"] = -999
    for name, frame in evaluate.predict_fixed(tmp_path, panel).items():
        pd.testing.assert_frame_equal(frame, original[name])


def test_forward_failure_keeps_seed_with_explicit_missing_predictions(fixed_models, monkeypatch, tmp_path):
    panel, _ = panel_fixture()
    loader = evaluate.load_policy
    def failing(path):
        model = loader(path)
        if model.metadata == {"method": "E-PG", "seed": 29}:
            def fail(raw):
                raise ValueError("Synthetic numerical failure")
            model.predict_returns = fail
        return model
    monkeypatch.setattr(evaluate, "load_policy", failing)
    frame = evaluate.predict_fixed(tmp_path, panel)["extension"]
    rows = frame.loc[frame.specification.eq("E-PG") & frame.seed.eq(29)]
    assert len(rows) == 5200
    assert rows.status.eq("prediction_failed_ValueError").all()
    assert rows[["score_norm", "y_pred_return"]].isna().all().all()
    assert frame.loc[~frame.index.isin(rows.index), "status"].eq("ok").all()


def test_loading_wrong_predictor_identity_is_not_hidden_as_numeric_failure(fixed_models, monkeypatch, tmp_path):
    panel, _ = panel_fixture()
    monkeypatch.setattr(evaluate, "load_model", lambda path: SimpleNamespace(metadata={"specification": "WRONG"}))
    with pytest.raises(ValueError, match="wrong specification"):
        evaluate.predict_fixed(tmp_path, panel)


def example_result(family):
    comparison = {"comparison": "L3-R3" if family == "mainline" else "H1", "point_estimate": .0001,
                  "unstable_coverage": False,
                  "by_entry_year": [{"entry_year": year, "mean_difference": .0001} for year in (2024, 2025)]}
    if family == "posttraining":
        comparison.update(mse_deterioration_over_5_percent=True, descriptive_criteria={
            "point_at_least_0_005": True, "bonferroni_interval_above_zero": True,
            "all_reported_entry_year_differences_positive": True,
            "at_least_4_of_5_seeds_positive": True, "coverage_within_5_percent": True,
            "formal_verdict": "pending_provenance_authorization"})
    return {"summary": {"primary_comparisons": [comparison]},
            "bootstrap_results": {"comparisons": {"L3-R3": {"4": {"lower": .00001}}}}}


@pytest.mark.parametrize("family", ["mainline", "posttraining"])
@pytest.mark.parametrize("origin", ["market", "synthetic", "unknown"])
@pytest.mark.parametrize("contact", ["untouched", "unknown", "accessed_exploratory"])
def test_registered_conditions_cannot_authorize_a_synthetic_or_exposed_claim(family, origin, contact):
    result = evaluate._activate_criteria(example_result(family), family, origin, contact)
    summary = result["summary"]
    comparison, = summary["primary_comparisons"]
    authorized = origin == "market" and contact == "untouched"
    assert summary["formal_interpretation_authorized"] is authorized
    assert comparison["improvement_claim_authorized"] is authorized
    assert summary["untouched_status_independently_proven"] is False
    assert all(value is True for value in comparison["observed_criteria"].values())
    if family == "mainline":
        assert "point_at_least_0_005" not in comparison["observed_criteria"]
    else:
        assert comparison["ranking_and_calibration_tradeoff"] is True


@pytest.mark.parametrize("condition", ["interval", "year", "coverage", "zero"])
def test_mainline_nonpositive_or_unavailable_evidence_never_passes(condition):
    result = example_result("mainline")
    comparison = result["summary"]["primary_comparisons"][0]
    if condition == "interval":
        result["bootstrap_results"]["comparisons"]["L3-R3"]["4"]["lower"] = None
    elif condition == "year":
        comparison["by_entry_year"][1]["mean_difference"] = -.01
    elif condition == "coverage":
        comparison["unstable_coverage"] = True
    else:
        comparison["point_estimate"] = 0
    evaluate._activate_criteria(result, "mainline", "market", "untouched")
    assert comparison["improvement_claim_authorized"] is False
    assert comparison["confirmation_status"] != "registered_improvement_criteria_met"


@pytest.fixture(scope="module")
def statistical_outputs():
    """Actual 104-week shared statistics, with no fitted model or network access."""
    panel, windows = panel_fixture()
    calendar = windows[["signal_session"]].assign(entry_year=windows.entry_session.dt.year.to_numpy())
    results, forecasts = {}, {}
    for family in ("mainline", "posttraining"):
        roster = ([(name, None) for name in statistics.MAIN_SPECIFICATIONS] if family == "mainline" else
                  [(name, None) for name in CONTROLS] + [(name, seed) for name in METHODS for seed in FINAL_SEEDS])
        frames = []
        for specification, seed in roster:
            score = panel.label.to_numpy().copy()
            if specification in {"R3", "C-SUP"}:
                # A deterministic imperfect ordering supplies nonzero paired gains.
                score = score + .01 * np.sin(np.arange(len(panel)))
            if specification == "B0":
                score[:] = 0
            returns = np.full(len(panel), np.nan) if specification == "B1" else score.copy()
            frames.append(evaluate._frame(panel, specification, seed, score, returns))
        forecasts[family] = pd.concat(frames, ignore_index=True)
        results[family] = statistics._analyze_test(family, panel, forecasts[family], calendar)
    return panel, calendar, forecasts, results


def test_test_statistics_use_real_registered_blocks_and_common_draws(statistical_outputs):
    _, _, _, results = statistical_outputs
    main, extra = results["mainline"], results["posttraining"]
    assert main["summary"]["expected_calendar_weeks"] == 104
    assert main["summary"]["holdout_accessed"] is True
    assert main["bootstrap_results"]["repetitions"] == 2000
    assert main["bootstrap_results"]["seed"] == 42
    assert main["bootstrap_results"]["confidence"] == .95
    assert extra["bootstrap_results"]["repetitions"] == 5000
    assert extra["bootstrap_results"]["seed"] == 20261109
    assert extra["bootstrap_results"]["confidence"] == .975
    assert extra["seed_breakdown"]["required_seeds"] == list(FINAL_SEEDS)
    intervals = extra["bootstrap_results"]["comparisons"]
    for block in ("8", "4", "13"):
        assert intervals["H1"][block]["resampling_indices_sha256"] == intervals["H2"][block]["resampling_indices_sha256"]
        assert intervals["H1"][block]["segment_lengths"] == [104]
    for result in results.values():
        assert all(not row["improvement_claim_authorized"] for row in result["summary"]["primary_comparisons"])


@pytest.mark.parametrize("purpose", ["final_test", "in_sample", "development_validation"])
def test_public_development_statistics_still_refuse_holdout(statistical_outputs, purpose):
    panel, calendar, forecasts, _ = statistical_outputs
    with pytest.raises(ValueError):
        statistics.analyze("mainline", panel, forecasts["mainline"], calendar, purpose)


def test_complete_test_statistics_activate_only_after_origin_and_contact_checks(statistical_outputs):
    _, _, _, results = statistical_outputs
    for family, saved in results.items():
        result = evaluate._activate_criteria(deepcopy(saved), family, "synthetic", "untouched")
        assert result["summary"]["inference_scope"] == "synthetic_mechanism_only"
        assert all(not row["improvement_claim_authorized"] for row in result["summary"]["primary_comparisons"])
        result = evaluate._activate_criteria(deepcopy(saved), family, "market", "untouched")
        assert all(row["improvement_claim_authorized"] for row in result["summary"]["primary_comparisons"])


@pytest.fixture(scope="module")
def controlled_package(tmp_path_factory):
    """Real statistics/accounts/publication; native loading and prior gates are isolated.

    The complete native development→freeze→holdout path is verified separately.
    These explicit parent stubs exercise the test engine without repeating fits.
    """
    root = tmp_path_factory.mktemp("controlled-test")
    panel, windows = panel_fixture()
    snapshots = root / "snapshot-sources"
    development, snapshot = snapshots / "development", snapshots / "holdout"
    for directory, purpose in ((development, "development"), (snapshot, "holdout_snapshot")):
        directory.mkdir(parents=True)
        write_json(directory / "manifest.json", {"purpose": purpose, "synthetic": True})
    development_hash, snapshot_hash = manifest_hash(development), manifest_hash(snapshot)
    def freeze_build(stage):
        write_json(stage / "rules.json", {"fixture_boundary": "upstream semantic verification stub"})
        return {"status": "completed", "origin": "synthetic", "holdout_access_status": "untouched",
                "development_snapshot_manifest_sha256": development_hash}
    frozen = publish(root / "parents", "joint_protocol_freeze", freeze_build)
    def binding_build(stage):
        write_json(stage / "binding_record.json", {"fixture_boundary": "native loading stub"})
        return {"status": "completed", "origin": "synthetic", "holdout_access_status": "untouched",
                "freeze_manifest_sha256": manifest_hash(frozen), "development_snapshot_manifest_sha256": development_hash}
    binding = publish(root / "parents", "final_model_binding", binding_build)
    def holdout_build(stage):
        (stage / "inputs").mkdir()
        shutil.copytree(snapshot, stage / "snapshot")
        shutil.copytree(development, stage / "inputs/development_snapshot")
        for kind, parent in (("freeze", frozen), ("binding", binding)):
            shutil.copyfile(parent / "manifest.json", stage / "inputs" / f"source_{kind}_manifest.json")
        write_csv(stage / "panel.csv", panel)
        write_csv(stage / "calendar.csv", windows)
        return {"status": "completed", "origin": "synthetic", "holdout_access_status": "untouched",
                "freeze_manifest_sha256": manifest_hash(frozen), "binding_manifest_sha256": manifest_hash(binding),
                "development_snapshot_manifest_sha256": development_hash,
                "source_snapshot_manifest_sha256": snapshot_hash, "holdout_accessed": True,
                "models_fitted": False, "metrics_computed": False}
    holdout = publish(root / "parents", "holdout", holdout_build)
    sessions = trading_schedule("2024-01-01", "2026-01-01").index
    level = np.arange(len(sessions), dtype=float)[:, None]
    price_values = 100 + level * np.linspace(.001, .02, 50)[None, :]
    opens = pd.DataFrame(price_values, index=sessions, columns=sorted(panel.ticker.unique()))
    closes = opens * 1.0002
    patch = pytest.MonkeyPatch()
    from stockrank.reproduction import freeze
    calls = fixed_models.__wrapped__(patch)
    gates = []
    def gate(*paths):
        gates.append(tuple(paths))
        return verify_bundle(paths[2], "holdout")
    patch.setattr(evaluate, "verify_holdout", gate)
    patch.setattr(evaluate, "load_holdout_panel", lambda path: panel.copy())
    patch.setattr(evaluate, "load_holdout_calendar", lambda path: windows.copy())
    patch.setattr(evaluate, "load_holdout_prices", lambda path: (opens, closes))
    try:
        with pytest.MonkeyPatch.context() as creation:
            creation.setattr(freeze, "require_frozen_runtime", lambda header: None)
            output = evaluate.evaluate_test(frozen, binding, holdout, root / "tests")
        yield {"root": root, "freeze": frozen, "binding": binding, "holdout": holdout, "test": output,
               "calls": calls, "gates": gates, "patch": patch}
    finally:
        patch.undo()


def test_actual_test_reports_reuse_statistics_and_seventy_five_complete_accounts(controlled_package):
    state = controlled_package
    header = verify_bundle(state["test"], "controlled_test")
    assert header["test_weeks"] == 104 and header["test_rows"] == 5200
    assert header["formal_interpretation_authorized"] is False
    assert header["families"]["mainline"]["account_count"] == 24
    assert header["families"]["extension"]["account_count"] == 51
    assert header["status"] == "completed"
    assert len(state["gates"]) == 1 and len(state["calls"]) == 23
    for name in ("mainline", "extension"):
        summary = read_json(state["test"] / name / "evaluation/summary.json")
        assert summary["holdout_accessed"] is True and summary["expected_calendar_weeks"] == 104
        accounts = read_json(state["test"] / name / "backtest/summary.json")["accounts"]
        assert all(row["segment"] == "test_2024_2025" for row in accounts)
        assert all(row["expected_holding_periods"] == 104 for row in accounts)
        assert all(row["end_session"].startswith("2025-12-29") for row in accounts)
    assert set(pd.read_csv(state["test"] / "mainline/backtest/t5.csv").cost_bps) == {0, 10, 25}


def test_same_input_generation_is_verified_and_reused_without_new_package(controlled_package, monkeypatch):
    from stockrank.reproduction import freeze
    monkeypatch.setattr(freeze, "require_frozen_runtime", lambda header: pytest.fail("Historical replay invoked execution gate"))
    state = controlled_package
    before = set(state["test"].parent.iterdir())
    gate_count, forward_count = len(state["gates"]), len(state["calls"])
    again = evaluate.evaluate_test(state["freeze"], state["binding"], state["holdout"], state["test"].parent)
    assert again == state["test"] and set(again.parent.iterdir()) == before
    # The existing generation is semantically verified, not overwritten or refit.
    assert len(state["gates"]) == gate_count + 1
    assert len(state["calls"]) == forward_count + 23


def test_portable_evidence_rejects_tampering_and_never_recomputes_floats(controlled_package, tmp_path, monkeypatch):
    state = controlled_package
    paths = []
    for name in ("freeze", "binding", "holdout", "test"):
        destination = tmp_path / name
        shutil.copytree(state[name], destination)
        paths.append(destination)
    def forbidden(*args, **kwargs):
        pytest.fail("Portable evidence verification performed floating-point replay")
    monkeypatch.setattr(evaluate, "predict_fixed", forbidden)
    monkeypatch.setattr(evaluate, "verify_holdout", forbidden)
    monkeypatch.setattr(evaluate, "_analyze_test", forbidden)
    monkeypatch.setattr(evaluate, "_render_accounts", forbidden)
    header = evaluate.verify_test_evidence(*paths)
    assert header["origin"] == "synthetic"
    target = paths[-1] / "mainline/predictions.csv"
    target.chmod(0o644)
    with target.open("a") as stream:
        stream.write("corruption\n")
    with pytest.raises(ValueError, match="SHA-256"):
        evaluate.verify_test_evidence(*paths)


def test_rehashed_report_is_rejected_by_semantic_replay(controlled_package, tmp_path):
    state = controlled_package
    copied = tmp_path / "rehash"
    shutil.copytree(state["test"], copied)
    relative = "mainline/evaluation/summary.json"
    path = copied / relative
    path.chmod(0o644)
    summary = read_json(path)
    summary["specifications"][0]["mean_rank_ic"] = .123456
    write_json(path, summary)
    manifest = read_json(copied / "manifest.json")
    manifest["files"][relative] = sha256_file(path)
    (copied / "manifest.json").chmod(0o644)
    write_json(copied / "manifest.json", manifest)
    with pytest.raises(ValueError, match="replay differs"):
        evaluate.verify_test(state["freeze"], state["binding"], state["holdout"], copied)


@pytest.mark.parametrize("exception", [ValueError, KeyboardInterrupt])
def test_failed_build_never_publishes_partial_test(controlled_package, tmp_path, monkeypatch, exception):
    from stockrank.reproduction import freeze
    monkeypatch.setattr(freeze, "require_frozen_runtime", lambda header: None)
    state = controlled_package
    def fail(*args, **kwargs):
        raise exception("Synthetic interrupted output")
    monkeypatch.setattr(evaluate, "_render", fail)
    with pytest.raises(exception):
        evaluate.evaluate_test(state["freeze"], state["binding"], state["holdout"], tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_wrong_parent_generation_rejected_before_any_test_computation(controlled_package, tmp_path, monkeypatch):
    state = controlled_package
    copied = tmp_path / "binding"
    shutil.copytree(state["binding"], copied)
    path = copied / "manifest.json"
    path.chmod(0o644)
    header = read_json(path)
    header["origin"] = "market"
    write_json(path, header)
    monkeypatch.setattr(evaluate, "predict_fixed", lambda *a: pytest.fail("Ran forward before parent rejection"))
    with pytest.raises(ValueError, match="generations"):
        evaluate.verify_test_evidence(state["freeze"], copied, state["holdout"], state["test"])


@pytest.mark.parametrize("field", ["source_sha256", "dependencies", "git_commit", "lock_sha256", "python"])
def test_new_execution_stops_for_frozen_runtime_drift_before_prediction(tmp_path, monkeypatch, field):
    from stockrank.reproduction import freeze
    # This exercises the actual shared runtime gate, with a complete producer
    # identity and one changed field; upstream evidence is isolated here.
    producer = evaluate._producer()
    frozen = {"artifact_type": "joint_protocol_freeze", "schema_version": 1, "status": "completed",
              "origin": "synthetic", "holdout_accessed": False, "producer": producer}
    directory = tmp_path / "freeze"
    directory.mkdir()
    write_json(directory / "manifest.json", frozen)
    current = deepcopy(producer)
    if field == "source_sha256":
        current[field]["reproduction/evaluate.py"] = "f" * 64
    elif field == "dependencies":
        current[field]["numpy"] = "different-version"
    else:
        current[field] = "different-identity"
    monkeypatch.setattr(freeze, "_producer_record", lambda: current)
    evidence = {key: value * 64 for key, value in (("freeze_manifest_sha256", "a"),
                ("binding_manifest_sha256", "b"), ("holdout_manifest_sha256", "c"))}
    monkeypatch.setattr(evaluate, "_verified_context", lambda *paths: evidence)
    monkeypatch.setattr(evaluate, "_render", lambda *args: pytest.fail("Prediction ran despite runtime drift"))
    with pytest.raises(ValueError, match="runtime differs"):
        evaluate.evaluate_test(directory, tmp_path / "binding", tmp_path / "holdout", tmp_path / "outputs")
    assert not (tmp_path / "outputs").exists()


def test_runtime_change_during_computation_prevents_publication(tmp_path, monkeypatch):
    from stockrank.reproduction import freeze
    directory = tmp_path / "freeze"
    directory.mkdir()
    write_json(directory / "manifest.json", {})
    evidence = {key: value * 64 for key, value in (("freeze_manifest_sha256", "a"),
                ("binding_manifest_sha256", "b"), ("holdout_manifest_sha256", "c"))}
    monkeypatch.setattr(evaluate, "_verified_context", lambda *paths: evidence)
    gates = []
    def gate(header):
        gates.append(header)
        if len(gates) == 2:
            raise ValueError("Execution runtime differs from frozen protocol: source_sha256")
    monkeypatch.setattr(freeze, "require_frozen_runtime", gate)
    def compute(binding, holdout, output, evidence):
        (output / "inputs").mkdir()
        write_json(output / "computed.json", {"synthetic": True})
        return {"status": "completed"}
    monkeypatch.setattr(evaluate, "_render", compute)
    with pytest.raises(ValueError, match="runtime differs"):
        evaluate.evaluate_test(directory, tmp_path / "binding", tmp_path / "holdout", tmp_path / "outputs")
    assert len(gates) == 2
    assert list((tmp_path / "outputs").iterdir()) == []
