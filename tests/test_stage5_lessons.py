"""Synthetic statistical teaching must stay executable, honest and independent of fitting."""

import ast
import json
from pathlib import Path
import shutil
import socket
from types import SimpleNamespace

import numpy as np
import pytest

from notebooks.lessons import stage5, stage_e
from notebooks import teaching
from stockrank import models
from stockrank.evaluation import adapters, runner


def forbidden(*args, **kwargs):
    pytest.fail("Statistical lessons must not fit models or access the network")


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    folder = tmp_path_factory.mktemp("stage5-teaching") / "stage5_work"
    records = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(models, "fit_model", forbidden)
        patch.setattr(socket.socket, "connect", forbidden)
        patch.setattr(socket, "getaddrinfo", forbidden)
        for step in stage5.STEPS:
            records[step] = stage5.run_step(step, work_dir=folder)
            json.dumps(records[step], allow_nan=False)
    return folder, records


def test_all_fourteen_steps_run_without_fitting_or_market_data(completed):
    root, records = completed
    assert len(records) == 14
    for item in records.values():
        assert item["purpose"] == "teaching" and item["synthetic"] is True
        assert item["holdout_accessed"] is False
    inputs = records["synthetic_inputs"]
    assert inputs["calendar_weeks"] == 103 and inputs["panel_rows"] == 5150
    assert inputs["mainline_prediction_rows"] == 5150 * 8
    assert inputs["extension_prediction_rows"] == 5150 * 17
    panel, main, extension, calendar = stage5._inputs(root)
    assert calendar.entry_year.unique().tolist() == [2022, 2023]
    assert panel.entry_session.dt.year.max() == 2023
    assert set(extension.seed.dropna().astype(int)) == set(stage5.SEEDS)
    assert len(extension.loc[extension.specification.eq("C-SUP")]) == 5150
    assert main.loc[main.specification.eq("B1"), "y_pred_return"].isna().all()
    assert all(row["status"] == "not_requested" for row in records["read_only_artifacts"]["rows"])


def test_hand_examples_and_scale_have_independent_expected_answers(completed):
    _, records = completed
    hand = records["hand_metrics"]
    assert hand["sample_std_example"] == pytest.approx(0.1)
    assert hand["one_week_sample_std"] is None
    assert hand["production_week"]["mse"] == pytest.approx(0.00044)
    assert hand["production_week"]["mae"] == pytest.approx(0.02)
    assert hand["hand_rank_ic"] == pytest.approx(hand["scipy_rank_ic"], abs=1e-14)
    assert records["weekly_weighting"]["equal_week_mse"] == pytest.approx(0.0005)
    scale = records["scale_policy"]["rows"]
    np.testing.assert_allclose([row["rank_ic"] for row in scale], 1.0)
    assert scale[2]["mse"] == pytest.approx(16 * scale[1]["mse"])
    assert records["seed_hierarchy"]["mean_seed_ic"] != records["seed_hierarchy"]["ensemble_ic"]
    assert records["weekly_metrics"]["missing_label_still_predicted"] == 1


def test_long_series_uses_full_registered_statistics_and_common_primary_draws(completed):
    _, records = completed
    main = records["mainline_interval"]
    interval = main["interval"]
    assert (
        interval["status"],
        interval["block_length"],
        interval["repetitions"],
        interval["confidence"],
    ) == ("ok", 4, 2000, 0.95)
    assert interval["paired_week_count"] == 103
    assert all(item["mean_weekly_mae"] is None for item in main["rows"])
    extension = records["extension_intervals"]
    assert len(extension["rows"]) == 6 and len(extension["seed_rows"]) == 17
    for item in extension["rows"]:
        assert item["status"] == "ok" and item["paired_week_count"] == 103
        assert item["repetitions"] == 5000 and item["confidence"] == 0.975
    assert extension["shared_primary_sampling"] is True
    assert records["decision_boundaries"]["claim_authorized"] is False
    assert [row["unstable"] for row in records["decision_boundaries"]["coverage_boundary"]] == [False, True]


def test_short_segments_and_e_step17_really_use_bootstrap_rejection(tmp_path, completed):
    _, records = completed
    cases = records["calendar_gaps"]["rows"]
    assert [item["status"] for item in cases] == [
        "insufficient_contiguous_weeks",
        "degenerate_single_block",
        "ok",
    ]
    assert cases[0]["lower"] is cases[1]["lower"] is None
    axis = [row["week_ordinal"] for row in records["calendar_gaps"]["holiday_axis"]]
    assert np.diff(axis).tolist() == [1, 1]
    result = stage_e.run_step("statistical_contract", work_dir=tmp_path)
    assert result["bootstrap_executed"] is True and result["market_weeks"] == 6
    for item in result["registered_intervals"].values():
        assert item["segment_lengths"] == [3, 3]
        assert item["status"] == "insufficient_contiguous_weeks" and item["resampled_repetitions"] == 0
        assert item["lower"] is item["upper"] is None
    assert result["separate_L2_mechanism"]["status"] == "ok"
    assert result["actual_resampled_repetitions"] == 500


def test_ar1_repetition_counts_and_variance_formula(completed):
    _, records = completed
    ar = records["ar1_simulation"]
    assert len(ar["rows"]) == ar["simulations"] * 2 == 128
    assert ar["actual_resampled_repetitions"] == 64000
    phi, n = 0.7, 104
    covariance = np.fromfunction(lambda i, j: phi ** abs(i - j), (n, n))
    assert ar["exact_variance_of_mean"] == pytest.approx(covariance.sum() / n**2)
    assert ar["exact_variance_of_mean"] > ar["iid_variance_of_mean"]
    # Finite Monte Carlo coverage need not hit .95 or have wider MBB on every sample.
    assert all(0 <= row["coverage"] <= 1 for row in ar["summary"])


def test_cached_inputs_and_statistics_are_verified_and_reused(completed, monkeypatch, tmp_path):
    root, _ = completed
    monkeypatch.setattr(stage5, "analyze", forbidden)
    stage5.run_step("mainline_interval", work_dir=root)
    stage5.run_step("extension_intervals", work_dir=root)
    copied = tmp_path / "copy"
    shutil.copytree(root, copied)
    changed = copied / "statistics/mainline/results.json"
    changed.write_text(changed.read_text() + " ")
    with pytest.raises(ValueError, match="SHA-256"):
        stage5.run_step("mainline_interval", work_dir=copied)
    changed = root / "invented_inputs/panel.csv"
    original = changed.read_bytes()
    try:
        changed.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="SHA-256"):
            stage5.run_step("weekly_metrics", work_dir=root)
    finally:
        changed.write_bytes(original)


def test_optional_package_rejects_unknown_market_and_changed_cache_before_reporting(
    completed, tmp_path, monkeypatch
):
    root, _ = completed
    folder = tmp_path / "copy"
    shutil.copytree(root, folder)
    source = tmp_path / "source"
    source.mkdir()
    (source / "manifest.json").write_text("{}")
    stage5._write(folder / "package_sources.json", {"mainline": str(source)})
    monkeypatch.setattr(runner, "run_evaluation", forbidden)
    for origin in ("unknown", "market"):
        monkeypatch.setattr(
            adapters, "load_evaluation_input", lambda *args, origin=origin: SimpleNamespace(origin=origin)
        )
        with pytest.raises(ValueError, match="only explicitly synthetic"):
            stage5.run_step("read_only_artifacts", work_dir=folder)
    monkeypatch.setattr(adapters, "load_evaluation_input", lambda *args: SimpleNamespace(origin="synthetic"))
    stage5._write(folder / "package_runs.json", {"mainline": "old-evaluation"})
    monkeypatch.setattr(runner, "verify_evaluation", lambda *args: {"source_manifest_sha256": "old-source"})
    with pytest.raises(ValueError, match="differs from the cached report"):
        stage5.run_step("read_only_artifacts", work_dir=folder)


def test_export_inventory_and_notebook_review_branch_contract(completed):
    root, _ = completed
    # Refresh inventory after the explicit re-run test appended another ledger record.
    stage5.run_step("resources", work_dir=root)
    manifest = stage5._read(root / "manifest.json")
    for name, digest in manifest["files"].items():
        assert stage5.sha256_file(root / name) == digest
    assert "package_sources.json" not in manifest["files"]
    repo = Path(__file__).resolve().parents[1]
    for lesson in ("stage5", "stage_e"):
        notebook = json.loads((repo / "notebooks" / teaching.LESSONS[lesson]).read_text())
        settings = next(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code" and "REPO_REF = " in "".join(cell["source"])
        )
        namespace = {}
        exec(compile(settings, "settings", "exec"), namespace)
        assert namespace["REPO_REF"] == "feat/evaluation-uncertainty"
        for cell in notebook["cells"]:
            source = "".join(cell["source"])
            assert not any(ord(char) < 32 and char not in "\n\t\r" for char in source)
            if cell["cell_type"] == "code":
                ast.parse(source)
                assert not cell["outputs"] and cell["execution_count"] is None
