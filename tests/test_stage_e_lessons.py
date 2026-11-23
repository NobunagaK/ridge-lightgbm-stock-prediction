"""Real, explicitly shortened synthetic E lessons; never formal or market training."""

import json
from pathlib import Path
import shutil
import socket
from types import SimpleNamespace

import numpy as np
import pytest

from notebooks.lessons import stage_e
from notebooks import teaching
from stockrank import data
from stockrank.posttraining import diagnostics


def forbidden(*args, **kwargs):
    pytest.fail("The lesson must not download prices or secretly repeat completed teaching training")


@pytest.fixture(scope="module")
def completed_lessons(tmp_path_factory):
    root = tmp_path_factory.mktemp("stage-e-teaching") / "stage_e_work"
    records = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", forbidden)
        patch.setattr(socket, "getaddrinfo", forbidden)
        patch.setattr(data, "download_history", forbidden)
        patch.setattr(data.yf, "download", forbidden)
        for step in stage_e.STEPS:
            result = stage_e.run_step(step, work_dir=root)
            json.dumps(result, allow_nan=False)
            assert result["purpose"] == "teaching" and result["synthetic"] is True
            assert result["holdout_accessed"] is False
            records[step] = result
    return root, records


def test_full_eighteen_step_flow_uses_actual_five_group_results(completed_lessons):
    _, records = completed_lessons
    assert len(records) == 18
    groups = records["five_groups"]
    assert {row["group"] for row in groups["rows"]} == set(stage_e.GROUPS)
    counts = {row["group"]: row["budget"] for row in groups["rows"]}
    assert counts["E-PG"]["training_reward_calls"] == counts["E-SPSA"]["training_reward_calls"] == 512
    assert counts["E-PG"]["training_steps"] == 8
    assert counts["E-SPSA"]["training_steps"] == 1
    assert counts["C-RANK"]["training_reward_calls"] == 0
    assert counts["C-RANK"]["training_pair_evals"] > 0
    assert groups["formal_selection_created"] is False
    assert records["registered_search"]["curve_count"] == 144
    assert records["registered_search"]["validation_nodes"] == 576
    assert records["registered_search"]["formal_curves_executed"] == 0
    assert records["ablations"]["formal_ablation_curves_executed"] == 0


def test_signal_gate_is_not_reapplied_after_missing_labels(completed_lessons):
    _, records = completed_lessons
    rows = records["eligibility"]["rows"]
    assert [(row["N_signal"], row["usable_weeks"], row["N_active"]) for row in rows] == [
        (50, 1, 2), (39, 0, 0), (50, 0, 0)]


def test_gradient_and_scale_examples_have_independent_expectations(completed_lessons):
    _, records = completed_lessons
    pg = records["pg_loo"]
    assert pg["independent_batches"] == 1024 and pg["actions_per_batch"] == 8
    for coordinate in pg["mc"]:
        assert coordinate["absolute_error"] <= coordinate["acceptance"]
    np.testing.assert_allclose(pg["fixed_action_gradient"], pg["finite_difference"], atol=1e-8, rtol=1e-6)
    scales = records["scale_trap"]["rows"]
    assert all(row["fixed_intercept"] == .4 for row in scales)
    np.testing.assert_allclose([row["deterministic_ic"] for row in scales], 1., atol=1e-12)
    assert np.all(np.diff([row["expected_noisy_ic"] for row in scales]) > 0)
    assert records["adam_pairwise"]["pair_count"] == 2


def test_fixed_b_probe_compares_current_policies_without_relabeling_spsa_samples(completed_lessons):
    _, records = completed_lessons
    groups = records["five_groups"]
    probe = groups["fixed_b_probe_specification"]
    assert len(probe["week_keys"]) == 8 and probe["noise_seed"] == 548709
    for method in ("C-RANK", "E-PG", "E-SPSA"):
        expected_steps = [0, 1] if method == "E-SPSA" else [0, 2, 4, 8]
        assert [row["step"] for row in groups["fixed_b_probes"][method]] == expected_steps
        for row in groups["fixed_b_probes"][method]:
            assert row["week_keys"] == probe["week_keys"]
            assert row["diagnostic_calls"] == 72 and row["status"] == "available"
    spsa = groups["trajectories"]["E-SPSA"][0]
    assert spsa["reward_mean"] is None and spsa["objective_before_update"] is None
    assert np.isfinite(spsa["probe_reward_mean"])
    assert spsa["reward_semantics"] == "plus_minus_parameter_probes"


def test_three_seed_label_shuffle_retrains_a_and_b_with_unchanged_validation(completed_lessons):
    root, records = completed_lessons
    result = records["ablations"]["retraining_diagnostics"]
    assert result["plan"]["seeds"] == [11, 29, 47]
    assert result["plan"]["curve_count"] == 6
    assert result["plan"]["validation_labels"] == "original_unchanged"
    assert result["saved_reference_fit_attempts"] == 108
    assert result["resources"]["training"]["training_steps"] == 48
    assert result["resources"]["training"]["training_reward_calls"] == 3072
    assert len(result["rows"]) == 6 and len(result["trials"]) == 18
    assert all(row["valid_seed_count"] == 3 for row in result["rows"])
    manifest = diagnostics.verify_diagnostics(root / result["path"])
    assert manifest["selection_created"] is False and manifest["synthetic"] is True


def test_resume_and_export_retain_actual_artifacts_and_no_fake_statistics(completed_lessons):
    root, records = completed_lessons
    restored = records["restoration"]
    assert restored["rng_exact"] is restored["adam_state_checked"] is True
    assert restored["resume_max_theta_error"] <= 1e-12
    assert "SHA-256" in restored["damaged_package"]["message"]
    assert "version" in restored["wrong_version"]["message"].lower()
    assert not list(root.glob("damaged-policy-*")) and not list(root.glob("version-policy-*"))
    statistics = records["statistical_contract"]
    assert statistics["bootstrap_executed"] is True and statistics["confidence_interval"] is None
    assert statistics["market_weeks"] == 6
    assert all(item["status"] == "insufficient_contiguous_weeks" for item in statistics["registered_intervals"].values())
    assert statistics["separate_L2_mechanism"]["status"] == "ok"
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["formal_selection_created"] is False
    assert "policies/E-PG/policy.json" in manifest["files"]
    for relative, digest in manifest["files"].items():
        assert stage_e.sha256_file(root / relative) == digest


def test_repeated_cells_reuse_saved_curves(completed_lessons, monkeypatch):
    root, _ = completed_lessons
    monkeypatch.setattr(stage_e, "run_curve", forbidden)
    monkeypatch.setattr(stage_e, "fit_reference", forbidden)
    monkeypatch.setattr(stage_e, "fit_supervised_control", forbidden)
    monkeypatch.setattr(diagnostics, "run_diagnostics", forbidden)
    assert stage_e.run_step("initialization", work_dir=root)["reused"] is True
    assert stage_e.run_step("five_groups", work_dir=root)["reused"] is True
    assert stage_e.run_step("ablations", work_dir=root)["retraining_diagnostics"]["reused"] is True
    stage_e.run_step("restoration", work_dir=root)
    stage_e.run_step("resources", work_dir=root)


def test_group_interrupt_keeps_completed_groups_and_resumes_only_remaining_steps(
        completed_lessons, tmp_path, monkeypatch):
    source, _ = completed_lessons
    root = tmp_path / "interrupted"
    shutil.copytree(source, root)
    state = stage_e._state(root)
    completed_rank = state["five_groups"]["C-RANK"]
    stage_e._remember(root, five_groups={"C-RANK": completed_rank})
    for name in ("E-PG", "E-SPSA"):
        shutil.rmtree(root / "curves" / name)
    rank_bytes = (root / "curves/C-RANK/latest.json").read_bytes()
    original = stage_e._curve

    def stop_pg(root, name, reference, config, **kwargs):
        assert name != "C-RANK", "The completed group must not be retrained"
        if name == "E-PG":
            paused = original(root, name, reference, config, stop_after=3)
            assert paused["status"] == "interrupted"
            raise KeyboardInterrupt("synthetic notebook-cell interruption")
        return original(root, name, reference, config, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(stage_e, "_curve", stop_pg)
        with pytest.raises(KeyboardInterrupt):
            stage_e.run_step("five_groups", work_dir=root)
    assert stage_e._read(root / "teaching_ledger.json")[-1]["status"] == "interrupted"
    result = stage_e.run_step("five_groups", work_dir=root)
    assert result["new_training_costs"]["training_steps"] == 6  # remaining PG 5 + SPSA 1
    assert result["new_training_costs"]["training_reward_calls"] == 5 * 64 + 512
    assert (root / "curves/C-RANK/latest.json").read_bytes() == rank_bytes
    pg = stage_e.load_checkpoint(root / "curves/E-PG/latest.json")
    assert pg["status"] == "completed" and pg["step"] == 8


def test_partial_reference_cache_does_not_repeat_completed_a_fit(completed_lessons, tmp_path, monkeypatch):
    source, _ = completed_lessons
    root = tmp_path / "reference-partial"
    shutil.copytree(source, root)
    state = stage_e._state(root)
    state.pop("supervised_sha256")
    state.pop("references_ready")
    stage_e._write(root / "state.json", state)
    monkeypatch.setattr(stage_e, "fit_reference", forbidden)
    result = stage_e.run_step("initialization", work_dir=root)
    assert result["fitted_groups_this_call"] == ["C-SUP"]
    assert stage_e._read(root / "teaching_ledger.json")[-1]["operation_counts"]["official_ridge_fit_attempts"] == 9


def test_completed_diagnostic_is_recovered_if_subprocess_lost_its_return_path(completed_lessons, tmp_path, monkeypatch):
    source, _ = completed_lessons
    root = tmp_path / "lost-path"
    shutil.copytree(source, root)
    state = stage_e._state(root)
    retained = state.pop("diagnostic_retraining_path")
    stage_e._write(root / "state.json", state)
    monkeypatch.setattr(diagnostics, "run_diagnostics", forbidden)
    result = stage_e._diagnostic_retraining(root)
    assert result["path"] == retained and result["reused"] is True
    assert all(count == 0 for count in result["new_training_costs"].values())


def test_notebook_has_clean_outputs_canonical_startup_and_eighteen_ordered_steps():
    repo = Path(__file__).resolve().parents[1]
    notebook = json.loads((repo / "notebooks/08_powell_extension.ipynb").read_text())
    sources = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, "E notebook cell", "exec")
            assert cell["execution_count"] is None and cell["outputs"] == []
            sources.append(source)
    startup = next(cell for cell in notebook["cells"] if cell["id"] == "shared-bootstrap")
    assert "".join(startup["source"]) == (repo / "notebooks/_teaching_bootstrap.py").read_text()
    code = "\n".join(sources).replace('"stage_e", "', '"stage_e","')
    positions = []
    for step in stage_e.STEPS:
        call = f'lab.run("stage_e","{step}")'
        assert code.count(call) == 1
        positions.append(code.index(call))
    assert positions == sorted(positions)


def test_prepare_records_nested_sources_and_detects_their_changes(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    paths = ["pyproject.toml", "uv.lock", "notebooks/08_powell_extension.ipynb", "notebooks/teaching.py",
             "notebooks/lesson_runner.py", "notebooks/_teaching_bootstrap.py", "notebooks/lessons/stage_e.py",
             "src/stockrank/posttraining/policy.py"]
    for name in paths:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("source fixture")
    lab = teaching.TeachingSession(repo, "stage_e", output_root=tmp_path / "runs")
    monkeypatch.setattr(teaching.shutil, "which", lambda name: "/fixture/uv")
    monkeypatch.setattr(teaching.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="uv 0.13.6\n"))
    monkeypatch.setattr(teaching.subprocess, "check_output", lambda *a, **k: '{"python":"fixture","packages":{}}')
    monkeypatch.setattr(lab, "_git", lambda *args: "" if args[0] == "status" else "fixture")
    lab.prepare()
    relative = "src/stockrank/posttraining/policy.py"
    assert relative in lab.metadata["source_sha256"]
    (repo / relative).write_text("changed nested source")
    monkeypatch.setattr(teaching.subprocess, "run", forbidden)
    with pytest.raises(RuntimeError, match="源码"):
        lab.run("stage_e", "problem")


def test_unknown_and_missing_prerequisites_are_explicit(tmp_path):
    with pytest.raises(ValueError, match="Unknown"):
        stage_e.run_step("read_test_prices", work_dir=tmp_path)
    with pytest.raises(ValueError, match="partitions"):
        stage_e.run_step("initialization", work_dir=tmp_path)
    with pytest.raises(ValueError, match="initialization"):
        stage_e.run_step("five_groups", work_dir=tmp_path)
