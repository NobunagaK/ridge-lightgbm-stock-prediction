"""Fast teaching invariants; native two-fit acceptance is a real Notebook run.

The full-stage integration tests own genuine expensive upstream fixtures. These
checks do not invent successful model/validation/freeze records in their place.
"""

import ast
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
import pytest

from notebooks import teaching
from notebooks.lessons import stage7
from stockrank import models


def forbidden(*args, **kwargs):
    pytest.fail("Selection mechanisms must stay offline and must not fit models")


def test_selection_bias_distinguishes_independent_test_from_reselection(tmp_path, monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(models, "fit_model", forbidden)
    result = stage7.run_step("selection_bias", work_dir=tmp_path)
    json.dumps(result, allow_nan=False)
    assert result["true_effect"] == 0
    rows = result["rows"]
    assert [r["candidates"] for r in rows] == [1, 5, 20]
    assert rows[0]["validation_best_mean"] < rows[1]["validation_best_mean"] < rows[2]["validation_best_mean"]
    assert rows[-1]["test_selected_best_mean"] > 0.20
    assert all(abs(r["fixed_winner_test_mean"]) < 0.01 for r in rows)
    assert result["example_frozen_winner"] == int(np.argmax(result["example_validation"]))
    assert result["mechanism_only"] is True
    assert result["real_holdout_accessed"] is False


def test_first_contract_step_does_not_create_data_or_claim_market_test(tmp_path):
    record = stage7.run_step("contracts", work_dir=tmp_path)
    assert record["synthetic_holdout_accessed"] is False
    assert record["real_holdout_accessed"] is False
    assert [r["stage"] for r in record["rows"]] == [
        "development",
        "freeze",
        "bind",
        "holdout",
        "reproduction",
    ]
    assert not list(tmp_path.glob("**/panel.csv"))
    with pytest.raises(ValueError, match="Unknown stage7"):
        stage7.run_step("made_up_success", work_dir=tmp_path)


def test_cache_requires_prerequisites_and_detects_payload_edits(tmp_path):
    with pytest.raises(ValueError, match="prerequisite"):
        stage7._path(tmp_path, "reference_freeze")
    # This is a generic integrity fixture, not a fabricated scientific bundle.
    artifact = tmp_path / "integrity_example"
    artifact.mkdir()
    payload = artifact / "example.txt"
    payload.write_text("a retained teaching note")
    manifest = {
        "schema_version": 1,
        "files": {"example.txt": hashlib.sha256(payload.read_bytes()).hexdigest()},
    }
    (artifact / "manifest.json").write_text(json.dumps(manifest))
    stage7._remember(tmp_path, "example", artifact, 0.1)
    assert stage7._path(tmp_path, "example") == artifact
    payload.write_text("changed without updating the bound digest")
    with pytest.raises(ValueError, match="SHA-256"):
        stage7._path(tmp_path, "example")


def test_runner_stage7_dispatch_and_explicit_market_scope(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    target = tmp_path / "contract.json"
    result = subprocess.run(
        [
            sys.executable,
            str(repo / "notebooks/lesson_runner.py"),
            "--lesson",
            "stage7",
            "--step",
            "contracts",
            "--output",
            str(target),
        ],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    record = json.loads(target.read_text())
    assert record["lesson"] == "stage7"
    assert record["holdout_scope"] == "real_market"
    assert record["holdout_accessed"] is False
    assert record["synthetic_holdout_exercise"] is True
    assert record["data"]["synthetic_holdout_accessed"] is False


def test_notebook_structure_branch_and_exact_shared_startup():
    repo = Path(__file__).resolve().parents[1]
    notebook = json.loads((repo / "notebooks" / teaching.LESSONS["stage7"]).read_text())
    (bootstrap,) = [cell for cell in notebook["cells"] if cell["id"] == "shared-bootstrap"]
    assert "".join(bootstrap["source"]) == (repo / "notebooks/_teaching_bootstrap.py").read_text()
    steps = []
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        assert not any(ord(char) < 32 and char not in "\n\t\r" for char in source)
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None and not cell["outputs"]
        tree = ast.parse(source)
        if cell["id"] == "parameters":
            parameters = {}
            exec(compile(source, "parameters", "exec"), parameters)
            assert parameters["LESSON"] == "stage7"
            assert parameters["REPO_REF"] == "feat/freeze-reproduction"
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "lab"
                and node.func.attr == "run"
            ):
                assert ast.literal_eval(node.args[0]) == "stage7"
                steps.append(ast.literal_eval(node.args[1]))
    assert steps == list(stage7.STEPS)
    runtime = (repo / "notebooks/teaching.py").read_text()
    assert "notebooks/lessons/stage7_inputs.py" in runtime


def test_failed_operation_is_not_silently_resampled(tmp_path):
    calls = []

    def fail():
        calls.append("started")
        raise ValueError("deliberate failure")

    with pytest.raises(ValueError, match="deliberate failure"):
        stage7._cached(tmp_path, "controlled_operation", fail)
    with pytest.raises(ValueError, match="Previous operation failed"):
        stage7._cached(tmp_path, "controlled_operation", fail)
    assert calls == ["started"]
    state = json.loads((tmp_path / "lesson_state.json").read_text())
    assert state["failed_operations"]["controlled_operation"]["message"] == "deliberate failure"


def test_final_fit_cannot_start_without_freeze(tmp_path, monkeypatch):
    from stockrank import final_fit
    from stockrank.posttraining import runner

    monkeypatch.setattr(final_fit, "fit_final_models", forbidden)
    monkeypatch.setattr(runner, "fit_final_posttraining", forbidden)
    with pytest.raises(ValueError, match="reference_freeze"):
        stage7._fit_bind(tmp_path, "reference")


def test_interruption_is_retained_without_claiming_training_failure(tmp_path, monkeypatch):
    def interrupt(root):
        raise KeyboardInterrupt()

    monkeypatch.setattr(stage7, "_development_inputs", interrupt)
    with pytest.raises(KeyboardInterrupt):
        stage7.run_step("development_inputs", work_dir=tmp_path)
    record = json.loads((tmp_path / "development_inputs_failure.json").read_text())
    assert record["status"] == "interrupted"
    assert record["type"] == "KeyboardInterrupt"


def test_only_explicit_deterministic_report_retry_retains_prior_failure(tmp_path):
    state = stage7._state(tmp_path)
    state["failed_operations"] = {
        "reference_report": {"status": "failed", "type": "ValueError", "message": "backend unavailable"}
    }
    stage7._write(tmp_path / "lesson_state.json", state)
    target = tmp_path / "report_integrity_fixture"
    target.mkdir()
    (target / "display.txt").write_text("deterministic display")
    stage7._write(
        target / "manifest.json",
        {
            "schema_version": 1,
            "files": {"display.txt": hashlib.sha256((target / "display.txt").read_bytes()).hexdigest()},
        },
    )
    restored = stage7._cached(tmp_path, "reference_report", lambda: target, retry_report=True)
    assert restored == target
    assert stage7._state(tmp_path)["retry_history"][0]["prior_failure"]["message"] == "backend unavailable"
    with pytest.raises(ValueError, match="limited to deterministic"):
        stage7._cached(tmp_path, "candidate_main_validation", forbidden, retry_report=True)


def test_statistics_display_uses_real_production_summary_fields():
    import pandas as pd
    from stockrank.evaluation.statistics import _descriptive

    rows = pd.DataFrame(
        {"rank_ic": [0.1, 0.2], "mse": [0.01, 0.02], "mae": [0.03, 0.04], "score_std": [1.0, 1.0]}
    )
    summary = _descriptive(rows)
    assert summary["defined_rank_weeks"] == 2
    notebook = json.loads(
        (Path(__file__).resolve().parents[1] / "notebooks/07_freeze_reproduction.ipynb").read_text()
    )
    cell = next(
        "".join(c["source"])
        for c in notebook["cells"]
        if c["cell_type"] == "code" and "statistics = lab.run" in "".join(c["source"])
    )
    assert '"defined_rank_weeks"' in cell and '"ic_weeks"' not in cell
