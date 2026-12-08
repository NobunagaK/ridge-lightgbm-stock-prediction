"""Execute engineering lessons offline and check the boundaries their explanations rely on."""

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
from notebooks.lessons import stage0


REPO = Path(__file__).resolve().parents[1]


def forbidden(*args, **kwargs):
    pytest.fail("Stage 0 must not access market data or fit a model")


@pytest.mark.parametrize("step", stage0.STEPS)
def test_each_engineering_step_executes_its_checks_without_market_or_models(step, monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr("stockrank.data.download_history", forbidden)
    monkeypatch.setattr("sklearn.linear_model.Ridge.fit", forbidden)
    monkeypatch.setattr("lightgbm.LGBMRegressor.fit", forbidden)
    result = stage0.run_step(step)
    assert result["synthetic"] is True and result["holdout_accessed"] is False
    assert result["model_fits"] == 0
    json.dumps(result, allow_nan=False)


def test_config_path_and_yaml_storage_have_different_anchors(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = stage0.run_step("paths")
    assert Path.cwd() == tmp_path
    assert {row["resolved_storage"] for row in result["rows"]} == {"project/data"}
    assert len({row["wrong_cwd_relative_storage"] for row in result["rows"]}) == 2
    assert result["relative_config_from_wrong_cwd"] == "FileNotFoundError"
    assert not result["storage_created_by_load_config"]


def test_hash_case_distinguishes_copy_integrity_from_replaced_identity():
    result = stage0.run_step("hashes")
    original = hashlib.sha256(result["original_text"].encode()).hexdigest()
    altered = hashlib.sha256(result["altered_text"].encode()).hexdigest()
    assert [row["sha256"] for row in result["rows"]] == [original, original, altered]
    assert original != altered
    assert result["new_self_consistent_manifest_passes"]
    assert not result["new_manifest_matches_original_identity"]


@pytest.mark.parametrize("entry,exit_", [(0, 110), (-10, 110), (100, float("nan")), (float("inf"), 110)])
def test_arithmetic_reference_rejects_prices_with_no_valid_return(entry, exit_):
    with pytest.raises(ValueError, match="finite and strictly positive"):
        stage0.simple_return(entry, exit_)


def test_actual_pipeline_preserves_holiday_dates_and_missing_exit():
    result = stage0.run_step("integration")
    assert [row["session"] for row in result["prices"]] == ["2020-09-08", "2020-09-14"]
    assert [row["adjusted_open"] for row in result["prices"]] == [100, 110]
    assert result["label"] == result["reloaded_label"] == 110 / 100 - 1
    assert result["reloaded_dates"] == [{"signal_session": "2020-09-04", "entry_session": "2020-09-08",
                                           "exit_session": "2020-09-14"}]
    assert result["missing_exit_label"] is None and not result["missing_exit_is_filled"]
    assert result["audit"]["status"] == "checks_passed"
    assert not result["research_snapshot_created"]


def test_generator_state_continues_while_reseeding_restarts():
    result = stage0.run_step("randomness")
    rows = result["rows"]
    assert [r["first"] for r in rows] == [r["same_seed_restart"] for r in rows]
    assert [r["continuation"] for r in rows] == [r["state_resume"] for r in rows]
    assert [r["continuation"] for r in rows] != [r["same_seed_restart"] for r in rows]


def test_float_tolerance_does_not_certify_the_same_top_stock():
    result = stage0.run_step("float_tolerance")
    first = np.array([row["first_score"] for row in result["rows"]])
    second = np.array([row["second_score"] for row in result["rows"]])
    assert np.allclose(first, second, atol=result["atol"], rtol=result["rtol"])
    assert np.argmax(first) != np.argmax(second)
    assert not result["same_top"]


def test_stage0_child_process_enforces_its_own_network_guard():
    result = stage0._process("import socket\nsocket.getaddrinfo('example.invalid', 443)\n")
    assert result.returncode != 0
    assert "Engineering lesson computations remain offline" in result.stderr


def test_new_runner_entry_exports_json_once_without_overwriting(tmp_path):
    output = tmp_path / "hashes.json"
    command = [sys.executable, str(REPO / "notebooks/lesson_runner.py"),
               "--lesson", "stage0", "--step", "hashes", "--output", str(output)]
    first = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    before = output.read_bytes()
    record = json.loads(before)
    assert record["lesson"] == "stage0" and record["data"]["step"] == "hashes"
    second = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert second.returncode != 0 and "FileExistsError" in second.stderr
    assert output.read_bytes() == before


def test_notebook_exposes_all_registered_steps_and_explicit_review_ref():
    notebook = json.loads((REPO / "notebooks/00_engineering.ipynb").read_text())
    assert teaching.LESSONS["stage0"] == "00_engineering.ipynb"
    calls = []
    parameters = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None and cell["outputs"] == []
        tree = ast.parse("".join(cell["source"]))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "lab"
                    and node.func.attr == "run"):
                calls.append(ast.literal_eval(node.args[1]))
        if cell["id"] == "parameters":
            exec(compile(tree, "stage0-parameters", "exec"), parameters)
    assert calls == list(stage0.STEPS)
    assert parameters["LESSON"] == "stage0"
    assert parameters["REPO_REF"] in {"docs/self-study-completion", "main"}
    assert parameters["REPO_PATH"] == parameters["EXPECTED_COMMIT"] == ""


def test_unknown_stage0_step_is_rejected():
    with pytest.raises(ValueError, match="Unknown stage0"):
        stage0.run_step("download_market")
