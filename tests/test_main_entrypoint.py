"""Source entry point contracts without changing the installed CLI's defaults."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
MAIN = REPO / "main.py"


def invoke(tmp_path, *arguments):
    return subprocess.run([sys.executable, *map(str, arguments)], cwd=tmp_path,
                          capture_output=True, text=True, timeout=90, check=False)


def test_default_is_offline_and_does_not_create_files(tmp_path):
    script = """
import runpy, sys
def offline(event, arguments):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError("The default demo must remain offline")
sys.addaudithook(offline)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    result = invoke(tmp_path, "-c", script, MAIN)
    assert result.returncode == 0, result.stderr
    assert all(word in result.stdout.lower()
               for word in ("synthetic", "ridge", "lightgbm", "mse", "rank ic"))
    assert list(tmp_path.iterdir()) == []


def test_demo_json_matches_all_notebook_predictions(tmp_path):
    output, reference = tmp_path / "results.json", tmp_path / "notebook.json"
    result = invoke(tmp_path, MAIN, "demo", "--output", output)
    assert result.returncode == 0, result.stderr
    lesson = invoke(tmp_path, REPO / "notebooks/lesson_runner.py", "--lesson", "stage3",
                    "--step", "official_candidates", "--output", reference)
    assert lesson.returncode == 0, lesson.stderr
    record = json.loads(output.read_text(encoding="utf-8"))
    expected = json.loads(reference.read_text(encoding="utf-8"))
    assert record["synthetic"] is True
    assert record["data"] == expected["data"]
    assert len(record["data"]["rows"]) == 80
    assert len(record["data"]["weekly_metrics"]) == 4
    assert record["data"]["n_fits_executed"] == 2


def test_existing_output_is_preserved(tmp_path):
    output = tmp_path / "results.json"
    original = b"Preserve this existing result.\x00\n"
    output.write_bytes(original)
    result = invoke(tmp_path, MAIN, "demo", "--output", output)
    assert result.returncode != 0 and result.stderr.strip()
    assert output.read_bytes() == original
    assert list(tmp_path.iterdir()) == [output]


def test_plan_preserves_installed_cli_behavior(tmp_path):
    entry = invoke(tmp_path, MAIN, "plan-validation")
    installed = invoke(tmp_path, "-m", "stockrank.cli", "plan-validation")
    assert entry.returncode == installed.returncode == 0
    assert entry.stdout == installed.stdout
    assert "192" in entry.stdout and "no models trained" in entry.stdout
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("arguments, status, marker", [
    ([MAIN, "--help"], 0, "usage:"),
    ([MAIN, "no-such-command"], 2, "error"),
    (["-m", "stockrank.cli"], 2, "required"),
])
def test_help_errors_and_installed_empty_arguments(tmp_path, arguments, status, marker):
    result = invoke(tmp_path, *arguments)
    assert result.returncode == status
    assert marker in (result.stdout + result.stderr).lower()
    assert list(tmp_path.iterdir()) == []
