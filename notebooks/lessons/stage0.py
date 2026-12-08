"""Small offline engineering experiments, separate from research artifacts and fitting."""

from copy import deepcopy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib

import numpy as np
import pandas as pd
import yaml

from stockrank.audit import audit_history, normalize_history
from stockrank.calendar import trading_schedule, weekly_windows
from stockrank.config import load_config
from stockrank.labels import opening_returns


REPO = Path(__file__).resolve().parents[2]
STEPS = (
    "environment", "paths", "configuration", "cli", "hashes",
    "pure_function", "integration", "randomness", "float_tolerance", "provenance",
)


def _process(code, *arguments, cwd=None):
    """Use this interpreter, never a shell or a PATH-dependent bare `python`."""
    # Child processes do not inherit Python audit hooks from lesson_runner.
    guard = (
        "import sys\n"
        "def deny_network(event, values):\n"
        "    if event in {'socket.connect', 'socket.getaddrinfo'}:\n"
        "        raise RuntimeError('Engineering lesson computations remain offline')\n"
        "sys.addaudithook(deny_network)\n"
    )
    return subprocess.run(
        [sys.executable, "-I", "-c", guard + code, *map(str, arguments)],
        cwd=cwd or REPO, capture_output=True, text=True, check=False, timeout=60,
    )


def _successful_json(result):
    if result.returncode:
        raise RuntimeError(f"Offline subprocess failed ({result.returncode}): {result.stderr}")
    return json.loads(result.stdout)


def _config_document():
    return {
        "purpose": "feasibility",
        "data": {
            "tickers": ["SYN"], "start": "2020-08-31", "end": "2020-09-22",
            "calendar": "XNYS", "timeout_seconds": 10,
        },
        "storage": {"data_dir": "../data"},
        "audit": {"extreme_return_threshold": 0.5},
    }


def _write_config(root, document=None):
    path = root / "project" / "configs" / "demo.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document or _config_document()), encoding="utf-8")
    return path


def _environment():
    example_value = 17
    assert locals()["example_value"] == 17
    child = _successful_json(_process(
        "import json, os\n"
        "print(json.dumps({'pid': os.getpid(), 'python': sys.executable, "
        "'has_notebook_variable': 'example_value' in globals()}))\n"
    ))
    assert child["pid"] != os.getpid() and not child["has_notebook_variable"]
    declaration = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))
    locked = {item["name"]: item["version"] for item in lock["package"] if "version" in item}
    packages = [
        {"package": name, "installed": importlib.metadata.version(name), "locked": locked.get(name)}
        for name in ("numpy", "pandas", "scikit-learn", "lightgbm")
    ]
    return {
        "rows": [
            {"quantity": "calculation interpreter", "value": sys.executable},
            {"quantity": "Python", "value": platform.python_version()},
            {"quantity": "working directory", "value": str(Path.cwd())},
            {"quantity": "virtual environment prefix", "value": sys.prefix},
            {"quantity": "base interpreter prefix", "value": sys.base_prefix},
            {"quantity": "declared Python range", "value": declaration["project"]["requires-python"]},
        ],
        "packages": packages,
        "processes": [
            {"role": "lesson process", "pid": os.getpid(), "example_value": example_value},
            {"role": "fresh child", "pid": child["pid"], "example_value": "not defined"},
        ],
        "child_has_parent_variable": child["has_notebook_variable"],
        "evidence_kind": "actual runtime metadata; not simulated market observations",
    }


def _paths():
    with TemporaryDirectory(prefix="stockrank-path-lesson-") as temporary:
        root = Path(temporary)
        config = _write_config(root)
        working_directories = [root / "project", root / "elsewhere" / "subdir"]
        working_directories[1].mkdir(parents=True)
        probe = (
            "import json\nfrom pathlib import Path\nfrom stockrank.config import load_config\n"
            "c = load_config(sys.argv[1])\n"
            "print(json.dumps({'config': str(c.source), 'data_dir': str(c.data_dir), "
            "'naive_data': str(Path('../data').resolve())}))\n"
        )
        observations = [_successful_json(_process(probe, config, cwd=directory))
                        for directory in working_directories]
        assert observations[0]["data_dir"] == observations[1]["data_dir"]
        assert observations[0]["naive_data"] != observations[1]["naive_data"]
        relative_attempt = _process(probe, "configs/demo.yaml", cwd=working_directories[1])
        assert relative_attempt.returncode != 0 and "FileNotFoundError" in relative_attempt.stderr
        rows = []
        for directory, result in zip(working_directories, observations):
            rows.append({
                "cwd": directory.relative_to(root).as_posix(),
                "explicit_config": "project/configs/demo.yaml",
                "resolved_storage": Path(result["data_dir"]).relative_to(root).as_posix(),
                "wrong_cwd_relative_storage": Path(result["naive_data"]).relative_to(root).as_posix(),
            })
        return {
            "rows": rows, "absolute_config_same_storage": True,
            "relative_config_from_wrong_cwd": "FileNotFoundError",
            "configuration_file": "project/configs/demo.yaml",
            "yaml_storage_value": "../data", "expected_storage": "project/data",
            "storage_created_by_load_config": config.parent.parent.joinpath("data").exists(),
        }


def _configuration():
    base = _config_document()
    variants = [("valid configuration", base)]
    bad = deepcopy(base)
    bad["data"]["tickers"] = ["SYN", "SYN"]
    variants.append(("duplicate ticker", bad))
    bad = deepcopy(base)
    bad["storage"]["data_path"] = "../other"
    variants.append(("misspelled setting", bad))
    bad = deepcopy(base)
    bad["data"]["end"] = "2025-01-01"
    variants.append(("ordinary acquisition enters holdout", bad))
    bad = deepcopy(base)
    bad["data"]["start"] = "2021-01-01"
    variants.append(("reversed interval", bad))
    rows = []
    with TemporaryDirectory(prefix="stockrank-config-lesson-") as temporary:
        root = Path(temporary)
        for name, document in variants:
            path = _write_config(root, document)
            try:
                config = load_config(path)
            except ValueError as exc:
                rows.append({"case": name, "status": "rejected", "reason": str(exc)})
            else:
                rows.append({"case": name, "status": "accepted", "reason": "configuration only; no acquisition"})
                assert not config.data_dir.exists()
        assert [row["status"] for row in rows] == ["accepted"] + ["rejected"] * 4
    return {"yaml": yaml.safe_dump(base), "rows": rows, "network_requests": 0,
            "meaning": "Validation of a configuration is not a data audit or successful download"}


def _cli():
    commands = [
        (["--help"], 0, "prints interface; no data access"),
        (["plan-validation"], 0, "describes 192 tasks; fits zero models"),
        (["not-a-command"], 2, "argument parser rejects command"),
    ]
    with TemporaryDirectory(prefix="stockrank-cli-lesson-") as temporary:
        commands.append((["verify-data", "--snapshot", str(Path(temporary) / "missing")],
                         1, "missing artifact; a runtime file error"))
        rows = []
        for arguments, expected, meaning in commands:
            result = _process(
                "import runpy\nsys.argv = ['stockrank', *sys.argv[1:]]\n"
                "runpy.run_module('stockrank.cli', run_name='__main__')\n", *arguments,
            )
            assert result.returncode == expected, (arguments, result.stderr)
            if arguments == ["plan-validation"]:
                assert "192" in result.stdout and "no models trained" in result.stdout
            # A temporary location is not useful as a portable command to copy.
            shown = ["<missing-teaching-artifact>" if arg.startswith(temporary) else arg for arg in arguments]
            rows.append({
                "arguments": " ".join(shown), "returncode": result.returncode,
                "stdout_excerpt": "\n".join(result.stdout.strip().splitlines()[:3])[:600],
                "stderr_excerpt": "\n".join(result.stderr.strip().splitlines()[-2:]).replace(temporary, "<temporary>")[:600],
                "meaning": meaning,
            })
    return {"rows": rows, "model_fits": 0,
            "launcher": "same sys.executable, isolated child, runpy module entry; no shell",
            "bare_main_warning": "main.py without arguments runs the two-model synthetic demo; it is not --help"}


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hashes():
    with TemporaryDirectory(prefix="stockrank-hash-lesson-") as temporary:
        root = Path(temporary)
        original = root / "original.csv"
        original.write_bytes(b"ticker,return\nSYN,0.02\n")
        copied = root / "copied.csv"
        copied.write_bytes(original.read_bytes())
        altered = root / "altered.csv"
        altered.write_bytes(b"ticker,return\nSYN,-0.02\n")
        trusted = _digest(original)
        altered_hash = _digest(altered)
        assert _digest(copied) == trusted and altered_hash != trusted
        rows = [
            {"case": "original", "sha256": trusted, "matches_saved_digest": True},
            {"case": "byte-for-byte copy", "sha256": _digest(copied), "matches_saved_digest": True},
            {"case": "return sign changed", "sha256": altered_hash, "matches_saved_digest": False},
        ]
        return {"rows": rows, "original_text": original.read_text(), "altered_text": altered.read_text(),
                "new_self_consistent_manifest_passes": _digest(altered) == altered_hash,
                "new_manifest_matches_original_identity": altered_hash == trusted,
                "artifact_kind": "educational files only; not an authentic research snapshot or signature"}


def simple_return(entry, exit_):
    """Independent arithmetic reference for a tiny unit test, not the research label builder."""
    if not all(math.isfinite(value) and value > 0 for value in (entry, exit_)):
        raise ValueError("Both prices must be finite and strictly positive")
    return exit_ / entry - 1


def _pure_function():
    rows = []
    for entry, exit_, expected in ((100.0, 110.0, .1), (50.0, 55.0, .1), (100.0, 90.0, -.1)):
        actual = simple_return(entry, exit_)
        assert math.isclose(actual, expected, abs_tol=1e-14)
        assert actual == simple_return(entry, exit_)
        rows.append({"entry": entry, "exit": exit_, "expected": expected, "actual": actual, "passed": True})
    try:
        simple_return(0.0, 110.0)
    except ValueError as exc:
        rejected = str(exc)
    else:
        raise AssertionError("Zero entry price was accepted")
    return {"rows": rows, "invalid_input": rejected,
            "scope": "arithmetic, repeatability and units; no calendar, corporate action or file verification",
            "missing_evidence": ["correct entry session", "correct exit session", "compatible price adjustment"]}


def _integration():
    with TemporaryDirectory(prefix="stockrank-integration-lesson-") as temporary:
        root = Path(temporary)
        config = load_config(_write_config(root))
        sessions = trading_schedule(config.start, config.end).index
        close = np.full(len(sessions), 200.0)
        close[sessions >= pd.Timestamp("2020-09-14")] = 220.0
        raw = pd.DataFrame({
            "Open": close, "High": close + 2, "Low": close - 2, "Close": close,
            "Adj Close": close / 2, "Volume": 1000.0, "Dividends": 0.0, "Stock Splits": 0.0,
        }, index=sessions)
        raw.index.name = "session"
        before = raw.copy(deep=True)
        normalized = normalize_history(raw)
        audit = audit_history(normalized, config)
        assert audit["status"] == "checks_passed"
        pd.testing.assert_frame_equal(raw, before)
        windows = weekly_windows("2020-09-04", "2020-09-05")
        labels = opening_returns(normalized["open_adj"], windows)
        entry = windows.iloc[0].entry_session
        exit_ = windows.iloc[0].exit_session
        assert entry == pd.Timestamp("2020-09-08") and exit_ == pd.Timestamp("2020-09-14")
        expected = simple_return(100.0, 110.0)
        assert labels.iloc[0].label == expected
        result_path = root / "teaching_labels.csv"
        labels[["signal_session", "entry_session", "exit_session", "label"]].to_csv(result_path, index=False)
        loaded = pd.read_csv(result_path, converters={"label": float})
        assert loaded.iloc[0].label == expected
        date_columns = ["signal_session", "entry_session", "exit_session"]
        for column in date_columns:
            assert loaded[column].tolist() == labels[column].dt.strftime("%Y-%m-%d").tolist()
        missing = opening_returns(normalized["open_adj"].drop(exit_), windows)
        assert pd.isna(missing.iloc[0].label)
        return {
            "flow": [
                {"stage": "load_config", "evidence": "validated local YAML"},
                {"stage": "normalize_history", "evidence": f"{len(raw)} synthetic daily records; adjustment factor 0.5"},
                {"stage": "audit_history", "evidence": audit["status"]},
                {"stage": "weekly_windows", "evidence": "2020-09-04 close → 09-08 open → 09-14 open"},
                {"stage": "opening_returns", "evidence": "110 / 100 - 1 = 0.10"},
                {"stage": "CSV reload", "evidence": "same dates and numeric return retained"},
            ],
            "prices": [{"session": session.date().isoformat(), "raw_open": float(normalized.loc[session, "open"]),
                        "adjusted_open": float(normalized.loc[session, "open_adj"])} for session in (entry, exit_)],
            "label": float(labels.iloc[0].label), "reloaded_label": float(loaded.iloc[0].label),
            "reloaded_dates": loaded[date_columns].to_dict(orient="records"),
            "missing_exit_label": None, "missing_exit_is_filled": False,
            "audit": audit, "csv": result_path.read_text(), "csv_sha256": _digest(result_path),
            "primitive_boundary": "opening_returns does not supply full panel missingness semantics; stage1 covers weekly_panel",
            "research_snapshot_created": False, "model_fits": 0,
        }


def _randomness():
    seed = 5487
    original = np.random.Generator(np.random.PCG64(seed))
    first = original.normal(size=4)
    checkpoint = deepcopy(original.bit_generator.state)
    continuation = original.normal(size=4)
    reset = np.random.Generator(np.random.PCG64(seed)).normal(size=4)
    restored = np.random.Generator(np.random.PCG64())
    restored.bit_generator.state = checkpoint
    restored_values = restored.normal(size=4)
    different = np.random.Generator(np.random.PCG64(seed + 1)).normal(size=4)
    np.testing.assert_array_equal(first, reset)
    np.testing.assert_array_equal(continuation, restored_values)
    assert not np.array_equal(reset, continuation)
    return {
        "seed": seed, "generator": "PCG64", "checkpoint": checkpoint,
        "rows": [{"draw": i + 1, "first": float(first[i]), "same_seed_restart": float(reset[i]),
                  "continuation": float(continuation[i]), "state_resume": float(restored_values[i]),
                  "other_seed": float(different[i])} for i in range(4)],
        "restart_repeats_beginning": True, "resume_repeats_continuation": True,
        "restart_is_not_resume": True,
        "limit": "exact checks are within this NumPy runtime; seed alone is not cross-environment or scientific replication",
    }


def _float_tolerance():
    a, b = .1 + .2, .3
    first = np.array([1.0, 1.0 + 4e-13])
    second = np.array([1.0 + 8e-13, 1.0])
    close = bool(np.allclose(first, second, atol=1e-12, rtol=0))
    assert a != b and math.isclose(a, b, abs_tol=1e-15)
    assert close and np.argmax(first) != np.argmax(second)
    return {
        "arithmetic": [
            {"expression": "0.1 + 0.2", "value_repr": repr(a)},
            {"expression": "0.3", "value_repr": repr(b)},
            {"expression": "(1e16 - 1e16) + 1", "value_repr": repr((1e16 - 1e16) + 1)},
            {"expression": "1e16 + (-1e16 + 1)", "value_repr": repr(1e16 + (-1e16 + 1))},
        ],
        "rows": [{"stock": ticker, "first_score": float(x), "second_score": float(y)}
                 for ticker, x, y in zip(("SYN-A", "SYN-B"), first, second)],
        "absolute_error": float(np.max(np.abs(first - second))), "atol": 1e-12, "rtol": 0,
        "numeric_allclose": close, "first_top": "SYN-B", "second_top": "SYN-A", "same_top": False,
        "limit": "tolerances must be chosen before observing differences; a numerical pass does not certify ranks or returns",
    }


def _provenance():
    def git(*args):
        result = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True)
        return result.stdout.strip()

    paths = ["pyproject.toml", "uv.lock", "configs/base.yaml", "notebooks/lessons/stage0.py"]
    return {
        "git_commit": git("rev-parse", "HEAD"), "git_branch": git("branch", "--show-current"),
        "worktree_dirty": bool(git("status", "--porcelain")),
        "files": [{"relative_path": name, "sha256": _digest(REPO / name)} for name in paths],
        "layers": [
            {"layer": "source and dependency identity", "evidence": "commit + actual source and lock digests"},
            {"layer": "input and configuration identity", "evidence": "synthetic recipe + YAML + step JSON"},
            {"layer": "runtime and outputs", "evidence": "package versions + process observations + saved tables/figures"},
            {"layer": "artifact completeness", "evidence": "exported manifest and ZIP member hashes"},
        ],
        "limits": ["a branch name can move", "a dirty worktree is not identified by commit alone",
                   "a matching hash does not prove truth or authorization", "same-input replay is not a fresh empirical test"],
        "credentials_recorded": False, "next_stage": "01_data_and_features.ipynb",
    }


def run_step(step: str) -> dict:
    """Run one self-contained lesson; temporary paths are never research inputs."""
    if step not in STEPS:
        raise ValueError(f"Unknown stage0 step {step!r}; expected one of {STEPS}")
    data = globals()["_" + step]()
    result = {"stage": "stage0", "step": step, "synthetic": True,
              "holdout_accessed": False, "model_fits": 0, **data}
    json.dumps(result, allow_nan=False)
    return result
