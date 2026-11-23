"""Short real synthetic updates: runner interruption costs and stable resume header."""

import json
import shutil
import socket
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from stockrank.data import sha256_file
from stockrank.features import FEATURE_GROUPS
from stockrank.posttraining import runner, trainer


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    path.write_text(json.dumps(value, allow_nan=False) + "\n", encoding="utf-8")


def _forbidden(*args, **kwargs):
    raise AssertionError("An offline resume must not download or refit initialization")


@pytest.fixture(scope="module")
def interrupted_run(tmp_path_factory):
    from notebooks.lessons.stage4 import _make_panel
    root = tmp_path_factory.mktemp("posttraining-short-interruption")
    source = root / "panel"
    source.mkdir()
    frame = _make_panel()
    frame.to_csv(source / "panel.csv", index=False, float_format="%.17g", lineterminator="\n")
    _write(source / "manifest.json", {
        "schema_version": 1, "purpose": "development_panel", "synthetic": True,
        "feature_groups": FEATURE_GROUPS,
        "audit": {"status": "checks_passed", "rows": len(frame)},
        "files": {"panel.csv": sha256_file(source / "panel.csv")},
    })
    original_plan, original_gradient = runner.posttraining_plan, trainer.pg_gradient
    calls = 0

    def pg_first_plan(*, teaching=False):
        # Keep all registered identities/budgets; schedule PG first so only one
        # update occurs before interruption rather than running earlier methods.
        plan = original_plan(teaching=teaching)
        plan["curves"].sort(key=lambda row: row["method"] != "E-PG")
        return plan

    def interrupt_second_update(policy, weeks, rng, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            _, spent = original_gradient(policy, weeks[:1], rng, samples=7, baseline="loo")
            error = KeyboardInterrupt("synthetic interruption after seven actual reward evaluations")
            error.reward_calls = spent["reward_calls"]
            raise error
        return original_gradient(policy, weeks, rng, **kwargs)

    with patch("stockrank.data.yf.download", _forbidden), \
            patch.object(socket.socket, "connect", _forbidden), \
            patch.object(socket, "create_connection", _forbidden), \
            patch.object(runner, "posttraining_plan", pg_first_plan):
        with patch.object(trainer, "pg_gradient", interrupt_second_update):
            with pytest.raises(KeyboardInterrupt):
                runner.run_posttraining(source, root / "development", teaching=True)
        output, = (root / "development").iterdir()
        yield SimpleNamespace(root=root, source=source, output=output, original_gradient=original_gradient)


def test_interrupted_curve_costs_are_synchronized_and_resume_without_terminal_manifest(interrupted_run, monkeypatch):
    run = interrupted_run
    records = _read(run.output / "trials.json")
    first = records[0]
    assert len(records) == 144 and first["method"] == "E-PG"
    assert first["status"] == first["training_status"] == "interrupted"
    assert all(row["status"] == "pending" for row in records[1:])
    state = trainer.load_checkpoint(run.output / "curves" / first["trial_id"] / "latest.json")
    assert first["budget"] == state["budget"]
    assert state["step"] == first["budget"]["training_steps"] == 1
    assert first["budget"]["training_reward_calls"] == 64
    assert first["budget"]["actual_reward_calls"] == 71
    assert first["budget"]["retry_overhead"]["reward_calls"] == 7
    manifest = runner.verify_posttraining(run.output)
    assert manifest["status"] == "interrupted"
    assert manifest["resources"]["training"]["training_reward_calls"] == 64
    assert manifest["resources"]["training"]["actual_reward_calls"] == 71
    assert manifest["holdout_accessed"] is False
    assert _read(run.output / "selection.json")["selected"] == {}

    # Simulate a missing terminal inventory after process exit: immutable run.json
    # and curve state, rather than a newly invented winner, authorize exact resume.
    header_hash = sha256_file(run.output / "run.json")
    (run.output / "manifest.json").unlink()
    for name in ("fit_reference", "fit_supervised_control"):
        monkeypatch.setattr(runner, name, _forbidden)
    resumed_calls = 0

    def stop_after_one_resumed_update(policy, weeks, rng, **kwargs):
        nonlocal resumed_calls
        resumed_calls += 1
        if resumed_calls == 2:
            raise KeyboardInterrupt("stop the short test before any full curve completes")
        return run.original_gradient(policy, weeks, rng, **kwargs)

    monkeypatch.setattr(trainer, "pg_gradient", stop_after_one_resumed_update)
    with pytest.raises(KeyboardInterrupt):
        runner.run_posttraining(run.source, run.root / "unused", teaching=True, resume=run.output)
    assert sha256_file(run.output / "run.json") == header_hash
    assert not (run.root / "unused").exists()
    resumed = _read(run.output / "trials.json")[0]
    latest = trainer.load_checkpoint(run.output / "curves" / first["trial_id"] / "latest.json")
    assert latest["resume_count"] == 1 and latest["step"] == 2
    assert resumed["budget"] == latest["budget"]
    assert resumed["budget"]["training_reward_calls"] == 128
    assert resumed["budget"]["actual_reward_calls"] == 135
    assert resumed["budget"]["retry_overhead"]["attempts"] == 2
    final_manifest = runner.verify_posttraining(run.output)
    assert final_manifest["status"] == "interrupted"
    assert final_manifest["resources"]["training"]["training_reward_calls"] == 128
    assert final_manifest["resources"]["training"]["actual_reward_calls"] == 135


def test_resume_rejects_tampered_immutable_header_before_fit(interrupted_run, tmp_path, monkeypatch):
    run = interrupted_run
    copied = tmp_path / "invalid-header"
    shutil.copytree(run.output, copied)
    header = _read(copied / "run.json")
    header["immutable_files"].pop("inputs/source_panel_manifest.json")
    _write(copied / "run.json", header)
    monkeypatch.setattr(runner, "fit_reference", _forbidden)
    monkeypatch.setattr(runner, "run_curve", _forbidden)
    with pytest.raises(ValueError, match="same protocol"):
        runner.run_posttraining(run.source, tmp_path / "unused", teaching=True, resume=copied)


@pytest.mark.parametrize("file", ["reference.json", "supervised.json"])
def test_resume_rejects_later_fold_reference_before_validation(interrupted_run, tmp_path, monkeypatch, file):
    run = interrupted_run
    copied = tmp_path / "cross-fold"
    shutil.copytree(run.output, copied)
    shutil.copyfile(copied / "folds/2023" / file, copied / "folds/2020" / file)
    before = sha256_file(copied / "trials.json")
    for name in ("_node", "fit_reference", "fit_supervised_control", "run_curve"):
        monkeypatch.setattr(runner, name, _forbidden)
    with pytest.raises(ValueError, match="fold|training rows"):
        runner.run_posttraining(run.source, tmp_path / "unused", teaching=True, resume=copied)
    assert sha256_file(copied / "trials.json") == before
