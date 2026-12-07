"""Offline orchestration tests; production portfolio arithmetic has its own suite."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from notebooks import workbench_backtest as workbench
from stockrank.data import sha256_file, verify_snapshot
from stockrank.posttraining.artifacts import write_json


def _seal(root, **metadata):
    write_json(root / "manifest.json", {"schema_version": 1, **metadata, "files": {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in root.rglob("*") if path.is_file() and path.name != "manifest.json"}})


@pytest.fixture
def context(tmp_path, monkeypatch):
    main, extension, snapshot, output = [tmp_path / name
        for name in ("mainline", "posttraining", "snapshot", "backtests")]
    snapshot.mkdir()
    (snapshot / "prices.csv").write_text("synthetic fixture, no market request\n")
    _seal(snapshot)
    for root, prefix in ((main, "inputs/folds"), (extension, "inputs")):
        retained = root / prefix
        retained.mkdir(parents=True)
        write_json(retained / "source_panel_manifest.json", {
            "source_manifest_sha256": sha256_file(snapshot / "manifest.json")})
        (retained / "panel.csv").write_text("same original fixture panel\n")
        _seal(root, status="completed")
    calls, origin = [], {"value": "synthetic"}

    def preflight(family, kind, source, prices):
        assert kind == "validation" and prices == snapshot
        header = json.loads((source / "manifest.json").read_text())
        return header, {}, {}, sha256_file(snapshot / "manifest.json"), origin["value"]

    def run(family, kind, source, prices, parent):
        calls.append(("run", family))
        assert kind == "validation" and prices == snapshot
        verify_snapshot(source)
        verify_snapshot(prices)
        root = parent / "native-package"
        root.mkdir(parents=True)
        write_json(root / "summary.json", {"accounts": [{"status": "completed", "reason": None}]})
        _seal(root, artifact_type="backtest", family=family, source_kind=kind,
              purpose="development_validation", origin=origin["value"], status="completed",
              holdout_accessed=False, models_fitted=False, account_count=1, cost_bps=[0, 10, 25],
              source_manifest_sha256=sha256_file(source / "manifest.json"),
              snapshot_manifest_sha256=sha256_file(prices / "manifest.json"),
              calendar_and_prices={"coverage_scope": "synthetic_declared_window"})
        return root

    def verify(family, root):
        calls.append(("verify", family))
        return verify_snapshot(root)

    monkeypatch.setattr(workbench, "preflight_binding", preflight)
    monkeypatch.setattr(workbench, "run_backtest", run)
    monkeypatch.setattr(workbench, "verify_backtest", verify)
    return SimpleNamespace(paths=(main, extension, snapshot, output), calls=calls,
                           origin=origin, run=run)


def test_native_validation_routes_and_small_index_and_summary(context):
    result = workbench.run_development_backtests(*context.paths)
    assert context.calls == [("run", "mainline"), ("run", "posttraining")]
    assert result["origin"] == "synthetic"
    assert result["holdout_accessed"] is False and result["models_fitted"] is False
    assert result["status"] == "completed"
    assert all(row["cost_bps"] == [0, 10, 25] for row in result["backtests"].values())
    output = context.paths[-1]
    assert json.loads((output / "summary.json").read_text()) == result
    assert set(json.loads((output / "index.json").read_text())["backtests"]) == {"mainline", "posttraining"}
    assert "不是独立测试" in (output / "summary.md").read_text()
    json.dumps(result, allow_nan=False)


def test_same_inputs_verify_existing_packages_without_new_ledger(context):
    before = {p: p.read_bytes() for root in context.paths[:-1] for p in root.rglob("*") if p.is_file()}
    first = workbench.run_development_backtests(*context.paths)
    second = workbench.run_development_backtests(*context.paths)
    assert context.calls == [("run", "mainline"), ("run", "posttraining"),
                             ("verify", "mainline"), ("verify", "posttraining")]
    assert all(second["backtests"][family]["path"] == row["path"]
               for family, row in first["backtests"].items())
    assert all(row["disposition"] == "reused" for row in second["backtests"].values())
    assert all(path.read_bytes() == content for path, content in before.items())


def test_second_family_failure_retains_first_and_retries_only_missing(context, monkeypatch):
    def fail_extension(family, *args):
        if family == "posttraining":
            raise RuntimeError("interrupted before publication")
        return context.run(family, *args)

    monkeypatch.setattr(workbench, "run_backtest", fail_extension)
    with pytest.raises(RuntimeError, match="interrupted"):
        workbench.run_development_backtests(*context.paths)
    monkeypatch.setattr(workbench, "run_backtest", context.run)
    workbench.run_development_backtests(*context.paths)
    assert context.calls == [("run", "mainline"), ("verify", "mainline"), ("run", "posttraining")]


def test_recover_publication_before_index_without_republishing(context, monkeypatch):
    def lose_index(path, value):
        if Path(path).name == "index.json" and value.get("backtests"):
            raise RuntimeError("lost process before index")
        write_json(path, value)

    monkeypatch.setattr(workbench, "write_json", lose_index)
    with pytest.raises(RuntimeError, match="lost process"):
        workbench.run_development_backtests(*context.paths)
    monkeypatch.setattr(workbench, "write_json", write_json)
    workbench.run_development_backtests(*context.paths)
    assert context.calls == [("run", "mainline"), ("verify", "mainline"), ("run", "posttraining")]


@pytest.mark.parametrize("published", [False, True])
def test_hard_interruption_build_is_retained_without_blocking_retry(context, published):
    if published:
        workbench.run_development_backtests(*context.paths)
    build = context.paths[-1] / "mainline/.backtest-interrupted/run"
    build.mkdir(parents=True)
    evidence = build / "partial-ledger.csv"
    evidence.write_text("unfinished accounting evidence\n")
    result = workbench.run_development_backtests(*context.paths)
    assert result["backtests"]["mainline"]["disposition"] == ("reused" if published else "created")
    assert result["backtests"]["mainline"]["retained_unpublished_builds"] == [".backtest-interrupted"]
    assert evidence.read_text() == "unfinished accounting evidence\n"
    assert sum(kind == "run" for kind, _ in context.calls) == 2


@pytest.mark.parametrize("target", ["source", "snapshot", "report", "manifest"])
def test_tampering_is_refused_without_recalculating(context, target):
    result = workbench.run_development_backtests(*context.paths)
    report = Path(result["backtests"]["mainline"]["path"])
    paths = {"source": context.paths[0] / "inputs/folds/panel.csv",
             "snapshot": context.paths[2] / "prices.csv", "report": report / "summary.json",
             "manifest": report / "manifest.json"}
    paths[target].write_text("{}")
    with pytest.raises(ValueError):
        workbench.run_development_backtests(*context.paths)
    assert sum(kind == "run" for kind, _ in context.calls) == 2


def test_same_output_rejects_a_different_source_generation(context):
    workbench.run_development_backtests(*context.paths)
    main = context.paths[0]
    _seal(main, status="completed", new_generation=True)
    with pytest.raises(ValueError, match="different inputs"):
        workbench.run_development_backtests(*context.paths)
    assert len(context.calls) == 2


def test_unknown_origin_and_unmatched_panels_fail_before_outputs(context):
    context.origin["value"] = "unknown"
    with pytest.raises(ValueError, match="known data origin"):
        workbench.run_development_backtests(*context.paths)
    context.origin["value"] = "synthetic"
    (context.paths[1] / "inputs/panel.csv").write_text("different panel\n")
    with pytest.raises(ValueError, match="same original panel"):
        workbench.run_development_backtests(*context.paths)
    assert not context.paths[-1].exists() and not context.calls


@pytest.mark.parametrize("position", range(4))
def test_empty_paths_are_not_implicitly_current_directory(context, position):
    args = list(context.paths)
    args[position] = " "
    with pytest.raises(ValueError, match="nonempty"):
        workbench.run_development_backtests(*args)
    assert not context.calls


def test_output_cannot_overlap_inputs(context):
    with pytest.raises(ValueError, match="overlap"):
        workbench.run_development_backtests(*context.paths[:-1], context.paths[0] / "result")


def test_invalid_accounts_remain_visible_and_do_not_trigger_retry(context, monkeypatch):
    def invalid_run(*args):
        root = context.run(*args)
        manifest = json.loads((root / "manifest.json").read_text())
        write_json(root / "summary.json", {"accounts": [{"status": "invalid", "reason": "missing_held_close"}]})
        metadata = deepcopy(manifest)
        metadata.pop("files")
        metadata["status"] = "completed_with_invalid_accounts"
        _seal(root, **metadata)
        return root

    monkeypatch.setattr(workbench, "run_backtest", invalid_run)
    result = workbench.run_development_backtests(*context.paths)
    assert result["status"] == "completed_with_invalid_accounts"
    assert result["backtests"]["mainline"]["invalid_reason_counts"] == {"missing_held_close": 1}
    workbench.run_development_backtests(*context.paths)
    assert sum(kind == "run" for kind, _ in context.calls) == 2
