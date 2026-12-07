"""Workbench reporting contracts, with no training or market-data requests."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from notebooks import workbench_evaluation as workbench
from stockrank.data import sha256_file, verify_snapshot
from stockrank.evaluation.statistics import MAIN_SPECIFICATIONS, analyze
from stockrank.posttraining.artifacts import write_json
from stockrank.posttraining.ledger import begin_event, end_event
from stockrank.posttraining.protocol import CONTROLS, METHODS


def seal(root, **metadata):
    write_json(root / "manifest.json", {"schema_version": 1, **metadata,
        "files": {p.relative_to(root).as_posix(): sha256_file(p)
                  for p in root.rglob("*") if p.is_file() and p.name != "manifest.json"}})


def statistic_example(family):
    """Use genuine statistics on fixed synthetic scores; no fitted source claim."""
    dates = pd.date_range("2020-01-03", periods=16, freq="W-FRI")
    rows = pd.DataFrame([{"row_id": f"{week}-{stock}", "signal_session": date,
                          "eligible": True, "ranking_eligible": True, "label": stock / 100.}
                         for week, date in enumerate(dates) for stock in range(40)])
    roster = ([(name, None) for name in MAIN_SPECIFICATIONS] if family == "mainline" else
              [(name, None) for name in CONTROLS] + [(name, seed) for name in METHODS for seed in (11, 29, 47)])
    predictions = []
    for name, seed in roster:
        part = pd.DataFrame({"row_id": rows.row_id, "specification": name, "seed": seed,
                             "score_norm": rows.label, "y_pred_return": rows.label,
                             "eligible": True, "status": "ok"})
        if name == "B0":
            part[["score_norm", "y_pred_return"]] = 0.
        elif name == "B1":
            part["y_pred_return"] = np.nan
        elif name in {"L3", "E-PG", "E-SPSA"}:
            part["score_norm"] = -part["score_norm"]
        predictions.append(part)
    calendar = pd.DataFrame({"signal_session": dates, "entry_year": 2020})
    return analyze(family, rows, pd.concat(predictions), calendar, "development_validation")


@pytest.fixture(scope="module")
def statistics():
    return {family: statistic_example(family) for family in ("mainline", "posttraining")}


@pytest.fixture
def context(tmp_path, monkeypatch, statistics):
    """Only orchestration is mocked; raw statistics and hash checks are real."""
    snapshot, panel, folds, mainline, posttraining, output = [tmp_path / name for name in (
        "snapshot", "panel", "folds", "mainline", "posttraining", "evaluation")]
    for root in (snapshot, panel, folds, mainline, posttraining):
        root.mkdir()
    write_json(snapshot / "manifest.json", {
        "provider": "offline source fixture", "run_id": "same-test-source", "calendar": "XNYS",
        "request": {"start": "2015-01-01", "end": "2024-01-01"},
        "tickers": {f"TEST{i}": {} for i in range(50)}})
    pd.DataFrame({"ticker": ["TEST0", "TEST1"], "signal_session": ["2020-01-03"] * 2,
                  "entry_session": ["2020-01-06"] * 2, "label": [.01, np.nan],
                  "label_available": [True, False], "eligible": [True, True]}).to_csv(panel / "panel.csv", index=False)
    write_json(panel / "manifest.json", {"universe_sha256": "test-universe",
        "source_manifest_sha256": sha256_file(snapshot / "manifest.json")})
    write_json(folds / "manifest.json", {"test": "original-fold-identity"})
    for number in range(1, 5):
        write_json(folds / f"V{number}/split.json", {
            "validation_year": 2019 + number, "train_rows": 50 * number, "validation_rows": 50,
            "validation_label_available_rows": 49, "validation_missing_label_rows": 1})
    identity = {"snapshot": sha256_file(snapshot / "manifest.json"),
                "panel": sha256_file(panel / "manifest.json"), "panel_csv": sha256_file(panel / "panel.csv"),
                "folds": sha256_file(folds / "manifest.json")}
    monkeypatch.setattr(workbench, "_verified_inputs", lambda *args: identity)
    for family, root in (("mainline", mainline), ("posttraining", posttraining)):
        retained = root / "inputs" / ("folds" if family == "mainline" else "")
        retained.mkdir(parents=True)
        shutil.copyfile(panel / "manifest.json", retained / "source_panel_manifest.json")
        shutil.copyfile(panel / "panel.csv", retained / "panel.csv")
        if family == "mainline":
            shutil.copyfile(folds / "manifest.json", retained / "manifest.json")
        trials = [{"status": "completed", "nodes": [{"status": "valid"}]}]
        write_json(root / "trials.json", trials)
    write_json(posttraining / "plan.json", {"curve_count": 144})
    write_json(posttraining / "ablations.json", [{"status": "invalid_evaluation"}])
    write_json(posttraining / "failures.json", {})
    first = begin_event(posttraining, "retry", "development_runner_attempt")
    end_event(posttraining, first, 0, {"outcome": "interrupted"})
    second = begin_event(posttraining, "retry", "development_runner_attempt")
    end_event(posttraining, second, 0, {"outcome": "reported"})
    for root in (mainline, posttraining):
        seal(root, status="completed", holdout_accessed=False, final_models_fitted=False,
             planned_fits=192, models_fitted=1, mode="research")
    calls = []

    def evaluate(family, kind, source, destination):
        calls.append(("run", family))
        assert kind == "validation"
        verify_snapshot(source)
        root = destination / f"report-{len(calls)}"
        root.mkdir(parents=True)
        results = statistics[family]
        write_json(root / "summary.json", results["summary"])
        write_json(root / "bootstrap_results.json", results["bootstrap_results"])
        if family == "posttraining":
            write_json(root / "seed_breakdown.json", results["seed_breakdown"])
        seal(root, source_manifest_sha256=sha256_file(source / "manifest.json"), family=family,
             source_kind="validation", origin="market", status="completed",
             purpose="development_validation", holdout_accessed=False)
        return root

    def replay(family, root):
        calls.append(("verify", family))
        return verify_snapshot(root)

    monkeypatch.setattr(workbench, "run_evaluation", evaluate)
    monkeypatch.setattr(workbench, "verify_evaluation", replay)
    return SimpleNamespace(paths=(mainline, posttraining, snapshot, panel, folds, output),
                           calls=calls, identity=identity)


def test_two_formal_entries_return_exact_three_comparisons_and_small_files(context, statistics):
    result = workbench.evaluate_development(*context.paths)
    assert context.calls == [("run", "mainline"), ("run", "posttraining")]
    assert [row["comparison"] for row in result["comparisons"]] == ["L3-R3", "H1", "H2"]
    assert all(row["point_estimate"] == pytest.approx(-2.) for row in result["comparisons"])
    assert [row["block_length"] for row in result["comparisons"]] == [4, 8, 8]
    assert [row["repetitions"] for row in result["comparisons"]] == [2000, 5000, 5000]
    assert all(row["improvement_claim_authorized"] is False for row in result["comparisons"])
    assert result["inputs"]["panel"]["finite_labels"] == 1
    assert result["inputs"]["panel"]["nonfinite_labels"] == 1
    assert len(result["inputs"]["folds"]) == 4
    assert result["runs"]["mainline"]["actual_trials"] == 1  # Never invent 192 successful fits.
    history = result["runs"]["posttraining"]["attempt_history"]
    assert history["attempts"] == 2 and history["recorded_interrupted_attempts"] == 1
    assert result["runs"]["posttraining"]["resources"] is None
    output = context.paths[-1]
    assert json.loads((output / "summary.json").read_text()) == result
    assert "不构成独立测试" in (output / "summary.md").read_text()
    json.dumps(result, allow_nan=False)


def test_same_inputs_reuse_and_verify_without_new_evaluation(context):
    before = {p: p.read_bytes() for root in context.paths[:-1] for p in root.rglob("*") if p.is_file()}
    first = workbench.evaluate_development(*context.paths)
    second = workbench.evaluate_development(*context.paths)
    assert context.calls == [("run", "mainline"), ("run", "posttraining"),
                             ("verify", "mainline"), ("verify", "posttraining")]
    assert second["comparisons"] == first["comparisons"]
    assert all(row["disposition"] == "reused" for row in second["evaluations"].values())
    assert all(path.read_bytes() == content for path, content in before.items())


def test_cached_report_tampering_is_not_silently_recomputed(context):
    result = workbench.evaluate_development(*context.paths)
    report = Path(result["evaluations"]["mainline"]["path"])
    (report / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        workbench.evaluate_development(*context.paths)
    assert context.calls.count(("run", "mainline")) == 1


def test_live_source_tampering_is_not_hidden_by_good_cached_report(context):
    workbench.evaluate_development(*context.paths)
    (context.paths[0] / "trials.json").write_text("[]")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        workbench.evaluate_development(*context.paths)


def test_different_source_manifest_recomputes_only_that_family(context):
    workbench.evaluate_development(*context.paths)
    root = context.paths[0]
    manifest = json.loads((root / "manifest.json").read_text())
    write_json(root / "manifest.json", {**manifest, "new_run": "same exact original inputs"})
    workbench.evaluate_development(*context.paths)
    assert context.calls.count(("run", "mainline")) == 2
    assert context.calls.count(("run", "posttraining")) == 1
    assert context.calls[-1] == ("verify", "posttraining")


def test_failure_in_second_family_retains_first_cache(context, monkeypatch):
    original = workbench.run_evaluation

    def fail_second(family, *args):
        if family == "posttraining":
            raise ValueError("source is incomplete")
        return original(family, *args)

    monkeypatch.setattr(workbench, "run_evaluation", fail_second)
    with pytest.raises(ValueError, match="incomplete"):
        workbench.evaluate_development(*context.paths)
    monkeypatch.setattr(workbench, "run_evaluation", original)
    workbench.evaluate_development(*context.paths)
    assert context.calls.count(("run", "mainline")) == 1


def test_mismatched_original_panel_is_rejected_before_evaluation(context):
    (context.paths[1] / "inputs/source_panel_manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="原始输入 SHA-256"):
        workbench.evaluate_development(*context.paths)
    assert context.calls == []


def test_missing_ledger_reports_unknown_not_zero(context):
    root = context.paths[1]
    (root / "cost_ledger.json").unlink()
    seal(root, status="completed", holdout_accessed=False, mode="research")
    result = workbench.evaluate_development(*context.paths)
    assert result["runs"]["posttraining"]["attempt_history"] == {
        "status": "unknown", "reason": "no_retained_cost_ledger"}


def test_refused_interval_keeps_missing_bounds_and_real_reason(statistics):
    result = deepcopy(statistics["posttraining"])
    interval = result["bootstrap_results"]["comparisons"]["H1"]["8"]
    interval.update(status="insufficient_contiguous_weeks", lower=None, upper=None,
                    reason="A segment is shorter than the fixed block length")
    rows, years = workbench._comparison_rows("posttraining", result["summary"], result["bootstrap_results"])
    assert rows[0]["point_estimate"] == pytest.approx(-2.)
    assert rows[0]["lower"] is None and rows[0]["upper"] is None
    assert rows[0]["interval_status"] == "insufficient_contiguous_weeks"
    assert "segment" in rows[0]["interval_reason"]
    assert years[0]["entry_year"] == 2020


def test_summary_cannot_be_written_into_upstream_package(context):
    with pytest.raises(ValueError, match="outside immutable"):
        workbench.evaluate_development(*context.paths[:-1], output_dir=context.paths[0] / "summary")


def test_book_comparison_orders_columns_and_rejects_modified_holdout_summary(tmp_path):
    dev = tmp_path / "development.json"
    write_json(dev, {"book_comparison": workbench._book_rows("开发", .011, .023)})
    tested = tmp_path / "test"
    summary = tested / "mainline/evaluation/summary.json"
    write_json(summary, {"purpose": "final_test", "family": "mainline", "specifications": [
        {"specification": "L3", "mean_rank_ic": None}, {"specification": "R3", "mean_rank_ic": .013}]})
    seal(tested, artifact_type="controlled_test", status="completed", origin="synthetic")
    out = tmp_path / "report"
    rows = workbench.report_book_comparison(dev, tested, out)
    assert [r["LightGBM 平均 IC"] for r in rows] == [.023, None, .032, .037]
    md = (out / "mlft_comparison.md").read_text(encoding="utf-8")
    assert "| 开发：50 只美股，周度开盘到开盘 | 0.011 | 0.023 |" in md
    assert "| 2024–2025 留出评价（synthetic）：50 只美股，周度开盘到开盘 | 0.013 | 未定义 |" in md
    summary.write_text(summary.read_text() + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="不匹配"):
        workbench.report_book_comparison(dev, tested, out)
