"""Small, traceable workbench summaries of two completed development searches.

All statistical calculations use the production evaluation runner. The report
describes selected development folds; it never grants final-test confirmation,
fits models, resumes training, downloads data or changes an upstream package.
"""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from notebooks.development_validation import _check_binding, _verified_inputs
from stockrank.data import sha256_file, verify_snapshot
from stockrank.evaluation.runner import run_evaluation, verify_evaluation
from stockrank.posttraining.artifacts import write_json
from stockrank.posttraining.ledger import read_ledger


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _counts(records, field="status"):
    return dict(Counter(str(row.get(field, "unknown")) for row in records))


def _input_summary(snapshot, panel, folds, identity):
    source, panel_manifest = _read(snapshot / "manifest.json"), _read(panel / "manifest.json")
    # Full row/time validation already occurred in _verified_inputs. Read only
    # the columns needed for presentation, without fitting another preprocessor.
    rows = pd.read_csv(panel / "panel.csv", usecols=[
        "ticker", "signal_session", "entry_session", "label", "label_available", "eligible"])
    finite = np.isfinite(rows.label.to_numpy(dtype=float))
    years = pd.to_datetime(rows.entry_session).dt.year
    by_year = [{"entry_year": int(year), "rows": int(mask.sum()),
                "finite_labels": int(finite[mask].sum()),
                "available_labels": int(rows.loc[mask, "label_available"].sum())}
               for year in sorted(years.unique()) for mask in [years.eq(year).to_numpy()]]
    fold_rows = []
    for number in range(1, 5):
        metadata = _read(folds / f"V{number}/split.json")
        fold_rows.append({"fold": f"V{number}", **{key: metadata.get(key) for key in (
            "validation_year", "train_start", "validation_start", "validation_end",
            "train_rows", "validation_rows", "validation_label_available_rows",
            "validation_missing_label_rows", "excluded_rows", "exclusion_counts")}})
    return {
        "origin": "market", "integrity_status": "verified_original_inputs",
        "provider": source.get("provider"), "snapshot_run_id": source.get("run_id"),
        "request": source.get("request"), "calendar": source.get("calendar"),
        "stock_count": len(source["tickers"]), "tickers": sorted(source["tickers"]),
        "universe_sha256": panel_manifest.get("universe_sha256"), "sha256": identity,
        "panel": {"rows": len(rows), "observed_stocks": int(rows.ticker.nunique()),
                  "first_signal": rows.signal_session.min(), "last_signal": rows.signal_session.max(),
                  "finite_labels": int(finite.sum()), "nonfinite_labels": int((~finite).sum()),
                  "available_labels": int(rows.label_available.sum()),
                  "signal_eligible_rows": int(rows.eligible.sum()), "by_entry_year": by_year},
        "folds": fold_rows,
    }


def _evaluation(family, source, output, cache):
    digest = sha256_file(source / "manifest.json")
    record = cache.get(family)
    if record and record.get("source_manifest_sha256") == digest:
        root = (output / record["relative_path"]).resolve()
        if not root.is_relative_to(output):
            raise ValueError("Cached evaluation path must remain inside its output directory")
        # Replay the cached report once, and independently check the supplied
        # live source bytes: an unchanged manifest cannot hide mutated payloads.
        verify_snapshot(source)
        metadata = verify_evaluation(family, root)
        disposition = "reused"
    else:
        root = run_evaluation(family, "validation", source, output / family)
        metadata = _read(root / "manifest.json")
        disposition = "created"
    if (metadata.get("source_manifest_sha256") != digest
            or metadata.get("family") != family or metadata.get("source_kind") != "validation"
            or metadata.get("origin") != "market" or metadata.get("status") != "completed"
            or metadata.get("purpose") != "development_validation"
            or metadata.get("holdout_accessed") is not False):
        raise ValueError("Evaluation does not describe this verified market development source")
    cache[family] = {"source_manifest_sha256": digest,
                     "relative_path": root.relative_to(output).as_posix()}
    # Persist each completed family immediately, so a later family failure does
    # not cause the earlier complete calculation to run again on retry.
    write_json(output / "evaluation_index.json", cache)
    return root, {"status": "completed", "disposition": disposition, "path": str(root),
                  "source_manifest_sha256": digest, "manifest_sha256": sha256_file(root / "manifest.json")}


def _run_summary(family, root):
    manifest = _read(root / "manifest.json")
    trials = _read(root / "trials.json")
    result = {"status": manifest["status"], "manifest_sha256": sha256_file(root / "manifest.json"),
              "actual_trials": len(trials), "trial_status_counts": _counts(trials),
              "holdout_accessed": manifest.get("holdout_accessed"),
              "final_models_fitted": manifest.get("final_models_fitted"),
              "elapsed_seconds": manifest.get("elapsed_seconds")}
    if family == "mainline":
        result.update(planned_fits=manifest.get("planned_fits"), models_fitted=manifest.get("models_fitted"))
        return result
    plan = _read(root / "plan.json")
    ablations = _read(root / "ablations.json")
    failures = _read(root / "failures.json")
    nodes = [node for trial in trials for node in trial.get("nodes", [])]
    result.update(mode=manifest.get("mode"), planned_curves=plan.get("curve_count"),
                  actual_nodes=len(nodes), node_status_counts=_counts(nodes),
                  actual_ablations=len(ablations), ablation_status_counts=_counts(ablations),
                  recorded_failures=len(failures), failure_ids=sorted(failures),
                  resources=manifest.get("resources"), runtime=manifest.get("runtime"))
    result["attempt_history"] = {"status": "unknown", "reason": "no_retained_cost_ledger"}
    if (root / "cost_ledger.json").is_file():
        ledger = read_ledger(root)
        attempts = [event for event in ledger["events"]
                    if event["kind"] == "retry" and event["identity"] == "development_runner_attempt"]
        result["attempt_history"] = {
            "status": "recorded", "attempts": len(attempts) if attempts else None,
            "recorded_interrupted_attempts": sum(event["details"].get("outcome") == "interrupted"
                                                  for event in attempts) if attempts else None,
            "open_attempts": sum(event["status"] == "running" for event in attempts) if attempts else None,
            "ledger_unknown_events": ledger["unknown_events"],
            "ledger_all_calls_known": ledger["all_calls_known"],
            "note": "尝试账本不能证明每次重复调用都执行了恢复；训练未知成本另见 resources。",
        }
    return result


def _comparison_rows(family, summary, intervals):
    wanted = ("L3-R3",) if family == "mainline" else ("H1", "H2")
    comparisons = {row["comparison"]: row for row in summary["primary_comparisons"]}
    specifications = {row["specification"]: row for row in summary["specifications"]}
    rows, by_year = [], []
    for name in wanted:
        item = comparisons[name]
        interval = intervals["comparisons"][name][str(item["primary_block_length"])]
        rows.append({
            "comparison": name, "family": family, "method": item["method"], "reference": item["reference"],
            "point_estimate": item.get("point_estimate"),
            "method_mean_rank_ic": specifications[item["method"]].get("mean_rank_ic"),
            "reference_mean_rank_ic": specifications[item["reference"]].get("mean_rank_ic"),
            "interval_status": interval.get("status", "unknown"), "interval_reason": interval.get("reason"),
            "lower": interval.get("lower"), "upper": interval.get("upper"),
            "confidence": interval.get("confidence"), "block_length": interval.get("block_length"),
            "repetitions": interval.get("repetitions"),
            "paired_weeks": item.get("paired_weeks"), "expected_weeks": item.get("expected_weeks"),
            "excluded_fraction": item.get("excluded_fraction"), "coverage_status": item.get("coverage_status"),
            "excluded_by_shared_primary_support": item.get("excluded_by_shared_primary_support"),
            "confirmation_status": item.get("confirmation_status", "unknown"),
            "improvement_claim_authorized": item.get("improvement_claim_authorized", False),
        })
        by_year.extend({"comparison": name, **row} for row in item["by_entry_year"])
    return rows, by_year


def _book_rows(period, ridge_ic, lightgbm_ic):
    """Published IC values in MLFT 3e Tables 11.5/12.3, at the printed precision."""
    return [
        {"案例": f"{period}：50 只美股，周度开盘到开盘", "Ridge 平均 IC": ridge_ic,
         "LightGBM 平均 IC": lightgbm_ic},
        {"案例": "MLFT 表 12.3：美股，1 日收盘到收盘", "Ridge 平均 IC": 0.016, "LightGBM 平均 IC": 0.032},
        {"案例": "MLFT 表 12.3：ETF，21 日收盘到收盘", "Ridge 平均 IC": 0.054, "LightGBM 平均 IC": 0.037},
    ]


def report_book_comparison(development_summary, test_dir, output_dir):
    """Add an external comparison after native holdout/report verification."""
    development_summary, test_dir, output = map(Path, (development_summary, test_dir, output_dir))
    source = test_dir / "mainline/evaluation/summary.json"
    test = _read(source)
    manifest = _read(test_dir / "manifest.json")
    if (test.get("purpose") != "final_test" or test.get("family") != "mainline"
            or manifest.get("status") != "completed" or manifest.get("artifact_type") != "controlled_test"
            or manifest.get("origin") not in {"market", "synthetic"}
            or manifest.get("files", {}).get("mainline/evaluation/summary.json") != sha256_file(source)):
        raise ValueError("正式评价摘要与已核验测试包不匹配。")
    specs = {row["specification"]: row for row in test["specifications"]}
    origin = manifest["origin"]
    rows = _book_rows(f"2024–2025 留出评价（{origin}）", specs["R3"]["mean_rank_ic"], specs["L3"]["mean_rank_ic"])
    rows.insert(0, _read(development_summary)["book_comparison"][0])
    sources = {"development_summary_sha256": sha256_file(development_summary),
               "test_manifest_sha256": sha256_file(test_dir / "manifest.json"),
               "holdout_summary_sha256": sha256_file(source)}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "mlft_comparison.json", {"rows": rows, **sources, "test_origin": origin})
    text = ["# 运行结果与 MLFT 第三版", "", "| 案例 | Ridge 平均 IC | LightGBM 平均 IC |",
            "| --- | ---: | ---: |"]
    for row in rows:
        values = (row[key] for key in ("案例", "Ridge 平均 IC", "LightGBM 平均 IC"))
        text.append("| " + " | ".join("未定义" if item is None else str(item) for item in values) + " |")
    text.extend(["", "书中数值见表 11.5、12.3。两个原书案例的股票池、预测期限、执行日和验证窗与本项目不同。"
                 "逐周比较和置信区间见本次正式评价。表中开发与留出成绩分别保留各自样本。",
                 "", "输入哈希见同目录 mlft_comparison.json。"])
    (output / "mlft_comparison.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    return rows


def _markdown(summary):
    def value(item):
        return "未知／不可计算" if item is None else str(item)
    lines = ["# 开发验证评价摘要", "", summary["interpretation"], "",
             f"来源：{summary['inputs']['origin']}；股票：{summary['inputs']['stock_count']}；"
             f"面板行数：{summary['inputs']['panel']['rows']}。", "",
             "| 比较 | 配对 IC 差 | 区间状态 | 下界 | 上界 | 有效周／应有周 | 覆盖状态 |",
             "|---|---:|---|---:|---:|---|---|"]
    for row in summary["comparisons"]:
        lines.append("| " + " | ".join(value(item) for item in (
            row["comparison"], row["point_estimate"], row["interval_status"], row["lower"], row["upper"],
            f"{row['paired_weeks']}/{row['expected_weeks']}", row["coverage_status"])) + " |")
    lines.extend(["", "## 与 MLFT 第三版对照", "",
                  "| 案例（开发验证） | Ridge 平均 IC | LightGBM 平均 IC |",
                  "| --- | ---: | ---: |"])
    for row in summary["book_comparison"]:
        lines.append(f"| {row['案例']} | {value(row['Ridge 平均 IC'])} | {value(row['LightGBM 平均 IC'])} |")
    lines.extend(["", "原书表 11.5 与表 12.3。书中美股与 ETF 的收益期限、股票池和验证窗均不同。"
                      "原书数值按其出版精度列示。比较的是各案例内的模型差异。", "",
                  "完整来源哈希、按年差异、方法统计及运行账本摘要见同目录 summary.json。", ""])
    return "\n".join(lines)


def evaluate_development(mainline, posttraining, snapshot, panel, folds, output_dir) -> dict:
    """Evaluate two complete, exactly bound market development packages offline."""
    mainline, posttraining, snapshot, panel, folds, output = (
        Path(value).expanduser().resolve()
        for value in (mainline, posttraining, snapshot, panel, folds, output_dir))
    if any(output.is_relative_to(source) for source in (mainline, posttraining, snapshot, panel, folds)):
        raise ValueError("Evaluation summaries must be outside immutable input packages")
    identity = _verified_inputs(snapshot, panel, folds)
    sources = {"mainline": mainline, "posttraining": posttraining}
    for family, source in sources.items():
        _check_binding(family, source, identity)
    inputs = _input_summary(snapshot, panel, folds, identity)
    index = output / "evaluation_index.json"
    cache = _read(index) if index.is_file() else {}
    result = {"schema_version": 1, "purpose": "development_validation_summary",
              "holdout_accessed": False, "models_fitted": False, "inputs": inputs,
              "runs": {}, "evaluations": {}, "comparisons": [], "by_entry_year": [],
              "specifications": {}, "seed_dispersion": None,
              "interpretation": "这是选择模型时已经使用的开发验证期；区间和低 IC 排查均为描述性证据，"
                                "不构成独立测试或提升结论。方法均值使用各自有效周，配对差只用共同有效周。"}
    for family, source in sources.items():
        report, result["evaluations"][family] = _evaluation(family, source, output, cache)
        summary = _read(report / "summary.json")
        rows, by_year = _comparison_rows(family, summary, _read(report / "bootstrap_results.json"))
        result["comparisons"].extend(rows)
        result["by_entry_year"].extend(by_year)
        result["specifications"][family] = summary["specifications"]
        result["runs"][family] = _run_summary(family, source)
        if family == "posttraining":
            result["seed_dispersion"] = _read(report / "seed_breakdown.json").get("dispersion")
    # This small companion is portable for inspection; official immutable
    # evaluation packages retain the evidence needed for full statistical replay.
    main = next(row for row in result["comparisons"] if row["comparison"] == "L3-R3")
    result["book_comparison"] = _book_rows("本次开发验证", main["reference_mean_rank_ic"], main["method_mean_rank_ic"])
    write_json(output / "summary.json", result)
    (output / "summary.md").write_text(_markdown(result), encoding="utf-8")
    return result
