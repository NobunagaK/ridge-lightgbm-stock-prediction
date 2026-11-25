"""Report presentation tests use declared manual inputs, not fake research results.

The full production source-chain integration is covered in test_stage7_workflow;
these tests isolate deterministic presentation, registered cases and replay.
"""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from stockrank.posttraining.artifacts import clean, write_csv, write_json
from stockrank.reproduction import report
from stockrank.reproduction.bundle import publish, verify_bundle


def _mechanism_tables():
    dates = ["2024-01-05", "2024-01-12", "2024-01-19", "2024-01-26"]
    panel = pd.DataFrame([{"row_id": f"{date}:{ticker}", "ticker": ticker, "signal_session": date,
                           "entry_session": str(pd.Timestamp(date).date() + pd.Timedelta(days=3)),
                           "exit_session": str(pd.Timestamp(date).date() + pd.Timedelta(days=10)),
                           "eligible": True, "label": (i + 1) / 100, "label_available": True,
                           "label_reason": "available"}
                          for date in dates for i, ticker in enumerate("ABCD")])
    main = pd.DataFrame([{"row_id": row.row_id, "specification": spec, "seed": np.nan,
                          "score_norm": row.label if spec != "L3" or row.signal_session >= dates[2] else -row.label,
                          "y_pred_return": row.label, "eligible": True, "status": "predicted"}
                         for row in panel.itertuples() for spec in ("R3", "L3")])
    extension = pd.DataFrame([{"row_id": row.row_id, "specification": spec, "seed": seed,
                               "score_norm": row.label * (1 if spec == "C-SUP" else -1),
                               "y_pred_return": row.label * (1 if spec == "C-SUP" else 5),
                               "eligible": True, "status": "predicted"}
                              for row in panel.itertuples() for spec, seed in
                              [("C-SUP", np.nan), *[("E-PG", seed) for seed in (11, 29, 47, 71, 97)]]])
    weekly = pd.DataFrame([{"signal_session": date, "entry_year": 2024, "specification": spec,
                            "rank_ic": value, "rank_status": "ok", "rolling_ic_13": np.nan,
                            "mse": .0001}
                           for spec, values in [("L3", [-1, -.8, .8, 1]), ("R3", [.2, -.1, .1, .4])]
                           for date, value in zip(dates, values)])
    ext_weekly = pd.DataFrame([{"signal_session": date, "specification": spec, "rank_ic": ic,
                                "mse": mse, "seed_count": seeds}
                               for date in dates for spec, ic, mse, seeds in
                               [("C-SUP", .2, .001, 1), ("C-RANK", .1, .002, 5),
                                ("E-PG", .5, .003, 5), ("E-SPSA", .1, .001, 5)]])
    accounts = [{"segment": "test_2024_2025", "specification": spec, "seed": None, "cost_bps": cost,
                 "status": "completed", "reason": None, "cumulative_return": .1 - cost * .0001,
                 "cagr": .05, "max_drawdown": .1, "final_nav": 1.1 - cost * .0001}
                for spec in report.REPORT_POLICY["portfolio_models"] for cost in (0, 10, 25)]
    trades = pd.DataFrame([{"segment": "test_2024_2025", "specification": spec, "cost_bps": 10,
                            "ticker": ticker, "cost": .001, "session": dates[0]}
                           for spec in report.REPORT_POLICY["portfolio_models"] for ticker in ("A", "B")])
    return panel, main, extension, weekly, ext_weekly, accounts, trades


def test_cases_use_within_sign_medians_and_stable_stock_ties():
    data = _mechanism_tables()
    result = report._objective_cases(*data)
    cases = {row["case"]: row for row in result["cases"]}
    # Both central observations are mathematically equally close, even when
    # binary rounding of their distances differs (e.g. -1 and -0.8).
    assert cases["typical_negative"]["signal_session"] == "2024-01-05"
    assert cases["typical_positive"]["signal_session"] == "2024-01-19"
    assert cases["largest_model_difference"]["signal_session"] == "2024-01-05"
    assert cases["largest_cost_drag"]["specification"] == "R3"
    assert cases["ranking_calibration_disagreement"]["method"] == "E-PG"
    rows = [row for row in result["stock_examples"] if row["case"] == "largest_model_difference"]
    assert rows[0]["ticker"] == "A"
    seeds = [row["seed"] for row in result["stock_examples"] if row["case"] == "ranking_calibration_disagreement"]
    assert seeds == [11, 29, 47, 71, 97]
    assert all(row["selected"] in (True, False) for row in result["candidate_evidence"])


def test_cases_keep_unavailable_results_without_substitution():
    panel, main, extension, weekly, ext_weekly, accounts, trades = _mechanism_tables()
    weekly["rank_ic"] = np.nan
    ext_weekly["rank_ic"] = np.nan
    for account in accounts:
        account.update(status="invalid", cumulative_return=None)
    result = report._objective_cases(panel, main, extension, weekly, ext_weekly, accounts, trades)
    assert len(result["cases"]) == 5
    assert {row["status"] for row in result["cases"]} == {"unavailable"}
    assert result["stock_examples"] == []


def test_stock_examples_use_average_ranks_and_common_labels():
    panel, main, *_ = _mechanism_tables()
    panel.loc[panel.ticker.eq("B"), "label"] = .01
    panel.loc[panel.ticker.eq("D"), "label"] = np.nan
    rows = report._stock_pair(panel, main, "2024-01-19", "L3", "R3")
    assert rows.ticker.tolist() == ["A", "B", "C"]
    assert rows.target_rank.tolist() == [1.5, 1.5, 3]


def test_partial_reference_scores_recompute_both_ranks_on_registered_intersection():
    panel, main, *_ = _mechanism_tables()
    chosen = main.specification.eq("R3") & main.row_id.str.startswith("2024-01-19:")
    main.loc[chosen, "score_norm"] = [.03, np.nan, .01, .02]
    rows = report._stock_pair(panel, main, "2024-01-19", "L3", "R3")
    assert rows.ticker.tolist() == ["A", "C", "D"]
    assert rows.target_rank.tolist() == [1., 2., 3.]
    assert rows.score_rank.tolist() == [1., 2., 3.]
    assert rows.score_rank_reference.tolist() == [3., 1., 2.]
    assert rows.rank_error_difference.tolist() == [-2., -1., -1.]
    details = rows.attrs["sample_diagnostics"]
    assert details["status"] == "available_on_common_subset"
    assert details["common_rows"] == 3
    assert details["missing_reference_row_ids"] == ["2024-01-19:B"]


def test_complete_case_output_matches_historical_pair_renderer(monkeypatch):
    data = _mechanism_tables()
    actual = report._objective_cases(*data)

    def previous_pair(panel, predictions, signal, method, reference, seed=None):
        selected = report._ranked_stocks(panel, predictions, signal, method, seed)
        other = report._ranked_stocks(panel, predictions, signal, reference)
        assert set(selected.row_id) == set(other.row_id)
        columns = ["row_id", "score_norm", "y_pred_return", "score_rank", "absolute_rank_error"]
        merged = selected.merge(other[columns], on="row_id", validate="one_to_one", suffixes=("", "_reference"))
        merged["rank_error_difference"] = merged.absolute_rank_error - merged.absolute_rank_error_reference
        return merged

    monkeypatch.setattr(report, "_stock_pair", previous_pair)
    assert actual == report._objective_cases(*data)


def test_policy_rejects_after_test_changes(tmp_path):
    rules = deepcopy(report.REPORT_POLICY)
    rules["figure_3_cost_bps"] = 25
    (tmp_path / "frozen_protocol.yaml").write_text(yaml.safe_dump({"rules": {"report_policy": rules}}))
    with pytest.raises(ValueError, match="frozen protocol"):
        report._policy(tmp_path)


def _cost_ledgers(panel):
    calendar = panel[["signal_session", "entry_session", "exit_session"]].drop_duplicates().reset_index(drop=True)
    records, trades, paths = [], [], []
    for spec in report.REPORT_POLICY["portfolio_models"]:
        for cost in (0, 10, 25):
            pre = [1., 1.0005, 1.002, 1.004, 1.008] if cost == 0 else [1., .9995, .999, 1.000, 1.002]
            for n in range(len(calendar) + 1):
                final = n == len(calendar)
                date = calendar.exit_session.iloc[-1] if final else calendar.entry_session.iloc[n]
                signal = None if final else calendar.signal_session.iloc[n]
                q = 1.5 if n == 1 else .5
                fee = pre[n] * q * cost / 10000
                records.append({"specification": spec, "segment": "test_2024_2025", "cost_bps": cost,
                                "session": date, "signal_session": signal,
                                "event": "final_liquidation" if final else "rebalance",
                                "pre_nav": pre[n], "post_nav": pre[n] - fee, "traded_fraction": q,
                                "gross_traded": pre[n] * q, "cost": fee})
                trades.append({"specification": spec, "segment": "test_2024_2025", "cost_bps": cost,
                               "session": date, "signal_session": signal, "ticker": "A", "side": "sell" if final else "buy",
                               "gross_amount": pre[n] * q, "cost": fee, "units": 1., "price": pre[n] * q})
                paths.append({"specification": spec, "segment": "test_2024_2025", "cost_bps": cost,
                              "session": date, "nav": pre[n] - fee, "drawdown": min(0, pre[n] - fee - 1)})
    return calendar, pd.DataFrame(records), pd.DataFrame(trades), pd.DataFrame(paths)


def test_weekly_cost_cases_use_actual_entry_fees_and_terminal_exit():
    panel, *_, accounts, _trades = _mechanism_tables()
    calendar, rebalances, trades, _ = _cost_ledgers(panel)
    result = report._weekly_cost_cases(calendar, accounts, rebalances, trades)
    choices = {row["case"]: row for row in result["cases"]}
    high = choices["high_turnover_week"]
    assert high["entry_session"] == calendar.entry_session.iloc[1]
    assert high["specification"] == "R3"
    assert high["entry_cost_fraction"] == pytest.approx(.0015)
    assert high["traded_fraction"] == 1.5
    flip = choices["gross_positive_net_negative_week"]
    assert flip["gross_0bp_return"] > 0 > flip["net_10bp_return"]
    assert flip["signal_session"] == calendar.signal_session.iloc[1]
    last = next(row for row in result["weekly_candidates"] if row["specification"] == "R3"
                and row["entry_session"] == calendar.entry_session.iloc[-1])
    assert last["terminal_exit_fee_included"] is True
    assert last["net_10bp_return"] == pytest.approx((1.002 * (1 - .0005)) / 1.000 - 1)
    assert result["stock_examples"][0]["ticker"] == "A"
    assert result["selected_trades"][0]["cost"] == pytest.approx(.9995 * .0015)


def test_weekly_cost_cases_preserve_absent_sign_flip_and_invalid_accounts():
    panel, *_, accounts, _trades = _mechanism_tables()
    calendar, rebalances, trades, paths = _cost_ledgers(panel)
    only_zero = rebalances.cost_bps.eq(10)
    rebalances.loc[only_zero, "pre_nav"] = 1
    rebalances.loc[only_zero, "post_nav"] = 1
    cases = report._weekly_cost_cases(calendar, accounts, rebalances, trades)["cases"]
    assert cases[1]["status"] == "unavailable"
    accounts[0]["status"] = "invalid"
    selected = report._completed_cost_paths(paths, accounts, 0)
    assert "R3" not in set(selected.specification)
    for row in accounts:
        row["status"] = "invalid"
    assert all(row["status"] == "unavailable" for row in report._weekly_cost_cases(calendar, accounts, rebalances, trades)["cases"])


def _manual_inputs(tmp_path, *, missing_reference=False):
    panel, main_pred, ext_pred, weekly, ext_weekly, accounts, trades = _mechanism_tables()
    dates = panel.signal_session.drop_duplicates().tolist()
    if missing_reference:
        # The typical positive L3 week remains registered even when its R3
        # comparison is unavailable. These are declared presentation fixtures.
        missing = main_pred.specification.eq("R3") & main_pred.row_id.str.startswith(dates[2] + ":")
        main_pred.loc[missing, ["score_norm", "y_pred_return"]] = np.nan
        main_pred.loc[missing, "status"] = "prediction_failed"
        missing_week = weekly.specification.eq("R3") & weekly.signal_session.eq(dates[2])
        weekly.loc[missing_week, ["rank_ic", "mse"]] = np.nan
        weekly.loc[missing_week, "rank_status"] = "invalid_prediction"
    summary = {"specifications": [], "inference_scope": "synthetic_mechanism_only"}
    for spec in ("R1", "R2", "R3", "L1", "L2", "L3", "B0", "B1"):
        metrics = {"mean_rank_ic": None if spec == "B0" else .1, "mean_weekly_mse": None if spec == "B1" else .001,
                   "expected_weeks": 4, "defined_rank_weeks": 0 if spec == "B0" else 4}
        summary["specifications"].append({"specification": spec, "allowed_metrics": ["mse"] if spec == "B0" else ["rank_ic"],
                                           **metrics, "by_entry_year": [{"entry_year": 2024, **metrics}]})
    pairs = pd.DataFrame({"signal_session": dates, "entry_year": 2024, "week_ordinal": np.arange(4),
                          "comparison": "L3-R3", "difference": [-1.2, -.7, .7, .6], "paired_eligible": True,
                          "exclusion_reasons": "[]"})
    if missing_reference:
        pairs.loc[2, "paired_eligible"] = False
        pairs.loc[2, "difference"] = np.nan
        pairs.loc[2, "exclusion_reasons"] = '[{"specification": "R3", "reason": "invalid_prediction"}]'
    primary = {"comparison": "L3-R3", "point_estimate": -.15, "expected_weeks": 4, "paired_weeks": 4,
               "excluded_weeks": 0, "by_entry_year": [{"entry_year": 2024, "mean_difference": -.15,
                                                        "expected_weeks": 4, "paired_weeks": 4}]}
    summary["primary_comparisons"] = [primary]
    bootstrap = {"comparisons": {"L3-R3": {"4": {"status": "degenerate_single_block", "lower": None, "upper": None,
                                                   "block_length": 4, "repetitions": 2000, "seed": 42}}}}
    manifests = {}
    def build(kind):
        def fill(stage):
            if kind == "freeze":
                (stage / "frozen_protocol.yaml").write_text(yaml.safe_dump({"rules": {"report_policy": report.REPORT_POLICY}}))
                dev = stage / "inputs/mainline_validation"
                write_csv(dev / "inputs/folds/panel.csv", panel)
                candidates = [{"model": model, "feature_group": "F3", "candidate_id": "c0", "status": "valid"}
                              for model in ("ridge", "lightgbm")]
                write_json(dev / "candidate_summary.json", candidates)
                write_json(dev / "trials.json", [{**row, "validation_year": 2020, "status": "completed"} for row in candidates])
                write_json(dev / "selection.json", {"selected": {"R3": candidates[0], "L3": candidates[1]}})
                write_json(dev / "manifest.json", {"models_fitted": 2, "elapsed_seconds": 1.})
                write_json(stage / "inputs/extension_validation/manifest.json", {"resources": {"known": 3, "unknown_events": 1}})
            elif kind == "binding":
                for name in ("mainline", "extension"):
                    write_json(stage / f"models/{name}/manifest.json", {"models_fitted": 0})
            elif kind == "holdout":
                write_csv(stage / "panel.csv", panel)
                calendar, _, _, _ = _cost_ledgers(panel)
                write_csv(stage / "calendar.csv", calendar.assign(entry_year=2024))
                write_csv(stage / "excluded_windows.csv", pd.DataFrame(columns=["signal_session", "reason"]))
                write_json(stage / "overlap_audit.json", {"status": "manual_mechanism_fixture"})
            else:
                for name, pred in (("mainline", main_pred), ("extension", ext_pred)):
                    write_csv(stage / name / "predictions.csv", pred)
                    ev = stage / name / "evaluation"
                    write_json(ev / "summary.json", summary)
                    write_json(ev / "bootstrap_results.json", bootstrap)
                    write_csv(ev / "weekly_metrics.csv", weekly)
                    write_csv(ev / "method_weekly_metrics.csv", ext_weekly)
                    write_csv(ev / "paired_differences.csv", pairs)
                    write_json(ev / "seed_breakdown.json", {"ensemble": False})
                    write_json(stage / name / "backtest/summary.json", {"accounts": accounts})
                paths = pd.DataFrame([{"specification": spec, "session": date, "nav": 1 + .01 * n,
                                       "drawdown": -.01 * n, "cost_bps": 10}
                                      for spec in report.REPORT_POLICY["portfolio_models"] for n, date in enumerate(dates)])
                write_csv(stage / "mainline/backtest/f3.csv", paths)
                write_csv(stage / "mainline/backtest/t5.csv", pd.DataFrame(accounts))
                _, rebalances, cost_trades, daily = _cost_ledgers(panel)
                write_csv(stage / "mainline/backtest/trades.csv", cost_trades)
                write_csv(stage / "mainline/backtest/rebalances.csv", rebalances)
                write_csv(stage / "mainline/backtest/daily_nav.csv", daily)
            return {"origin": "synthetic", "holdout_access_status": "unknown", "purpose": "manual_report_unit_fixture"}
        return fill
    for kind in report._INPUTS:
        manifests[kind] = publish(tmp_path / "manual", "manual_report_unit_fixture", build(kind), name=kind)
    return tuple(manifests[name] for name in report._INPUTS)


@pytest.fixture
def isolated_report(tmp_path, monkeypatch):
    """Stub only the expensive production chain, explicitly mark manual fixtures."""
    paths = _manual_inputs(tmp_path)
    def verify(*inputs):
        return {name: verify_bundle(path, "manual_report_unit_fixture") for name, path in zip(report._INPUTS, inputs)}
    monkeypatch.setattr(report, "_verify_chain", verify)
    destination = report.build_report_assets(*paths, tmp_path / "reports")
    return paths, destination


def test_actual_png_pdf_are_deterministic_and_portable(isolated_report, tmp_path):
    inputs, first = isolated_report
    second = report.build_report_assets(*inputs, tmp_path / "reports")
    for name in [*report.REPORT_POLICY["figures"], "F3_cost_0bp", "F3_cost_25bp"]:
        for extension, magic in (("png", b"\x89PNG"), ("pdf", b"%PDF")):
            left = first / "figures" / f"{name}.{extension}"
            right = second / "figures" / f"{name}.{extension}"
            assert left.read_bytes().startswith(magic)
            assert left.read_bytes() == right.read_bytes()
            assert left.stat().st_size > 1000
    assert "SYNTHETIC".encode("utf-16-be") in (first / "figures/F1.pdf").read_bytes()
    assert b"/CreationDate" not in (first / "figures/F1.pdf").read_bytes()
    moved = tmp_path / "relocated"
    shutil.copytree(first, moved)
    shutil.rmtree(first)
    for path in inputs:
        shutil.rmtree(path)
    result = report.verify_report_assets(moved)
    assert result["origin"] == "synthetic"
    assert result["models_fitted"] is False


def test_missing_reference_preserves_typical_week_and_remaining_assets(tmp_path, monkeypatch):
    inputs = _manual_inputs(tmp_path, missing_reference=True)
    def verify(*paths):
        return {name: verify_bundle(path, "manual_report_unit_fixture") for name, path in zip(report._INPUTS, paths)}
    monkeypatch.setattr(report, "_verify_chain", verify)
    destination = report.build_report_assets(*inputs, tmp_path / "reports")
    selected = json.loads((destination / "cases/selections.json").read_text())["cases"]
    case = next(row for row in selected if row["case"] == "typical_positive")
    assert case["status"] == "available"
    assert case["signal_session"] == "2024-01-19"
    assert case["stock_samples"] == [{
        "method": "L3", "reference": "R3", "seed": None, "status": "unavailable",
        "reason": "no_common_finite_prediction_rows", "method_finite_rows": 4,
        "reference_finite_rows": 0, "common_rows": 0,
        "missing_reference_row_ids": [f"2024-01-19:{ticker}" for ticker in "ABCD"],
        "missing_method_row_ids": [],
    }]
    examples = pd.read_csv(destination / "cases/stock_examples.csv")
    assert "typical_positive" not in set(examples.case)
    assert {"typical_negative", "largest_model_difference", "largest_cost_drag"}.issubset(set(examples.case))
    for name in report.REPORT_POLICY["tables"]:
        assert (destination / "tables" / (name + ".csv")).is_file()
    for name in report.REPORT_POLICY["figures"]:
        assert (destination / "figures" / (name + ".png")).read_bytes().startswith(b"\x89PNG")
        assert (destination / "figures" / (name + ".pdf")).read_bytes().startswith(b"%PDF")
    assert report.verify_report_assets(destination)["status"] == "completed"


def test_t4_backward_trace_and_resources_preserve_meaning(isolated_report):
    _, path = isolated_report
    table = pd.read_csv(path / "tables/T4.csv")
    assert table.trace.eq("trace/T4_weekly.csv").all()
    stocks = pd.read_csv(path / "trace/T4_stock_predictions.csv")
    assert len(stocks) == 32
    assert stocks.used_in_paired_rank.all()
    assert set(stocks.prediction_average_rank) == {1., 2., 3., 4.}
    provenance = json.loads((path / "provenance.json").read_text())
    for source in provenance["T4_trace"].values():
        assert hashlib.sha256((path / source["retained_path"]).read_bytes()).hexdigest() == source["sha256"]
    resources = json.loads((path / "resources.json").read_text())
    assert resources["upstream"]["extension_development"]["recorded"]["resources"]["unknown_events"] == 1


def test_rehashed_report_corruption_is_rejected_by_replay(isolated_report):
    _, path = isolated_report
    target = path / "tables/T4.csv"
    target.chmod(0o644)
    text = target.read_text()
    target.write_text(text.replace("-0.14999999999999999", "0.99", 1) if "-0.14999999999999999" in text else text + "\n")
    manifest_path = path / "manifest.json"
    manifest_path.chmod(0o644)
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["tables/T4.csv"] = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Report replay disagrees"):
        report.verify_report_assets(path)


def test_external_parent_must_match_retained_identity(isolated_report, tmp_path):
    inputs, path = isolated_report
    wrong = tmp_path / "wrong"
    wrong.mkdir()
    (wrong / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="parent identity"):
        report.verify_report_assets(wrong, *inputs[1:], path)


@pytest.mark.parametrize("backend", ["module://matplotlib_inline.backend_inline", "not_an_installed_backend"])
def test_fresh_process_renders_when_parent_exports_unavailable_backend(tmp_path, backend):
    inputs = _manual_inputs(tmp_path)
    output = tmp_path / "headless-render"
    script = """
import os, sys
from pathlib import Path
from stockrank.reproduction import report
from stockrank.posttraining.artifacts import read_json
assert 'matplotlib' not in sys.modules
inherited = os.environ['MPLBACKEND']
paths = tuple(Path(path) for path in sys.argv[1:5])
headers = {name: read_json(path / 'manifest.json') for name, path in zip(report._INPUTS, paths)}
report._render(*paths, Path(sys.argv[5]), headers)
assert os.environ['MPLBACKEND'] == inherited
assert 'matplotlib.pyplot' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", script, *map(str, inputs), str(output)],
                            env={**os.environ, "MPLBACKEND": backend, "MPLCONFIGDIR": str(tmp_path / "mpl-cache")},
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr
    for name in [*report.REPORT_POLICY["figures"], "F3_cost_0bp", "F3_cost_25bp"]:
        assert (output / "figures" / (name + ".png")).read_bytes().startswith(b"\x89PNG")
        assert (output / "figures" / (name + ".pdf")).read_bytes().startswith(b"%PDF")


def test_report_preserves_existing_pyplot_backend_figures_and_style(tmp_path):
    inputs = _manual_inputs(tmp_path)
    script = """
import os, sys
from pathlib import Path
import matplotlib
matplotlib.use('svg')
import matplotlib.pyplot as plt
from stockrank.reproduction import report
from stockrank.posttraining.artifacts import read_json
fig = plt.figure()
plt.rcParams['font.size'] = 23
backend, environment = matplotlib.get_backend(), os.environ.get('MPLBACKEND')
paths = tuple(Path(path) for path in sys.argv[1:5])
headers = {name: read_json(path / 'manifest.json') for name, path in zip(report._INPUTS, paths)}
report._render(*paths, Path(sys.argv[5]), headers)
assert matplotlib.get_backend() == backend
assert os.environ.get('MPLBACKEND') == environment
assert plt.fignum_exists(fig.number)
assert plt.rcParams['font.size'] == 23
"""
    result = subprocess.run([sys.executable, "-c", script, *map(str, inputs), str(tmp_path / "render")],
                            env={**os.environ, "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(tmp_path / "mpl-cache")},
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr
