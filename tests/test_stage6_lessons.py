"""Independent hand calculations and runnable lesson boundaries, without refitting prerequisites.

The native OHLC/model/backtest chain is exercised by tests/backtest/test_packages.py
and by a fresh-kernel Run All of Notebook 06; these tests do not fabricate it.
"""

import ast
import json
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
import pytest

from notebooks.lessons import stage6
from notebooks import teaching
from stockrank import models


def forbidden(*args, **kwargs):
    pytest.fail("The hand mechanisms must remain offline and must not fit a model")


@pytest.fixture(scope="module")
def mechanisms(tmp_path_factory):
    folder = tmp_path_factory.mktemp("stage6-mechanisms") / "stage6_work"
    records = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", forbidden)
        patch.setattr(socket, "getaddrinfo", forbidden)
        patch.setattr(models, "fit_model", forbidden)
        for step in stage6.STEPS[:7]:
            records[step] = stage6.run_step(step, work_dir=folder)
            json.dumps(records[step], allow_nan=False)
    return folder, records


def test_two_stock_drift_and_rebalancing_are_hand_checkable(mechanisms):
    _, records = mechanisms
    hand = records["hand_portfolio"]
    assert hand["summary"]["final_nav"] == pytest.approx(1.1)
    assert hand["hand"]["initial_units_A"] == pytest.approx(0.005)
    assert hand["hand"]["pre_liquidation_weight_A"] == pytest.approx(6 / 11)
    last_holdings = hand["holdings"][-2:]
    assert {row["ticker"]: row["weight"] for row in last_holdings} == pytest.approx(
        {"SYN_A": 6 / 11, "SYN_B": 5 / 11}
    )
    drift = records["rebalance"]
    assert len(drift["rebalances"]) == 3
    assert drift["rebalances"][1]["traded_fraction"] == pytest.approx(1 / 11)
    assert drift["wrong_previous_target_fraction"] == 0


def test_costs_satisfy_independent_cash_flow_equations(mechanisms):
    _, records = mechanisms
    for row in records["cost_arithmetic"]["rows"]:
        c = row["cost_bps"] / 10000
        assert row["solver_entry_z"] == pytest.approx(1 / (1 + c), abs=1e-14)
        assert row["simulated_summary"]["final_nav"] == pytest.approx((1 - c) / (1 + c), abs=1e-14)
        assert row["simulated_summary"]["total_cost"] == pytest.approx(1 - (1 - c) / (1 + c), abs=1e-14)
    cases = records["cost_arithmetic"]["mechanisms"]
    assert cases[0]["z"] == pytest.approx(0.9998)
    assert cases[0]["traded_fraction"] == pytest.approx(0.2)
    assert cases[1]["z"] == pytest.approx(0.999 / 1.001)
    assert cases[1]["traded_fraction"] == pytest.approx(1 + 0.999 / 1.001)
    for row in cases:
        assert row["z"] == pytest.approx(row["bisection_z"], abs=2e-14)
        assert abs(row["equation_residual"]) < 2e-14


def test_terminal_open_is_not_counted_again_at_close(mechanisms):
    _, records = mechanisms
    result = records["timing"]
    assert result["summary"]["final_nav"] == pytest.approx(1.05 * 0.999 / 1.001)
    assert result["daily_nav"][0]["event"] == "initial_open"
    assert result["daily_nav"][-1]["event"] == "final_open"
    final_date = result["daily_nav"][-1]["session"]
    assert not any(row["event"] == "close" and row["session"] == final_date for row in result["daily_nav"])
    assert result["summary"]["calendar_days"] == 7
    assert result["summary"]["short_horizon_annualization"] is True
    assert result["summary"]["max_drawdown"] == pytest.approx(1 - 1 / 1.001)


def test_missing_new_purchase_keeps_cash_but_missing_held_prices_invalidates(mechanisms):
    _, records = mechanisms
    blocked, close, exit_open = records["missing_quotes"]["cases"]
    assert blocked["summary"]["status"] == "completed"
    assert blocked["summary"]["final_nav"] == 1.0
    assert blocked["summary"]["mean_cash_weight"] == 1.0
    assert not blocked["trades"]
    assert blocked["orders"][0]["status"] == "blocked"
    assert blocked["orders"][0]["ticker"] == "SYN_A"
    assert {row["summary"]["reason"] for row in (close, exit_open)} == {
        "missing_held_close",
        "missing_held_open",
    }
    for result in (close, exit_open):
        assert result["summary"]["status"] == "invalid"
        assert result["summary"]["cumulative_return"] is result["summary"]["cagr"] is None
        assert result["summary"]["max_drawdown"] is None
        assert result["daily_nav"][-1]["nav"] is None


def test_tie_break_is_separate_from_cash_gate_and_prediction_failure(mechanisms):
    _, records = mechanisms
    result = records["baseline_ties"]
    buys = [row for row in result["ranked"]["trades"] if row["side"] == "buy"]
    assert [row["ticker"] for row in buys] == ["SYN_A"]
    equal_buys = [row for row in result["equal_weight"]["trades"] if row["side"] == "buy"]
    assert {row["ticker"] for row in equal_buys} == {"SYN_A", "SYN_B"}
    np.testing.assert_allclose([row["gross_amount"] for row in equal_buys], [0.5, 0.5])
    assert result["below_gate"]["summary"]["status"] == "completed"
    assert result["below_gate"]["summary"]["final_nav"] == 1
    assert result["missing_score"]["summary"]["status"] == "invalid"
    assert result["missing_score"]["summary"]["reason"] == "missing_eligible_score"
    assert "B0" in result["b0_rejection"]
    assert not any(key in result for key in ("research_winner", "test_return"))


def test_runner_dispatches_registered_stage6_without_network_or_prerequisites(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    target = tmp_path / "contracts.json"
    result = subprocess.run(
        [
            sys.executable,
            str(repo / "notebooks/lesson_runner.py"),
            "--lesson",
            "stage6",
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
    assert record["lesson"] == "stage6" and record["synthetic"] is True
    assert record["data"]["research_signal_gate"] == 40
    assert not (tmp_path / "stage6_work/upstream").exists()
    with pytest.raises(ValueError, match="synthetic_inputs"):
        stage6.run_step("mainline_backtest", work_dir=tmp_path / "empty")


def test_notebook_cells_registered_branch_and_source_dependencies():
    repo = Path(__file__).resolve().parents[1]
    notebook = json.loads((repo / "notebooks" / teaching.LESSONS["stage6"]).read_text())
    (bootstrap,) = [c for c in notebook["cells"] if c["id"] == "shared-bootstrap"]
    assert "".join(bootstrap["source"]) == (repo / "notebooks/_teaching_bootstrap.py").read_text()
    steps = []
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        assert not any(ord(char) < 32 and char not in "\n\t\r" for char in source)
        if cell["cell_type"] == "code":
            tree = ast.parse(source)
            assert cell["execution_count"] is None and cell["outputs"] == []
            if "REPO_REF = " in source:
                settings = {}
                exec(compile(source, "parameters", "exec"), settings)
                assert settings["REPO_REF"] == "feat/backtest-costs"
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "run"
                ):
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == "lab":
                        assert ast.literal_eval(node.args[0]) == "stage6"
                        steps.append(ast.literal_eval(node.args[1]))
    assert steps == list(stage6.STEPS)
    source = (repo / "notebooks/teaching.py").read_text()
    assert "notebooks/lessons/stage6_inputs.py" in source and "notebooks/support.py" in source


def test_perfect_weekly_ranks_do_not_pay_for_high_turnover(monkeypatch):
    monkeypatch.setattr(models, "fit_model", forbidden)
    result = stage6._ranking_cost_trap()
    assert result["stocks"] == 50
    assert [row["rank_ic"] for row in result["weekly"]] == pytest.approx([1, 1, 1])
    baskets = [set(row["top_tickers"]) for row in result["weekly"]]
    assert all(not left.intersection(right) for left, right in zip(baskets, baskets[1:]))
    scenarios = {row["cost_bps"]: row for row in result["scenarios"]}
    assert all(row["summary"]["status"] == "completed" for row in scenarios.values())
    assert scenarios[0]["summary"]["cumulative_return"] > 0
    assert scenarios[10]["summary"]["cumulative_return"] < 0
    assert scenarios[25]["summary"]["cumulative_return"] < scenarios[10]["summary"]["cumulative_return"]
    assert all(row["traded_fraction"] > 1.9 for row in scenarios[10]["rebalances"][1:-1])


def test_weekly_samples_miss_a_recovered_midweek_drawdown(monkeypatch):
    monkeypatch.setattr(models, "fit_model", forbidden)
    result = stage6._daily_drawdown_trap()
    assert result["summary"]["status"] == "completed"
    assert result["summary"]["final_nav"] == 1.0
    assert result["daily_max_drawdown"] == pytest.approx(0.4)
    assert result["weekly_sample_max_drawdown"] == 0
    assert min(row["nav"] for row in result["daily_nav"]) == pytest.approx(0.6)
    assert all(row["nav"] == 1 for row in result["weekly_sample"])
