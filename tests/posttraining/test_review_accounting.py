"""Independent checks for units, terminal evaluation status and cost uncertainty."""

import numpy as np
import pandas as pd
import pytest

from stockrank.posttraining.measurement import RunMeasurement, runtime_summary
from stockrank.posttraining.runner import _ablation_status, _evaluation, _resources, _weekly


def test_separate_ranking_and_return_units_and_invalid_ablation():
    y = np.arange(40, dtype=float) / 100
    rows = pd.DataFrame({"row_id": [f"r{i}" for i in range(len(y))], "label": y,
                         "signal_session": pd.Timestamp("2020-01-03"),
                         "eligible": True, "ranking_eligible": True})
    values = pd.DataFrame({"row_id": rows.row_id, "score_norm": y * 1e250, "y_pred_return": y})
    table = _weekly(rows, values)
    assert table.mse[0] == table.mae[0] == 0
    assert table.rank_ic[0] == pytest.approx(1.)
    values["score_norm"] = 1.
    evaluation = _evaluation(_weekly(rows, values))
    assert evaluation == {"status": "invalid", "invalid_common_weeks": 1, "common_weeks": 1,
                          "reasons": {"constant_prediction": 1}}
    assert _ablation_status("completed", [evaluation]) == "invalid_evaluation"
    assert _ablation_status("failed", [evaluation]) == "failed"


def test_open_attempts_report_known_lower_bound_and_never_zero_unknown_work(tmp_path):
    abandoned = RunMeasurement()
    abandoned.attach(tmp_path)
    next_attempt = RunMeasurement()
    next_attempt.attach(tmp_path)
    next_attempt.call("validation", sum, [1, 2])
    next_attempt.save("completed")
    runtime = runtime_summary(tmp_path)
    assert runtime["attempt_count"] == 2 and runtime["unknown_tail_attempts"] == 1
    assert runtime["elapsed_seconds"] is None and runtime["elapsed_seconds_known"] > 0
    assert runtime["phase_seconds_known"]["validation"] > 0
    record = {"budget": {"actual_reward_calls": 64, "diagnostic_calls": 72,
                         "actual_costs_complete": False, "retry_overhead": {"unknown_events": 1}}}
    totals = _resources(tmp_path, [record])
    assert totals["ledger_calls_known"] and not totals["all_calls_known"]
    assert not totals["training_actual_costs_complete"]
    assert totals["training"]["actual_reward_calls"] == 64
    assert totals["diagnostic_rank_ic_calls_known"] == 72
