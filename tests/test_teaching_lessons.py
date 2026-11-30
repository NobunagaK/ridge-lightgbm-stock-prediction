"""Exercise the actual teaching steps with market access disabled."""

import importlib
import json
import socket

import pytest

from notebooks.lessons import stage1, stage2, stage3
from stockrank import data


STEPS = [(name, step) for name, module in (("stage1", stage1), ("stage2", stage2), ("stage3", stage3))
         for step in module.STEPS]


def forbidden(*args, **kwargs):
    pytest.fail("Synthetic teaching must not download market data or run a full validation search")


@pytest.mark.parametrize("lesson,step", STEPS)
def test_synthetic_steps_execute_their_mathematical_checks_offline(lesson, step, monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(data, "download_history", forbidden)
    monkeypatch.setattr(data.yf, "download", forbidden)
    monkeypatch.setattr(data.requests.Session, "request", forbidden)
    monkeypatch.setattr("stockrank.validation.run_validation", forbidden)
    module = importlib.import_module("notebooks.lessons." + lesson)
    record = module.run_step(step)
    assert record["stage"] == lesson and record["step"] == step
    assert record["synthetic"] is True
    json.dumps(record, allow_nan=False)


def test_budget_and_selection_demonstrations_do_not_fit_models(monkeypatch):
    monkeypatch.setattr("sklearn.linear_model.Ridge.fit", forbidden)
    monkeypatch.setattr("lightgbm.LGBMRegressor.fit", forbidden)
    plan = stage3.run_step("validation_budget")
    assert plan["planned_fits"] == 192 and plan["executed_fits"] == 0
    assert plan["candidate_count"] == 48
    result = stage3.run_step("selection_rules")
    assert result["full_search_executed"] is False


@pytest.mark.parametrize("module", (stage1, stage2, stage3))
def test_unknown_lesson_step_is_rejected(module):
    with pytest.raises(ValueError, match="Unknown"):
        module.run_step("download_market_data")
