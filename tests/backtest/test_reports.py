"""Course table/figure contracts and seed summaries, independent of model fitting."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from stockrank.backtest import runner


def test_seed_summary_aggregates_account_drawdowns_and_keeps_failed_seeds():
    accounts = [{"segment": "V1", "specification": "E-PG", "cost_bps": 10,
                 "seed": seed, "status": "completed", "reason": None,
                 "max_drawdown": drawdown, "cumulative_return": gain}
                for seed, drawdown, gain in ((11, 0.5, 0.0), (29, 0.0, 1.0), (47, 0.25, 0.5))]
    result, = runner._seed_statistics(accounts)
    assert result["seeds"] == [11, 29, 47] and result["n_completed"] == 3
    assert result["metrics"]["max_drawdown"] == {"mean": .25, "std": .25, "min": 0., "max": .5}
    accounts[-1].update(status="invalid", reason="missing_held_close")
    failed, = runner._seed_statistics(accounts)
    assert failed["n_completed"] == 2 and all(v is None for v in failed["metrics"].values())
    assert failed["failed_seeds"] == [{"seed": 47, "reason": "missing_held_close"}]


def test_course_table_all_costs_and_figure_one_cost_only(tmp_path, monkeypatch):
    # Two separate accounts with a defect at the second signal. The missing
    # score must invalidate L3 only; B2 uses stock eligibility alone.
    tickers = [f"S{i:02}" for i in range(40)]
    dates = pd.bdate_range("2022-01-03", periods=12)
    a, b = dates[0], dates[5]
    sessions = [a - pd.Timedelta(days=3), b - pd.Timedelta(days=3)]
    windows = [pd.DataFrame({"signal_session": [s], "entry_session": [start], "exit_session": [end]})
               for s, start, end in zip(sessions, [a, b], [b, dates[10]], strict=True)]
    panel = pd.DataFrame([(f"{s.date()}-{t}", s, t, True) for s in sessions for t in tickers],
                         columns=["row_id", "signal_session", "ticker", "eligible"])
    specs = ("R1", "R2", "R3", "L1", "L2", "L3", "B0", "B1")
    forecasts = pd.concat([panel.assign(specification=spec, seed=None, score_norm=np.arange(len(panel)))
                           for spec in specs], ignore_index=True)
    forecasts.loc[forecasts.specification.eq("L3") & forecasts.row_id.eq(panel.row_id.iloc[-1]), "score_norm"] = np.nan
    inputs = SimpleNamespace(panel=panel, predictions=forecasts, purpose="development_validation", origin="synthetic",
                             provenance={"roster": [dict(specification=spec, seed=None) for spec in specs]})
    prices = pd.DataFrame(100., index=dates, columns=tickers)
    monkeypatch.setattr(runner, "load_inputs", lambda *args: (
        inputs, dict(V1=windows[0], V2=windows[1], V3=windows[0].iloc[:0]), prices, prices, {}))
    (tmp_path / "manifest.json").write_text("{}")
    header = runner._render("mainline", "validation", tmp_path, tmp_path, tmp_path)
    t5 = pd.read_csv(tmp_path / "t5.csv")
    fig = pd.read_csv(tmp_path / "f3.csv")
    assert header["status"] == "completed_with_invalid_accounts" and header["account_count"] == 48
    assert set(t5.specification) == set(runner.PRIMARY) and set(t5.cost_bps) == {0, 10, 25}
    assert len(t5) == 2 * 4 * 3
    assert t5.loc[t5.specification.eq("B2"), "status"].eq("completed").all()
    failures = t5.query("specification == 'L3' and segment == 'V2'")
    assert failures.reason.eq("missing_eligible_score").all() and failures.final_nav.isna().all()
    assert set(fig.cost_bps) == {10} and fig.query("specification == 'L3' and segment == 'V2'").empty
    assert set(fig.segment) == {"V1","V2"}
    assert np.allclose(fig.loc[fig.event.eq("initial_open"), "nav"], 1.)


def test_large_finite_seed_returns_keep_representable_dispersion():
    rows = [dict(segment="V4", specification="E-PG", seed=i, cost_bps=10,
                 status="completed", reason=None, cagr=i * 1e200, cumulative_return=1e308)
            for i in range(1, 6)]
    metrics = runner._seed_statistics(rows)[0]["metrics"]
    assert metrics["cagr"]["mean"] == pytest.approx(3e200)
    assert metrics["cagr"]["std"] == pytest.approx(np.sqrt(2.5) * 1e200)
    assert metrics["cumulative_return"]["mean"] == 1e308
