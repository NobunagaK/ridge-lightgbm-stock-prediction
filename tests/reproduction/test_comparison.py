from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from stockrank.cli import main
from stockrank.reproduction.bundle import copy_tree, publish, verify_bundle
from stockrank.reproduction.compare import _compatible, _forward_diff, load_descriptor


def test_atomic_publication_and_inventory(tmp_path):
    def fail(stage):
        (stage / "sample").write_text("partial")
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        publish(tmp_path, "example", fail, name="fixed")
    assert not list(tmp_path.iterdir())

    def build(stage):
        (stage / "sample").write_text("complete")
        return {"origin": "synthetic"}

    result = publish(tmp_path, "example", build, name="fixed")
    assert verify_bundle(result, "example")["origin"] == "synthetic"
    with pytest.raises(FileExistsError):
        publish(tmp_path, "example", build, name="fixed")
    (result / "extra").symlink_to(result / "sample")
    with pytest.raises(ValueError):
        verify_bundle(result, "example")
    with pytest.raises(ValueError):
        copy_tree(result, tmp_path / "copy")


def test_descriptors_relocate_and_require_explicit_state(tmp_path):
    pointers = {key: "../artifacts/" + key for key in ("freeze", "binding", "holdout", "test")}
    folder = tmp_path / "descriptors"
    folder.mkdir()
    path = folder / "run.json"
    path.write_text(json.dumps(pointers))
    assert load_descriptor(path)["test"] == tmp_path / "artifacts/test"
    path.write_text('{"test":"partial"}')
    with pytest.raises(ValueError):
        load_descriptor(path)
    with pytest.raises(SystemExit):
        main(["freeze", "--mainline-validation", "dev", "--extension-validation", "edev"])
    with pytest.raises(SystemExit):
        main(["build-holdout-panel", "--freeze", "f", "--binding", "b", "--development-snapshot", "s"])


def test_same_forward_tolerance_can_change_top_twenty_membership():
    panel = pd.DataFrame({"row_id":range(50),"ticker":[f"S{i:02d}" for i in range(50)],
                          "signal_session":pd.Timestamp("2024-01-05")})
    score = np.arange(50, dtype=float) / 1000
    score[39] = score[40] - 1e-8
    old = panel[["row_id"]].assign(specification="R3", seed=None, eligible=True,
                                 score_norm=score, y_pred_return=score)
    new = old.copy()
    new.loc[39, ["score_norm", "y_pred_return"]] += 2e-8
    # Persisted deterministic forecasts read back with float NaNs; live forwards use None.
    comparison = _forward_diff(old.assign(seed=np.nan), new, panel)
    assert comparison.return_within_tolerance.all()
    assert comparison.rank_changed.sum() == comparison.top_changed.sum() == 2
    np.testing.assert_allclose(comparison.displaced_score_gap.dropna(), 1e-8)
    with pytest.raises(ValueError, match="row keys"):
        _forward_diff(old, new.iloc[1:], panel)


def test_retraining_requires_distinct_fit_and_search_evidence():
    freeze = {key:"same" for key in ("development_panel_sha256", "development_snapshot_manifest_sha256",
                                      "universe_sha256", "rules_sha256", "origin")}
    freeze["producer"] = dict(git_commit="commit", lock_sha256="lock", source_sha256={"src":"code"})
    freeze["files"] = {f"inputs/{family}_validation/manifest.json":"s" for family in ("mainline","extension")}
    run = {"freeze":freeze, "holdout":{"source_snapshot_manifest_sha256":"data"},
           "binding":{f"{f}_models_manifest_sha256":"m" for f in ("mainline","extension")}}
    _compatible(run, run, "reload")
    with pytest.raises(ValueError, match="Independent"):
        _compatible(run, run, "retrain")


def test_missing_returns_and_rank_only_baseline_have_separate_denominators():
    panel = pd.DataFrame({"row_id": range(4), "ticker": list("ABCD"), "signal_session": "2024-01-05"})
    model = panel[["row_id"]].assign(specification="R3", seed=None,
            eligible=[True, True, True, False], score_norm=[0.01, np.nan, np.nan, np.nan],
            y_pred_return=[0.01, np.nan, np.nan, np.nan])
    momentum = model.assign(specification="B1", y_pred_return=np.nan)
    reference = pd.concat([model, momentum], ignore_index=True)
    new = reference.copy()
    new.loc[1, ["score_norm", "y_pred_return"]] = 0.02
    diff = _forward_diff(reference, new, panel)
    assert diff.return_applicable.sum() == 3
    assert diff.return_within_tolerance.count() == diff.return_missingness_changed.sum() == 1
    assert diff.loc[diff.specification == "B1", "return_within_tolerance"].isna().all()


def test_retraining_portfolio_differences_keep_invalid_accounts_and_cost_units(tmp_path):
    from stockrank.posttraining.artifacts import write_json
    from stockrank.reproduction.compare import _account_differences

    for family in ("mainline", "extension"):
        old = {"segment": "holdout", "specification": "R3", "seed": None, "cost_bps": 10,
               "status": "completed", "reason": None, "cumulative_return": 0.05,
               "cagr": 0.025, "max_drawdown": 0.03, "mean_traded_fraction": 0.4}
        new = dict(old, status="invalid", reason="unresolved_valuation", cumulative_return=None,
                   cagr=None, max_drawdown=None, mean_traded_fraction=None)
        for side, record in (("reference", old), ("candidate", new)):
            write_json(tmp_path / side / family / "backtest/summary.json", {"accounts": [record]})
    rows = _account_differences(tmp_path / "reference", tmp_path / "candidate")
    assert len(rows) == 2 and rows.cost_bps.eq(10).all()
    assert rows.reason_new.eq("unresolved_valuation").all()
    assert rows.cumulative_return_delta.isna().all()
