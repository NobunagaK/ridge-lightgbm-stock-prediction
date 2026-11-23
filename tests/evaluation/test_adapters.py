"""Adapter boundary regressions; authentic full-package replay lives with source fixtures."""

import numpy as np
import pandas as pd
import pytest

from stockrank.calendar import weekly_windows
from stockrank.data import _json, sha256_file
from stockrank.evaluation import adapters
from stockrank.evaluation.statistics import _metrics
from stockrank.panel import SOURCE_MANIFEST_NAME, retained_panel_provenance


def _adapter_panel():
    windows = weekly_windows("2015-12-20", "2016-01-20").head(3).copy()
    windows["row_id"] = [f"SYN:{day.date()}" for day in windows.signal_session]
    windows["eligible"] = True
    return windows


def _stub_source(monkeypatch, root, family, panel):
    """Isolate period selection, never claim this stub verified or fitted a model."""
    _json(root / "manifest.json", {"fixture": "adapter-period-selection"})
    roster = adapters._roster(family, "predictions")
    frames = [adapters._canonical(panel, identity["specification"], identity["seed"],
                                  np.arange(len(panel), dtype=float)) for identity in roster]
    manifest = {"holdout_accessed": False, "purpose": "synthetic_unit_test"}
    loader = "_mainline_predictions" if family == "mainline" else "_posttraining_predictions"
    monkeypatch.setattr(adapters, loader, lambda _: (panel, frames, manifest,
                                                   {"kind": "synthetic"}, {}))
    return frames


@pytest.mark.parametrize("family,roster_size", [("mainline", 8), ("posttraining", 17)])
def test_frozen_period_filter_is_shared_and_reports_warmup(monkeypatch, tmp_path, family, roster_size):
    panel = _adapter_panel()
    assert panel.entry_session.dt.year.tolist() == [2015, 2016, 2016]
    frames = _stub_source(monkeypatch, tmp_path, family, panel)
    result = adapters.load_evaluation_input(family, "predictions", tmp_path)
    assert result.panel.row_id.tolist() == panel.row_id.iloc[1:].tolist()
    assert result.panel.entry_year.eq(2016).all()
    assert len(result.predictions) == 2 * roster_size
    assert set(result.predictions.row_id) == set(result.panel.row_id)
    assert result.provenance["excluded_warmup_rows"] == 1
    assert result.provenance["excluded_warmup_weeks"] == 1
    assert len(result.calendar) > len(panel)
    assert result.purpose == "in_sample" and result.origin == "synthetic"
    # A missing prediction for even an excluded warm-up row must still fail the
    # full source roster check; filtering cannot conceal a corrupt input.
    frames[0] = frames[0].iloc[1:].copy()
    with pytest.raises(ValueError, match="Incomplete.*roster"):
        adapters.load_evaluation_input(family, "predictions", tmp_path)


@pytest.mark.parametrize("bad_date", [pd.Timestamp("2016-01-02"), pd.Timestamp("2024-01-05")])
def test_no_filtering_of_invalid_in_range_or_future_signals(monkeypatch, tmp_path, bad_date):
    panel = _adapter_panel().iloc[1:].copy()
    panel.loc[panel.index[0], "signal_session"] = bad_date
    _stub_source(monkeypatch, tmp_path, "mainline", panel)
    with pytest.raises(ValueError, match="registered calendar"):
        adapters.load_evaluation_input("mainline", "predictions", tmp_path)


def test_calendar_uses_entry_year_not_signal_year_and_is_independent():
    calendar = adapters._expected_calendar("in_sample")
    first = calendar.iloc[0]
    assert first.signal_session == pd.Timestamp("2015-12-31") and first.entry_year == 2016
    assert len(calendar) == 417
    development = adapters._expected_calendar("development_validation")
    assert development.entry_year.unique().tolist() == [2020, 2021, 2022, 2023]
    assert development.signal_session.is_unique
    assert development.entry_year.value_counts().sum() > 200


def test_registered_metric_policy_and_seed_roster_are_consistent():
    for family in ("mainline", "posttraining"):
        for spec, policy in adapters._policies(family).items():
            assert policy == list(_metrics(spec))
    assert len(adapters._roster("posttraining", "validation")) == 11
    assert len(adapters._roster("posttraining", "predictions")) == 17
    rows = _adapter_panel()
    scores = np.arange(len(rows), dtype=float)
    baseline = adapters._canonical(rows, "B1", None, scores)
    np.testing.assert_array_equal(baseline.score_norm, scores)
    assert baseline.y_pred_return.isna().all()


@pytest.mark.parametrize("family,kind", [([], "predictions"), ("mainline", "unknown"),
                                          ("posttraining", None)])
def test_invalid_adapter_identity_is_explicit(family, kind, tmp_path):
    with pytest.raises(ValueError, match="Expected"):
        adapters.load_evaluation_input(family, kind, tmp_path)


def _bound_source(root, *, synthetic=False):
    source = {"run_id": "source-fixture", "purpose": "development",
              "request": {"start": "2015-01-01", "end": "2024-01-01"},
              "provider": "SYNTHETIC fixture" if synthetic else "Yahoo Finance via yfinance",
              "synthetic": synthetic}
    _json(root / SOURCE_MANIFEST_NAME, source)
    digest = sha256_file(root / SOURCE_MANIFEST_NAME)
    panel = {"purpose": "development_panel", "source_snapshot": "source-fixture",
             "source_manifest_sha256": digest, "synthetic": synthetic,
             "files": {SOURCE_MANIFEST_NAME: digest}}
    return source, panel, {"files": {SOURCE_MANIFEST_NAME: digest}}


@pytest.mark.parametrize("synthetic,kind", [(True, "synthetic"), (False, "market")])
def test_bound_source_required_to_classify_downstream_origin(tmp_path, synthetic, kind):
    _, panel, artifact = _bound_source(tmp_path, synthetic=synthetic)
    assert retained_panel_provenance(tmp_path, artifact, panel)["data_origin"]["kind"] == kind
    (tmp_path / SOURCE_MANIFEST_NAME).unlink()
    legacy = retained_panel_provenance(tmp_path, {"files": {}}, panel)
    assert legacy["data_origin"]["kind"] == "unknown"
    assert "synthetic" not in legacy


def test_rehashed_or_unregistered_retained_source_cannot_change_origin(tmp_path):
    source, panel, artifact = _bound_source(tmp_path, synthetic=True)
    with pytest.raises(ValueError, match="registered"):
        retained_panel_provenance(tmp_path, {"files": {}}, panel)
    source.update(synthetic=False, provider="Yahoo Finance via yfinance")
    _json(tmp_path / SOURCE_MANIFEST_NAME, source)
    artifact["files"][SOURCE_MANIFEST_NAME] = sha256_file(tmp_path / SOURCE_MANIFEST_NAME)
    with pytest.raises(ValueError, match="binding"):
        retained_panel_provenance(tmp_path, artifact, panel)
    # Even rewriting the source-file inventory leaves the original source SHA
    # binding as a second independent consistency check.
    panel["files"][SOURCE_MANIFEST_NAME] = artifact["files"][SOURCE_MANIFEST_NAME]
    with pytest.raises(ValueError, match="retained binding"):
        retained_panel_provenance(tmp_path, artifact, panel)
