"""A-only transformations, nested selection, mature labels and the full-history control."""

from copy import deepcopy
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from stockrank.calendar import weekly_windows
from stockrank.features import FEATURES
from stockrank.metrics import build_evaluation_mask
from stockrank.models import fit_model
from stockrank.preprocessing import FoldPreprocessor
from stockrank.posttraining import initialization
from stockrank.posttraining.initialization import (
    InitializationError, Reference, fit_reference, fit_supervised_control, transformed_panel,
    verify_reference,
)
from stockrank.posttraining.splits import split_posttraining


@pytest.fixture(scope="module")
def panel():
    windows = weekly_windows("2015-12-01", "2024-01-01")
    usable = windows.loc[windows.entry_session.dt.year.between(2016, 2023)]
    ordinary = usable.groupby(usable.entry_session.dt.year, sort=True).head(8)
    crossing = usable.loc[usable.entry_session.dt.year.ne(usable.exit_session.dt.year)]
    old = windows.loc[windows.signal_session.eq(pd.Timestamp("2015-12-18"))]
    selected = pd.concat([old, ordinary, crossing]).drop_duplicates("signal_session").sort_values("signal_session")
    rng = np.random.default_rng(5487)
    frames = []
    for row in selected.to_dict("records"):
        frame = pd.DataFrame({key: [value] * 50 for key, value in row.items()})
        frame["ticker"] = [f"SYN{i:03d}" for i in range(50)]
        for name in FEATURES:
            frame[name] = rng.normal(size=50)
        frame["label"] = .03 * frame.ret_1 + .012 * frame.ret_20 + .003 * (row["entry_session"].year - 2016)
        frame["feature_time_max"] = frame.signal_time
        frame["label_maturity_time"] = frame.exit_time
        frame["label_available_time"] = frame.exit_time
        frame["label_reason"] = ""
        frame["quote_valid"] = frame["history_61_valid"] = frame["eligible"] = True
        if row["exit_session"] >= pd.Timestamp("2024-01-01"):
            frame["label"] = np.nan
            frame["label_reason"] = "exit_outside_development"
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    weeks = result.groupby(result.entry_session.dt.year).signal_session.unique()
    missing = result.signal_session.eq(weeks[2017][1]) & result.ticker.isin([f"SYN{i:03d}" for i in range(11)])
    result.loc[missing, "label"] = np.nan
    result.loc[missing, "label_reason"] = "synthetic_missing_exit"
    low_count = result.signal_session.eq(weeks[2016][2]) & result.ticker.isin([f"SYN{i:03d}" for i in range(11)])
    result.loc[low_count, ["history_61_valid", "eligible"]] = False
    result.loc[low_count, list(FEATURES)] = np.nan
    result["label_available"] = result.label.notna()
    result["label_available_time"] = result.exit_time.where(result.label_available)
    result["supervised_eligible"] = result.eligible & result.label_available
    result["eligible_count"] = result.groupby("signal_session").eligible.transform("sum")
    result["ranking_eligible"] = result.eligible_count.ge(40)
    return result


@pytest.fixture(scope="module")
def reference(panel):
    return fit_reference(split_posttraining(panel, 2020))


@pytest.fixture(autouse=True)
def forbid_market_access(monkeypatch):
    monkeypatch.setattr("stockrank.data.yf.download", lambda *a, **kw: pytest.fail("Only synthetic inputs are allowed"))


@pytest.mark.parametrize("year", [2020, 2021, 2022, 2023, None])
def test_complete_cross_sections_and_strict_stage_cutoffs(panel, year):
    original = panel.copy(deep=True)
    split = split_posttraining(panel, year)
    endpoint = 2024 if year is None else year
    assert split.metadata["a_end"] == f"{endpoint-2}-01-01T05:00:00+00:00"
    assert split.metadata["b_end"] == f"{endpoint}-01-01T05:00:00+00:00"
    assert len(split.membership) == len(panel)
    assert split.membership.row_id.is_unique
    for role in ("a", "b", "c_sup"):
        rows = getattr(split, role)
        assert rows.groupby("signal_session").size().eq(50).all()
        allowed = rows.loc[rows.label_available]
        end = pd.Timestamp(split.metadata[role + "_end"])
        assert allowed.exit_time.lt(end).all()
        assert allowed.label_maturity_time.lt(end).all()
        assert allowed.label_available_time.lt(end).all()
        assert rows.loc[~rows.label_available, "label"].isna().all()
        assert rows.loc[~rows.label_available, "label_available_time"].isna().all()
    extra = split.membership.loc[split.membership.c_sup_internal_boundary_extra]
    assert len(extra) == 50
    assert extra.source_label_available.all() and extra.c_sup_supervised_eligible.all()
    assert not extra.a_supervised_eligible.any()
    assert extra.a_exclusion_reason.str.contains("label_not_mature_before_a_end").all()
    assert split.validation.empty is (year is None)
    pd.testing.assert_frame_equal(panel, original)


def test_unknown_labels_do_not_change_signal_gate_or_v_prediction_rows(panel):
    split = split_posttraining(panel, 2020)
    mask = build_evaluation_mask(split.a)
    grouped = split.a.groupby("signal_session")
    missing_week = next(key for key, rows in grouped if rows.eligible_count.eq(50).all()
                        and rows.label_available.sum() == 39)
    selected = split.a.signal_session.eq(missing_week)
    assert mask.loc[selected, "evaluation_eligible"].sum() == 39
    low_week = next(key for key, rows in grouped if rows.eligible_count.eq(39).all())
    low_rows = split.a.signal_session.eq(low_week)
    assert not mask.loc[low_rows, "evaluation_eligible"].any()
    assert mask.loc[low_rows, "mse_eligible"].sum() == 39
    assert split.a.loc[low_rows, "supervised_eligible"].sum() == 39
    modified = panel.copy(deep=True)
    v = modified.entry_session.dt.year.eq(2020)
    modified.loc[v, "label"] = np.nan
    modified.loc[v, ["label_available", "supervised_eligible"]] = False
    modified.loc[v, "label_available_time"] = pd.NaT
    unknown = split_posttraining(modified, 2020).validation
    assert len(unknown) == len(split.validation) and unknown.eligible.all()
    assert not unknown.label_available.any()


def test_calendar_signal_2015_enters_2016_and_final_holdout_price_is_not_consumed(panel):
    split = split_posttraining(panel, None)
    assert "SYN000|2015-12-31" in set(split.a.row_id)
    tail = split.b.loc[split.b.exit_time.ge(pd.Timestamp("2024-01-01", tz="America/New_York"))]
    assert len(tail) == 50 and not tail.label_available.any()
    assert tail.label_reason.str.contains("exit_outside_development").all()
    assert tail.label_reason.str.contains("label_not_mature_before_b_end").all()
    poisoned = panel.copy(deep=True)
    holdout_exit = poisoned.exit_session.ge(pd.Timestamp("2024-01-01"))
    poisoned.loc[holdout_exit, "label"] = .2
    poisoned.loc[holdout_exit, ["label_available", "supervised_eligible"]] = True
    poisoned.loc[holdout_exit, "label_available_time"] = poisoned.loc[holdout_exit, "exit_time"]
    with pytest.raises(ValueError, match="holdout exit"):
        split_posttraining(poisoned, None)


@pytest.mark.parametrize("year", [2017, 2024, True, "2020", 2020.0])
def test_invalid_registered_fold_rejected(panel, year):
    with pytest.raises(ValueError, match="validation_year"):
        split_posttraining(panel, year)


@pytest.mark.parametrize("offset, available", [(-1, True), (0, False), (1, False)])
def test_a_boundary_is_strict_new_york_midnight(panel, offset, available):
    changed = panel.copy(deep=True)
    boundary = pd.Timestamp("2018-01-01", tz="America/New_York").tz_convert("UTC")
    crossing = changed.entry_session.dt.year.eq(2017) & changed.exit_session.dt.year.eq(2018)
    exit_time = boundary + pd.Timedelta(seconds=offset)
    changed.loc[crossing, ["exit_time", "label_maturity_time", "label_available_time"]] = exit_time
    changed.loc[crossing, "exit_session"] = exit_time.tz_convert("America/New_York").tz_localize(None).normalize()
    split = split_posttraining(changed, 2020)
    signal = changed.loc[crossing, "signal_session"].iloc[0]
    assert split.a.loc[split.a.signal_session.eq(signal), "label_available"].eq(available).all()
    assert split.c_sup.loc[split.c_sup.signal_session.eq(signal), "label_available"].all()


def test_nested_initialization_refits_only_its_own_training_portions(panel, monkeypatch):
    split = split_posttraining(panel, 2020)
    original_fit = FoldPreprocessor.fit.__func__
    used = []
    def recording(cls, rows, names):
        used.append(rows.copy())
        return original_fit(cls, rows, names)
    monkeypatch.setattr(FoldPreprocessor, "fit", classmethod(recording))
    reference = fit_reference(split)
    assert len(used) == 2
    assert used[0].exit_time.lt(pd.Timestamp("2017-01-01", tz="America/New_York")).all()
    assert used[1].exit_time.lt(pd.Timestamp("2018-01-01", tz="America/New_York")).all()
    assert used[0].label_available.all() and used[1].label_available.all()
    assert reference.metadata["train_rows"] == split.a.supervised_eligible.sum()
    assert reference.preprocessor.training_rows == reference.metadata["train_rows"]
    assert reference.selection["internal_validation_year"] == 2017
    assert len(reference.selection["candidates"]) == 8
    assert reference.metadata["ridge_fit_count"] == {"attempted": 9, "succeeded": 9}
    expected_calls = sum(c["validation_rank_ic_calls"] for c in reference.selection["candidates"])
    assert reference.metadata["internal_validation_rank_ic_calls"] == expected_calls > 0
    assert reference.metadata["effective_params"]["alpha"] == (
        len(used[1]) * reference.selection["selected"]["parameters"]["lambda_normalized"])


def test_a_reference_is_unchanged_by_extreme_future_b_and_v_values(panel, reference):
    changed = panel.copy(deep=True)
    later = changed.entry_session.dt.year.ge(2018)
    changed.loc[later, list(FEATURES)] *= 1e8
    changed.loc[later & changed.label_available, "label"] += 1000
    actual = fit_reference(split_posttraining(changed, 2020))
    assert actual.to_dict() == reference.to_dict()


def test_reference_scale_is_equal_week_rms_not_a_pooled_stock_variance(panel, reference):
    split = split_posttraining(panel, 2020)
    transformed = transformed_panel(split.a, reference.preprocessor)
    mask = build_evaluation_mask(split.a)
    actual_variances = []
    for key, positions in split.a.groupby("signal_session").indices.items():
        keep = positions[mask.iloc[positions].evaluation_eligible.to_numpy()]
        if not len(keep):
            continue
        predictions = transformed.iloc[keep].to_numpy() @ np.asarray(reference.metadata["beta0"]) + reference.policy.b0
        actual_variances.append({"signal_session": key.date().isoformat(), "n_active": len(keep),
                                 "variance": float(np.var(predictions, ddof=0))})
    assert [r["n_active"] for r in actual_variances].count(39) == 1
    expected = np.sqrt(np.mean([row["variance"] for row in actual_variances]))
    assert reference.policy.d0 == pytest.approx(expected, rel=1e-14)
    assert reference.metadata["d0_weekly_variances"] == actual_variances
    assert reference.metadata["max_transfer_prediction_error"] < 1e-10


def test_c_sup_reuses_a_preprocessor_and_keeps_internal_crossing_rows(panel, reference, monkeypatch):
    split = split_posttraining(panel, 2020)
    before = reference.to_dict()
    monkeypatch.setattr(FoldPreprocessor, "fit", lambda *a, **kw: pytest.fail("C-SUP cannot refit A preprocessing"))
    control = fit_supervised_control(split, reference)
    assert control.preprocessor is reference.preprocessor
    assert control.policy.d0 == reference.policy.d0
    assert control.selection["internal_validation_year"] == 2019
    assert control.metadata["train_rows"] == split.c_sup.supervised_eligible.sum()
    assert control.metadata["train_rows"] > split.a.supervised_eligible.sum() + split.b.supervised_eligible.sum()
    assert control.metadata["b0"] != reference.metadata["b0"]
    np.testing.assert_array_equal(control.policy.theta, control.policy.theta0)
    training = split.c_sup.loc[split.c_sup.supervised_eligible]
    official = fit_model("ridge", control.selection["selected"]["parameters"],
                         reference.preprocessor.transform(training, model="ridge"), training.label)
    expected = official.predict(reference.preprocessor.transform(training, model="ridge"))
    actual = control.policy.predict_returns(reference.preprocessor.transform(training, model="ridge").to_numpy())
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-8)
    assert reference.to_dict() == before


def test_transformed_panel_preserves_positions_and_ignores_ineligible_nan(panel, reference):
    rows = split_posttraining(panel, 2020).a.iloc[::-1].copy()
    rows.index = ["repeated"] * len(rows)
    result = transformed_panel(rows, reference.preprocessor)
    assert result.index.equals(rows.index) and tuple(result.columns) == FEATURES
    eligible = rows.eligible.to_numpy()
    assert result.loc[~eligible].isna().all().all()
    np.testing.assert_array_equal(result.loc[eligible].to_numpy(),
                                  reference.preprocessor.transform(rows.loc[eligible], model="ridge").to_numpy())


def test_serialized_reference_rechecks_selection_without_fit(reference, monkeypatch):
    state = json.loads(json.dumps(reference.to_dict(), allow_nan=False))
    monkeypatch.setattr(FoldPreprocessor, "fit", lambda *a, **kw: pytest.fail("restore cannot fit"))
    monkeypatch.setattr(initialization, "fit_model", lambda *a, **kw: pytest.fail("restore cannot fit"))
    restored = Reference.from_dict(state)
    assert restored.to_dict() == state
    state["selection"]["selected"] = deepcopy(state["selection"]["candidates"][0])
    if state["selection"]["selected"] == reference.selection["selected"]:
        state["selection"]["selected"] = deepcopy(state["selection"]["candidates"][-1])
    with pytest.raises(ValueError, match="winner"):
        Reference.from_dict(state)


@pytest.mark.parametrize("change", ["scale_records", "cutoff", "fit_count", "internal_preprocessor"])
def test_reference_metadata_cannot_disagree_with_retained_initialization(reference, change):
    state = reference.to_dict()
    if change == "scale_records":
        state["metadata"]["d0_weekly_variances"][0]["variance"] *= 100
    elif change == "cutoff":
        state["metadata"]["a_end"] = "2024-01-01T05:00:00+00:00"
    elif change == "fit_count":
        state["metadata"]["ridge_fit_count"]["attempted"] = 8
    else:
        state["selection"]["preprocessor"] = state["preprocessor"]
    with pytest.raises(ValueError):
        Reference.from_dict(state)


def test_initialization_keeps_invalid_candidate_records(panel, monkeypatch):
    original = initialization.fit_model
    def fail_one(model, parameters, x, y):
        if parameters["lambda_normalized"] == 1e-6:
            raise ValueError("deliberate one-candidate failure")
        return original(model, parameters, x, y)
    monkeypatch.setattr(initialization, "fit_model", fail_one)
    ref = fit_reference(split_posttraining(panel, 2020))
    assert ref.selection["candidates"][0]["status"] == "failed"
    assert ref.selection["candidates"][0]["validation_rank_ic_calls"] == 0
    assert ref.selection["selected"]["candidate_id"] != "ridge_01"
    assert ref.metadata["ridge_fit_count"] == {"attempted": 9, "succeeded": 8}


def test_no_common_internal_validation_keeps_failure_evidence(panel):
    changed = panel.copy(deep=True)
    constant = changed.entry_session.dt.year.eq(2017) & changed.label_available
    changed.loc[constant, "label"] = 0.
    with pytest.raises(InitializationError) as failure:
        fit_reference(split_posttraining(changed, 2020))
    assert failure.value.selection["status"] == "failed"
    assert len(failure.value.selection["candidates"]) == 8
    assert all(c["status"] == "invalid" for c in failure.value.selection["candidates"])


def test_mismatched_reference_and_uncleared_cutoff_labels_are_rejected(panel, reference):
    with pytest.raises(ValueError, match="different data or temporal folds"):
        fit_supervised_control(split_posttraining(panel, 2021), reference)
    split = split_posttraining(panel, 2020)
    poisoned = split.a.copy()
    late = poisoned.exit_time.ge(pd.Timestamp(split.metadata["a_end"]))
    poisoned.loc[late, "label"] = .1
    poisoned.loc[late, ["label_available", "supervised_eligible"]] = True
    poisoned.loc[late, "label_available_time"] = poisoned.loc[late, "exit_time"]
    with pytest.raises(ValueError, match="not mature"):
        fit_reference(replace(split, a=poisoned))


def test_degenerate_reference_scale_is_not_replaced_from_b_or_clamped(panel):
    tiny = panel.copy(deep=True)
    tiny.loc[tiny.entry_session.dt.year.le(2017) & tiny.label_available, "label"] *= 1e-10
    with pytest.raises(ValueError, match="Degenerate A initialization"):
        fit_reference(split_posttraining(tiny, 2020))


@pytest.mark.parametrize("field", ["a_end", "b_start", "c_sup_end"])
def test_modified_temporal_metadata_cannot_authorize_a_different_period(panel, field):
    split = split_posttraining(panel, 2020)
    metadata = deepcopy(split.metadata)
    metadata[field] = "2024-01-01T05:00:00+00:00"
    with pytest.raises(ValueError, match="boundaries"):
        fit_reference(replace(split, metadata=metadata))


def _refresh_selected(state):
    selected_id = state["selection"]["selected"]["candidate_id"]
    state["selection"]["selected"] = deepcopy(next(
        candidate for candidate in state["selection"]["candidates"]
        if candidate["candidate_id"] == selected_id))


@pytest.mark.parametrize("change", ["future", "duplicate", "missing", "unequal_samples", "range"])
def test_internal_week_evidence_rejects_future_duplicate_missing_or_unshared_samples(reference, change):
    state = reference.to_dict()
    candidate = state["selection"]["candidates"][0]
    weekly = candidate["weekly_metrics"]
    if change == "future":
        for item in state["selection"]["candidates"]:
            for row in item["weekly_metrics"]:
                row["signal_session"] = "2024-01-05"
    elif change == "duplicate":
        weekly[1]["signal_session"] = weekly[0]["signal_session"]
    elif change == "missing":
        weekly.pop()
    elif change == "unequal_samples":
        weekly[0]["source_count"] += 1
        weekly[1]["source_count"] -= 1
    else:
        next(row for row in weekly if row["rank_status"] == "ok")["rank_ic"] = 1.1
    _refresh_selected(state)
    with pytest.raises(ValueError):
        Reference.from_dict(state)


def test_source_reference_verification_accepts_legal_prior_year_signal_and_never_fits(panel, reference, monkeypatch):
    split = split_posttraining(panel, 2020)
    control = fit_supervised_control(split, reference)
    monkeypatch.setattr(FoldPreprocessor, "fit", lambda *a, **kw: pytest.fail("verify cannot fit"))
    monkeypatch.setattr(initialization, "fit_model", lambda *a, **kw: pytest.fail("verify cannot fit"))
    verify_reference(reference, split, role="A_reference")
    verify_reference(control, split, role="C_SUP", a_reference=reference)
    changed = control.to_dict()
    changed["preprocessor"]["mean"][0] += 1e-4
    changed["selection"]["preprocessor"] = deepcopy(changed["preprocessor"])
    with pytest.raises(ValueError, match="frozen A preprocessing"):
        verify_reference(Reference.from_dict(changed), split, role="C_SUP", a_reference=reference)
    assert "2016-12-30" in {row["signal_session"]
                             for row in reference.selection["selected"]["weekly_metrics"]}
    legacy = reference.to_dict()
    legacy["selection"].pop("train_inputs_sha256")
    legacy["selection"].pop("validation_inputs_sha256")
    restored = Reference.from_dict(legacy)
    verify_reference(restored, split, role="A_reference")
    with pytest.raises(ValueError, match="same fold"):
        verify_reference(control, split, role="C_SUP")
    with pytest.raises(ValueError, match="fold, role"):
        verify_reference(reference, split_posttraining(panel, 2021), role="A_reference")
    with pytest.raises(ValueError, match="fold, role"):
        verify_reference(reference, split, role="C_SUP", a_reference=reference)


def test_source_reference_verification_rejects_stale_rows_and_internal_evidence(panel, reference):
    changed = panel.copy(deep=True)
    location = changed.index[changed.entry_session.dt.year.eq(2016)][0]
    changed.loc[location, "ret_1"] += .01
    with pytest.raises(ValueError, match="exact training rows"):
        verify_reference(reference, split_posttraining(changed, 2020), role="A_reference")
    state = reference.to_dict()
    state["selection"]["train_inputs_sha256"] = "0" * 64
    restored = Reference.from_dict(state)
    with pytest.raises(ValueError, match="exact training and validation rows"):
        verify_reference(restored, split_posttraining(panel, 2020), role="A_reference")
    # A syntactically valid earlier date is not enough: it must be a source week.
    state = reference.to_dict()
    for candidate in state["selection"]["candidates"]:
        candidate["weekly_metrics"][0]["signal_session"] = "2016-12-29"
    _refresh_selected(state)
    restored = Reference.from_dict(state)
    with pytest.raises(ValueError, match="full source validation interval"):
        verify_reference(restored, split_posttraining(panel, 2020), role="A_reference")
    state = reference.to_dict()
    for candidate in state["selection"]["candidates"]:
        missing = next(row for row in candidate["weekly_metrics"] if row["missing_label_count"] > 0)
        missing["eligible_count"] -= 1
        missing["missing_label_count"] -= 1
    _refresh_selected(state)
    restored = Reference.from_dict(state)
    with pytest.raises(ValueError, match="sample evidence"):
        verify_reference(restored, split_posttraining(panel, 2020), role="A_reference")


@pytest.mark.parametrize("year", [2020, 2021, 2022, 2023, None])
def test_both_internal_splits_have_complete_row_membership_and_boundary_reasons(panel, year):
    split = split_posttraining(panel, year)
    membership = split.membership
    assert len(membership) == len(panel) and membership.row_id.is_unique
    for parent in ("a", "c_sup"):
        internal_year = split.metadata[parent + "_internal_validation_year"]
        cutoff = pd.Timestamp(f"{internal_year}-01-01", tz="America/New_York")
        end = pd.Timestamp(f"{internal_year+1}-01-01", tz="America/New_York")
        train = parent + "_internal_train"
        valid = parent + "_internal_validation"
        before = membership.entry_time.ge(pd.Timestamp("2016-01-01", tz="America/New_York")) & membership.entry_time.lt(cutoff)
        during = membership.entry_time.ge(cutoff) & membership.entry_time.lt(end)
        np.testing.assert_array_equal(membership[train + "_member"], before)
        np.testing.assert_array_equal(membership[valid + "_member"], during)
        crossing = before & membership.exit_time.ge(cutoff)
        assert crossing.any()
        assert not membership.loc[crossing, train + "_supervised_eligible"].any()
        assert membership.loc[crossing, train + "_exclusion_reason"].str.contains(
            "label_not_mature_before_internal_train_end").all()
        assert membership.loc[crossing, parent + "_supervised_eligible"].all()
        for role in (train, valid):
            for suffix in ("_member", "_label_available", "_supervised_eligible", "_rank_eligible", "_exclusion_reason"):
                assert role + suffix in membership
            assert split.metadata[role + "_rows"] == membership[role + "_member"].sum()
            assert split.metadata[role + "_supervised_rows"] == membership[role + "_supervised_eligible"].sum()
