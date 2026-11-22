"""Hand calculations and isolation checks for training-only preprocessing."""

from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from stockrank.preprocessing import FoldPreprocessor


def test_linear_quantiles_population_variance_and_model_specific_outputs():
    training = pd.DataFrame({"a": [0., 10., 20., 30., 40.], "b": [4., 3., 2., 1., 0.],
                             "label": [100., -100., np.nan, np.inf, -np.inf]})
    before = training.copy(deep=True)
    processor = FoldPreprocessor.fit(training, ("a", "b"))
    expected_clipped = np.array([[.4, 3.96], [10., 3.], [20., 2.], [30., 1.], [39.6, .04]])
    np.testing.assert_allclose(processor.lower, [.4, .04])
    np.testing.assert_allclose(processor.upper, [39.6, 3.96])
    np.testing.assert_allclose(processor.mean, [20., 2.])
    np.testing.assert_allclose(processor.variance, [193.664, 1.93664])
    lightgbm = processor.transform(training, model="lightgbm")
    ridge = processor.transform(training, model="ridge")
    np.testing.assert_allclose(lightgbm, expected_clipped)
    np.testing.assert_allclose(ridge, (expected_clipped - [20., 2.]) / np.sqrt([193.664, 1.93664]))
    np.testing.assert_allclose(ridge.to_numpy() * processor.scale + processor.mean, lightgbm)
    pd.testing.assert_frame_equal(training, before)
    assert list(ridge) == ["a", "b"]
    assert processor.training_rows == 5


def test_evaluation_extremes_never_refit_or_mutate_inputs():
    training = pd.DataFrame({"a": [0., 1., 2.], "b": [10., 20., 30.]})
    processor = FoldPreprocessor.fit(training, ("a", "b"))
    saved = deepcopy(processor.to_dict())
    evaluation = pd.DataFrame({"b": [1e8, -1e8], "label": [1., -1.], "a": [-1e8, 1e8]},
                              index=pd.Index(["second", "first"], name="row"))
    before = evaluation.copy(deep=True)
    actual = processor.transform(evaluation, model="lightgbm")
    np.testing.assert_allclose(actual, [[.02, 29.8], [1.98, 10.2]])
    pd.testing.assert_index_equal(actual.index, evaluation.index)
    assert list(actual) == ["a", "b"]
    for model in ("ridge", "lightgbm"):
        processor.transform(evaluation, model=model)
    assert processor.to_dict() == saved
    pd.testing.assert_frame_equal(evaluation, before)


def test_constant_and_near_constant_features_follow_training_rules():
    training = pd.DataFrame({"constant": [7.] * 10,
                             "near": 1e12 + np.arange(10) * np.spacing(1e12),
                             "ordinary": np.arange(10, dtype=float)})
    processor = FoldPreprocessor.fit(training, tuple(training.columns))
    clipped = processor.transform(training, model="lightgbm")
    expected = StandardScaler().fit_transform(clipped.to_numpy())
    np.testing.assert_allclose(processor.transform(training, model="ridge"), expected)
    state = processor.to_dict()
    assert state["constant_features"] == ["constant"]
    assert state["near_constant_features"] == ["near"]
    assert processor.scale[:2] == (1., 1.)
    evaluation = pd.DataFrame({"constant": [-100., 100.], "near": [0., 1e15], "ordinary": [0., 10.]})
    result = processor.transform(evaluation, model="ridge")
    assert result["constant"].eq(0).all()
    assert np.isfinite(result).all().all()


def test_json_roundtrip_is_exact_and_detached_from_saved_state():
    frame = pd.DataFrame({"b": [8., 3., 5.], "a": [-2., 0., 4.]})
    processor = FoldPreprocessor.fit(frame, ("a", "b"))
    state = json.loads(json.dumps(processor.to_dict(), allow_nan=False))
    restored = FoldPreprocessor.from_dict(state)
    assert restored.to_dict() == processor.to_dict()
    for model in ("ridge", "lightgbm"):
        pd.testing.assert_frame_equal(restored.transform(frame, model=model),
                                      processor.transform(frame, model=model), check_exact=True)
    state["mean"][0] = 1234.
    assert restored.to_dict() == processor.to_dict()


@pytest.mark.parametrize("key,value", [
    ("schema", "unknown"), ("schema_version", 2), ("schema_version", True),
    ("quantile_method", "nearest"),
    ("quantiles", [0., 1.]), ("training_rows", 0), ("training_rows", True),
    ("feature_names", ["a", "a"]), ("lower", [4., 0.]), ("upper", [np.inf, 4.]),
    ("mean", [np.nan, 2.]), ("mean", [100., 2.]), ("variance", [-1., 2.]),
    ("scale", [0., 1.]), ("scale", [100., 1.]), ("mean", [1.]),
    ("constant_features", ["a"]), ("near_constant_features", ["a"]),
    ("constant_policy", "drop"), ("variance_ddof", 1), ("variance_ddof", False),
    ("lower", [True, 0.]),
])
def test_rejects_invalid_saved_statistics(key, value):
    processor = FoldPreprocessor.fit(pd.DataFrame({"a": [0., 1., 2.], "b": [1., 2., 3.]}), ("a", "b"))
    state = processor.to_dict()
    state[key] = value
    with pytest.raises(ValueError):
        FoldPreprocessor.from_dict(state)


def test_impossible_variance_rejected_even_when_scale_matches():
    processor = FoldPreprocessor.fit(pd.DataFrame({"a": [0., 1., 2.]}), ("a",))
    state = processor.to_dict()
    state["variance"], state["scale"] = [100.], [10.]
    with pytest.raises(ValueError, match="range"):
        FoldPreprocessor.from_dict(state)


@pytest.mark.parametrize("names", [(), ("a", "a"), ("",), (3,), ["a"], ("missing",)])
def test_rejects_missing_or_invalid_feature_names(names):
    with pytest.raises(ValueError):
        FoldPreprocessor.fit(pd.DataFrame({"a": [1., 2.]}), names)


@pytest.mark.parametrize("values", [[np.nan, 1.], [np.inf, 1.], [-np.inf, 1.],
                                    ["1", "2"], [True, False], [1j, 2j]])
def test_rejects_nonfinite_and_nonreal_input(values):
    frame = pd.DataFrame({"a": values})
    with pytest.raises(ValueError):
        FoldPreprocessor.fit(frame, ("a",))
    processor = FoldPreprocessor.fit(pd.DataFrame({"a": [1., 2.]}), ("a",))
    with pytest.raises(ValueError):
        processor.transform(frame, model="ridge")


def test_empty_training_duplicate_columns_missing_state_and_invalid_model():
    empty = pd.DataFrame({"a": pd.Series(dtype=float)})
    with pytest.raises(ValueError, match="empty"):
        FoldPreprocessor.fit(empty, ("a",))
    with pytest.raises(ValueError, match="Duplicate"):
        FoldPreprocessor.fit(pd.DataFrame([[1., 2.]], columns=["a", "a"]), ("a",))
    processor = FoldPreprocessor.fit(pd.DataFrame({"a": [5.]}), ("a",))
    assert processor.transform(pd.DataFrame({"a": [0., 10.]}), model="ridge")["a"].eq(0).all()
    for model in ("ridge", "lightgbm"):
        pd.testing.assert_frame_equal(processor.transform(empty, model=model), empty)
    with pytest.raises(ValueError, match="model"):
        processor.transform(empty, model="unknown")
    with pytest.raises(ValueError, match="Missing"):
        processor.transform(pd.DataFrame({"b": [1.]}), model="ridge")
    for state in (None, {}, {**processor.to_dict(), "extra": 1}):
        with pytest.raises(ValueError):
            FoldPreprocessor.from_dict(state)
