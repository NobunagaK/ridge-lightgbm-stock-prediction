"""Synthetic fits verify normalized Ridge and the fixed deterministic tree API."""

from importlib.metadata import version
import json

import numpy as np
import pandas as pd
import pytest

from stockrank.models import candidate_grid, fit_model


def training_data():
    x = pd.DataFrame({"first": [1., 2., 3., 4., 6.], "second": [1., 0., 3., 2., 5.]})
    y = pd.Series([1., 4., 2., 5., 7.], name="label")
    return x, y


def test_registered_grids_are_fixed_and_independent():
    ridge, trees = candidate_grid("ridge"), candidate_grid("lightgbm")
    assert [entry["candidate_id"] for entry in ridge] == [f"ridge_{i:02d}" for i in range(1, 9)]
    assert [entry["parameters"]["lambda_normalized"] for entry in ridge] == [
        1e-6, 1e-5, 1e-4, 1e-3, 1e-2, .1, 1., 10.]
    assert [entry["candidate_id"] for entry in trees] == [f"lightgbm_{i:02d}" for i in range(1, 9)]
    assert [(p["parameters"]["num_leaves"], p["parameters"]["min_child_samples"],
             p["parameters"]["n_estimators"]) for p in trees] == [
        (7, 50, 100), (7, 50, 300), (7, 200, 100), (7, 200, 300),
        (15, 50, 100), (15, 50, 300), (15, 200, 100), (15, 200, 300)]
    for entry in trees:
        p = entry["parameters"]
        assert p["objective"] == "regression" and p["learning_rate"] == .05
        assert p["max_depth"] == -1 and p["reg_lambda"] == 1.
        assert p["subsample"] == p["colsample_bytree"] == 1.
        assert p["device_type"] == "cpu" and p["n_jobs"] == 4 and p["random_state"] == 42
        assert p["deterministic"] is True and p["force_col_wise"] is True
        assert "early_stopping_rounds" not in p and not p.get("force_row_wise", False)
    trees[0]["parameters"]["n_jobs"] = 99
    assert candidate_grid("lightgbm")[0]["parameters"]["n_jobs"] == 4
    assert trees[1]["parameters"]["n_jobs"] == 4


def test_ridge_matches_centered_closed_form_with_unpenalized_intercept():
    x, y = training_data()
    regularization = .1
    fitted = fit_model("ridge", {"lambda_normalized": regularization}, x, y)
    centered_x = x.to_numpy() - x.mean().to_numpy()
    centered_y = y.to_numpy() - y.mean()
    beta = np.linalg.solve(centered_x.T @ centered_x + len(x) * regularization * np.eye(2),
                           centered_x.T @ centered_y)
    intercept = y.mean() - x.mean().to_numpy() @ beta
    np.testing.assert_allclose(fitted.estimator.coef_, beta, atol=1e-12, rtol=1e-12)
    assert fitted.estimator.intercept_ == pytest.approx(intercept, abs=1e-12)
    np.testing.assert_allclose(fitted.predict(x), intercept + x.to_numpy() @ beta, atol=1e-12)
    assert fitted.feature_names == ("first", "second") and fitted.n_train == len(x)
    assert fitted.effective_params["alpha"] == len(x) * regularization
    assert fitted.effective_params["lambda_normalized"] == regularization
    assert fitted.effective_params["fit_intercept"] is True
    assert fitted.effective_params["solver"] == "svd"
    assert fitted.library_version == version("scikit-learn")
    json.dumps(fitted.effective_params, allow_nan=False)
    pd.testing.assert_frame_equal(x, training_data()[0])
    pd.testing.assert_series_equal(y, training_data()[1])


def test_repeating_rows_preserves_mean_loss_regularization():
    x, y = training_data()
    p = {"lambda_normalized": 1.}
    original = fit_model("ridge", p, x, y)
    repeated = fit_model("ridge", p, pd.concat([x] * 3, ignore_index=True),
                         pd.concat([y] * 3, ignore_index=True))
    assert repeated.n_train == 3 * original.n_train
    assert repeated.effective_params["alpha"] == 3 * original.effective_params["alpha"]
    np.testing.assert_allclose(original.predict(x), repeated.predict(x), atol=1e-12, rtol=1e-12)


def test_real_lightgbm_fit_is_reproducible_and_uses_no_validation(monkeypatch):
    from stockrank import models
    rng = np.random.default_rng(318)
    x = pd.DataFrame(rng.normal(size=(800, 3)), columns=["a", "b", "c"])
    y = pd.Series(.02 * (x.a > 0) + .01 * x.b)
    original_fit = models.LGBMRegressor.fit
    calls = []

    def checked_fit(self, features, labels, **kwargs):
        assert kwargs == {}
        calls.append(len(features))
        return original_fit(self, features, labels)

    monkeypatch.setattr(models.LGBMRegressor, "fit", checked_fit)
    p = candidate_grid("lightgbm")[0]["parameters"]
    first, second = fit_model("lightgbm", p, x, y), fit_model("lightgbm", p, x, y)
    predictions = first.predict(x)
    assert calls == [800, 800]
    assert np.mean((predictions - y.to_numpy()) ** 2) < .1 * np.var(y.to_numpy())
    np.testing.assert_array_equal(predictions, second.predict(x))
    assert first.library_version == version("lightgbm") and first.n_train == 800
    assert first.effective_params["n_jobs"] == 4
    assert first.effective_params["random_state"] == 42
    assert first.effective_params["booster_params"]["num_iterations"] == 100
    assert first.effective_params["booster_params"]["device_type"] == "cpu"
    json.dumps(first.effective_params, allow_nan=False)


@pytest.mark.parametrize("change", ["reverse", "missing", "extra", "duplicate", "nonstring", "blank"])
def test_prediction_rejects_feature_schema_mismatch(change):
    x, y = training_data()
    fitted = fit_model("ridge", candidate_grid("ridge")[0]["parameters"], x, y)
    if change == "reverse":
        x = x[["second", "first"]]
    elif change == "missing":
        x = x[["first"]]
    elif change == "extra":
        x = x.assign(third=1.)
    elif change == "duplicate":
        x.columns = ["first", "first"]
    elif change == "nonstring":
        x.columns = ["first", 1]
    else:
        x.columns = ["first", ""]
    with pytest.raises(ValueError, match="Feature names"):
        fitted.predict(x)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, "number", True, 1 + 2j])
def test_nonfinite_and_nonreal_features_are_rejected(bad):
    x, y = training_data()
    fitted = fit_model("ridge", {"lambda_normalized": .1}, x, y)
    invalid = x.copy()
    if isinstance(bad, (str, bool, complex)):
        invalid["first"] = [bad] * len(x)
    else:
        invalid.loc[0, "first"] = bad
    for operation in (lambda: fitted.predict(invalid),
                      lambda: fit_model("ridge", {"lambda_normalized": .1}, invalid, y)):
        with pytest.raises(ValueError, match="Features must"):
            operation()


@pytest.mark.parametrize("bad", [np.nan, np.inf, "number", True, 1 + 2j])
def test_nonfinite_and_nonreal_labels_are_rejected(bad):
    x, y = training_data()
    if isinstance(bad, (str, bool, complex)):
        y = pd.Series([bad] * len(x))
    else:
        y.iloc[0] = bad
    with pytest.raises(ValueError, match="Training labels must"):
        fit_model("ridge", {"lambda_normalized": .1}, x, y)


def test_label_alignment_and_container_types_are_checked():
    x, y = training_data()
    p = {"lambda_normalized": .1}
    with pytest.raises(ValueError, match="indices must match"):
        fit_model("ridge", p, x, y.iloc[::-1])
    with pytest.raises(ValueError, match="indices must match"):
        fit_model("ridge", p, x, y.iloc[:-1])
    with pytest.raises(ValueError, match="Series"):
        fit_model("ridge", p, x, y.to_numpy())
    with pytest.raises(ValueError, match="DataFrame"):
        fit_model("ridge", p, x.to_numpy(), y)
    with pytest.raises(ValueError, match="empty"):
        fit_model("ridge", p, x.iloc[:0], y.iloc[:0])
    fitted = fit_model("ridge", p, x, y)
    assert fitted.predict(x.iloc[:0]).shape == (0,)


@pytest.mark.parametrize("parameters", [
    {}, {"lambda_normalized": .005}, {"lambda_normalized": 0}, {"lambda_normalized": True},
    {"lambda_normalized": np.nan}, {"alpha": .1},
    {"lambda_normalized": .1, "fit_intercept": False},
])
def test_ridge_rejects_unregistered_candidates(parameters):
    x, y = training_data()
    with pytest.raises(ValueError, match="registered ridge candidate"):
        fit_model("ridge", parameters, x, y)


@pytest.mark.parametrize("name,value", [
    ("num_leaves", 9), ("min_child_samples", 50.0), ("n_estimators", 99),
    ("device_type", "gpu"), ("deterministic", 1), ("n_jobs", -1),
    ("early_stopping_rounds", 10), ("random_state", 43), ("learning_rate", .1),
])
def test_lightgbm_rejects_grid_overrides_or_early_stopping(name, value):
    x, y = training_data()
    p = candidate_grid("lightgbm")[0]["parameters"]
    p[name] = value
    with pytest.raises(ValueError, match="registered lightgbm candidate"):
        fit_model("lightgbm", p, x, y)


def test_unknown_model_and_invalid_backend_output_are_explicit(monkeypatch):
    x, y = training_data()
    with pytest.raises(ValueError, match="model must be"):
        candidate_grid("ridge-regression")
    fitted = fit_model("ridge", {"lambda_normalized": .1}, x, y)
    monkeypatch.setattr(fitted.estimator, "predict", lambda features: np.full(len(features), np.nan))
    with pytest.raises(ValueError, match="invalid or nonfinite predictions"):
        fitted.predict(x)
