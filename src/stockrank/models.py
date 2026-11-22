"""Fixed supervised model grids and feature-checked training/prediction APIs."""

from dataclasses import dataclass
from importlib.metadata import version
from itertools import product
import json
from numbers import Integral, Real

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


RIDGE_LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1., 10.)
_LIGHTGBM_FIXED = {
    "objective": "regression", "learning_rate": 0.05, "max_depth": -1,
    "reg_lambda": 1.0, "subsample": 1.0, "colsample_bytree": 1.0,
    "random_state": 42, "device_type": "cpu", "deterministic": True,
    "force_col_wise": True, "n_jobs": 4, "verbosity": -1,
}


def candidate_grid(model: str) -> list[dict]:
    """Return independent parameter dictionaries in the registered grid order."""
    if model == "ridge":
        parameters = [{"lambda_normalized": value} for value in RIDGE_LAMBDAS]
    elif model == "lightgbm":
        parameters = [{**_LIGHTGBM_FIXED, "num_leaves": leaves, "min_child_samples": minimum,
                       "n_estimators": trees}
                      for leaves, minimum, trees in product((7, 15), (50, 200), (100, 300))]
    else:
        raise ValueError("model must be 'ridge' or 'lightgbm'")
    return [{"candidate_id": f"{model}_{index:02d}", "parameters": values}
            for index, values in enumerate(parameters, 1)]


def _same_parameter(value, expected) -> bool:
    if isinstance(expected, bool):
        return isinstance(value, (bool, np.bool_)) and bool(value) == expected
    if isinstance(expected, int):
        return (not isinstance(value, (bool, np.bool_))
                and isinstance(value, Integral) and int(value) == expected)
    if isinstance(expected, float):
        return (not isinstance(value, (bool, np.bool_)) and isinstance(value, Real)
                and np.isfinite(value) and float(value) == expected)
    return isinstance(value, str) and value == expected


def _parameters(model: str, parameters: dict) -> dict:
    grid = candidate_grid(model)
    if isinstance(parameters, dict):
        for candidate in grid:
            expected = candidate["parameters"]
            if (parameters.keys() == expected.keys()
                    and all(_same_parameter(parameters[key], value) for key, value in expected.items())):
                return expected.copy()
    raise ValueError(f"Parameters must exactly match one registered {model} candidate")


def _features(frame: pd.DataFrame, names: tuple[str, ...] | None = None) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Features must be supplied as a DataFrame")
    actual = tuple(frame.columns)
    if (not actual or not frame.columns.is_unique
            or any(not isinstance(name, str) or not name.strip() for name in actual)):
        raise ValueError("Feature names must be nonempty unique strings")
    if names is not None and actual != names:
        raise ValueError("Feature names and order must exactly match the fitted model")
    for dtype in frame.dtypes:
        if (not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
                or pd.api.types.is_complex_dtype(dtype)):
            raise ValueError("Features must contain real numeric values")
    values = frame.to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError("Features must be finite; missing values cannot be imputed here")
    return pd.DataFrame(values, index=frame.index.copy(), columns=list(actual))


def _labels(labels: pd.Series, features: pd.DataFrame) -> np.ndarray:
    if not isinstance(labels, pd.Series):
        raise ValueError("Training labels must be a Series")
    if not labels.index.equals(features.index):
        raise ValueError("Training feature and label indices must match in order")
    if (not pd.api.types.is_numeric_dtype(labels.dtype) or pd.api.types.is_bool_dtype(labels.dtype)
            or pd.api.types.is_complex_dtype(labels.dtype)):
        raise ValueError("Training labels must contain real numeric values")
    values = labels.to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError("Training labels must be finite")
    return values


@dataclass(frozen=True)
class FittedModel:
    """A supervised estimator with its fixed feature schema and provenance."""

    model: str
    estimator: Ridge | LGBMRegressor
    feature_names: tuple[str, ...]
    n_train: int
    effective_params: dict
    library_version: str

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Predict in input-row order; an empty, correctly shaped frame is valid."""
        features = _features(x, self.feature_names)
        if features.empty:
            return np.empty(0, dtype=np.float64)
        predictions = np.asarray(self.estimator.predict(features), dtype=np.float64)
        if predictions.shape != (len(features),) or not np.isfinite(predictions).all():
            raise ValueError("Model returned invalid or nonfinite predictions")
        return predictions


def fit_model(model: str, parameters: dict, x_train: pd.DataFrame,
              y_train: pd.Series) -> FittedModel:
    """Fit only supplied training rows; no validation or early-stopping inputs."""
    selected = _parameters(model, parameters)
    features = _features(x_train)
    if features.empty:
        raise ValueError("Cannot fit a model on empty training data")
    labels = _labels(y_train, features)
    if model == "ridge":
        # sklearn minimizes summed squared loss; the protocol uses its mean.
        estimator = Ridge(alpha=len(features) * selected["lambda_normalized"],
                          fit_intercept=True, solver="svd")
        package = "scikit-learn"
    else:
        estimator = LGBMRegressor(**selected)
        package = "lightgbm"
    estimator.fit(features, labels)
    effective = estimator.get_params(deep=False)
    if model == "ridge":
        if not np.isfinite(estimator.coef_).all() or not np.isfinite(estimator.intercept_):
            raise ValueError("Ridge returned nonfinite fitted coefficients")
        effective["lambda_normalized"] = selected["lambda_normalized"]
    else:
        effective["booster_params"] = estimator.booster_.params.copy()
    # Fail explicitly if a future library returns nonserializable parameter state.
    effective = json.loads(json.dumps(effective, allow_nan=False))
    return FittedModel(model, estimator, tuple(features.columns), len(features),
                       effective, version(package))
