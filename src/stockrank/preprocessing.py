"""Frozen, training-only clipping and model-specific feature transforms."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


_SCHEMA = "stockrank.fold_preprocessor"
_CONSTANT_POLICY = "zero_variance_to_zero; sklearn_float64_error_bound_scale_one"
_VECTOR_FIELDS = ("lower", "upper", "mean", "variance", "scale")


def _check_names(names: tuple[str, ...]) -> None:
    if (not isinstance(names, tuple) or not names
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Feature names must be a nonempty tuple of unique strings")


def _matrix(frame: pd.DataFrame, names: tuple[str, ...]) -> np.ndarray:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Features must be supplied as a DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("Duplicate DataFrame columns are ambiguous")
    missing = set(names) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    selected = frame.loc[:, list(names)]
    for dtype in selected.dtypes:
        if (not pd.api.types.is_numeric_dtype(dtype)
                or pd.api.types.is_bool_dtype(dtype)
                or pd.api.types.is_complex_dtype(dtype)):
            raise ValueError("Feature columns must contain real numeric values")
    values = selected.to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError("Features must be finite; missing values cannot be imputed here")
    return values


def _constant_mask(variance: np.ndarray, mean: np.ndarray, rows: int) -> np.ndarray:
    # Match StandardScaler's float64 variance-error bound, not an arbitrary epsilon.
    eps = np.finfo(np.float64).eps
    with np.errstate(over="ignore"):
        bound = rows * eps * variance + (rows * mean * eps) ** 2
    return variance <= bound


@dataclass(frozen=True)
class FoldPreprocessor:
    """Statistics fitted on eligible training rows; no labels or evaluation fitting."""

    feature_names: tuple[str, ...]
    training_rows: int
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    mean: tuple[float, ...]
    variance: tuple[float, ...]
    scale: tuple[float, ...]

    def __post_init__(self) -> None:
        _check_names(self.feature_names)
        if type(self.training_rows) is not int or self.training_rows <= 0:
            raise ValueError("training_rows must be a positive integer")
        arrays = {}
        for name in _VECTOR_FIELDS:
            values = getattr(self, name)
            if (not isinstance(values, tuple) or len(values) != len(self.feature_names)
                    or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                           for value in values)):
                raise ValueError(f"Invalid {name} feature statistics")
            arrays[name] = np.asarray(values, dtype=np.float64)
            if not np.isfinite(arrays[name]).all():
                raise ValueError(f"Nonfinite {name} feature statistics")
        lower, upper = arrays["lower"], arrays["upper"]
        mean, variance, scale = arrays["mean"], arrays["variance"], arrays["scale"]
        if np.any(lower > upper) or np.any(variance < 0) or np.any(scale <= 0):
            raise ValueError("Invalid clipping bounds, variance, or scale")
        tolerance = np.maximum(1., np.maximum(np.abs(lower), np.abs(upper))) * 1e-12
        if np.any(mean < lower - tolerance) or np.any(mean > upper + tolerance):
            raise ValueError("Training means must lie within clipping bounds")
        if np.any((lower == upper) & (variance != 0)):
            raise ValueError("Constant clipped features must have zero variance")
        with np.errstate(over="ignore"):
            maximum_variance = ((upper - lower) / 2) ** 2
        variance_tolerance = np.maximum(1., maximum_variance) * 1e-12
        if np.any(variance > maximum_variance + variance_tolerance):
            raise ValueError("Variance exceeds the possible clipped training range")
        if self.training_rows == 1 and np.any(variance != 0):
            raise ValueError("A single training row cannot have nonzero variance")
        expected_scale = np.sqrt(variance)
        expected_scale[_constant_mask(variance, mean, self.training_rows)] = 1.
        if not np.allclose(scale, expected_scale, rtol=1e-12, atol=0):
            raise ValueError("Scale does not match the StandardScaler variance rule")

    @classmethod
    def fit(cls, training: pd.DataFrame, feature_names: tuple[str, ...]) -> "FoldPreprocessor":
        """Fit 1%/99% linear quantiles, then StandardScaler on clipped training."""
        _check_names(feature_names)
        values = _matrix(training, feature_names)
        if not len(values):
            raise ValueError("Cannot fit preprocessing on empty training data")
        lower, upper = np.quantile(values, [.01, .99], axis=0, method="linear")
        clipped = np.clip(values, lower, upper)
        scaler = StandardScaler().fit(clipped)
        return cls(feature_names, len(values), tuple(map(float, lower)),
                   tuple(map(float, upper)), tuple(map(float, scaler.mean_)),
                   tuple(map(float, scaler.var_)), tuple(map(float, scaler.scale_)))

    def transform(self, frame: pd.DataFrame, *, model: str) -> pd.DataFrame:
        """Return feature-only columns in fitted order without modifying inputs."""
        if model not in ("ridge", "lightgbm"):
            raise ValueError("model must be 'ridge' or 'lightgbm'")
        values = np.clip(_matrix(frame, self.feature_names), self.lower, self.upper)
        if model == "ridge" and len(values):
            # Rebuild the fitted transformer from immutable statistics; never refit it.
            scaler = StandardScaler()
            scaler.mean_ = np.asarray(self.mean)
            scaler.var_ = np.asarray(self.variance)
            scaler.scale_ = np.asarray(self.scale)
            scaler.n_samples_seen_ = self.training_rows
            scaler.n_features_in_ = len(self.feature_names)
            values = scaler.transform(values)
            values[:, np.asarray(self.variance) == 0] = 0.
        if not np.isfinite(values).all():
            raise ValueError("Feature transformation produced nonfinite values")
        return pd.DataFrame(values, index=frame.index.copy(), columns=list(self.feature_names))

    def to_dict(self) -> dict:
        """Return JSON-safe state, including the training-only constant policy."""
        variance, mean = np.asarray(self.variance), np.asarray(self.mean)
        near_constant = _constant_mask(variance, mean, self.training_rows) & (variance != 0)
        return {
            "schema": _SCHEMA,
            "schema_version": 1,
            "feature_names": list(self.feature_names),
            "training_rows": self.training_rows,
            "quantiles": [.01, .99],
            "quantile_method": "linear",
            "scaler": "sklearn.preprocessing.StandardScaler",
            "variance_ddof": 0,
            "constant_policy": _CONSTANT_POLICY,
            "constant_features": [name for name, var in zip(self.feature_names, variance) if var == 0],
            "near_constant_features": [name for name, near in zip(self.feature_names, near_constant) if near],
            **{name: [float(value) for value in getattr(self, name)] for name in _VECTOR_FIELDS},
        }

    @classmethod
    def from_dict(cls, state: dict) -> "FoldPreprocessor":
        """Validate saved statistics and restore without accessing training data."""
        if not isinstance(state, dict):
            raise ValueError("Preprocessor state must be a dictionary")
        expected = {
            "schema": _SCHEMA, "schema_version": 1, "quantiles": [.01, .99],
            "quantile_method": "linear", "scaler": "sklearn.preprocessing.StandardScaler",
            "variance_ddof": 0, "constant_policy": _CONSTANT_POLICY,
        }
        if (any(state.get(key) != value for key, value in expected.items())
                or type(state.get("schema_version")) is not int
                or type(state.get("variance_ddof")) is not int):
            raise ValueError("Unsupported preprocessing schema or policy")
        required = set(expected) | set(_VECTOR_FIELDS) | {
            "feature_names", "training_rows", "constant_features", "near_constant_features"}
        if set(state) != required:
            raise ValueError("Incomplete or unexpected preprocessing state fields")
        if (not isinstance(state["feature_names"], list)
                or any(not isinstance(state[name], list) for name in _VECTOR_FIELDS)):
            raise ValueError("Saved feature names and statistics must be lists")
        result = cls(tuple(state["feature_names"]), state["training_rows"],
                     *(tuple(state[name]) for name in _VECTOR_FIELDS))
        restored = result.to_dict()
        for key in ("constant_features", "near_constant_features"):
            if state[key] != restored[key]:
                raise ValueError(f"Invalid {key} metadata")
        return result
