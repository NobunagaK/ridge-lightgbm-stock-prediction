"""Portable fitted parameters plus frozen preprocessing; loading never fits a model."""

from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import re

from lightgbm import Booster, LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from stockrank.data import sha256_file, verify_snapshot
from stockrank.features import FEATURE_GROUPS
from stockrank.models import FittedModel, _features, _parameters, candidate_grid
from stockrank.preprocessing import FoldPreprocessor


_SCHEMA = "stockrank.fitted_model"
_DEPENDENCIES = ("numpy", "pandas", "scikit-learn", "lightgbm")
_FORMATS = {"ridge": ("ridge_coefficients_json", "ridge.json", "scikit-learn"),
            "lightgbm": ("lightgbm_native_text", "lightgbm.txt", "lightgbm")}
_NATIVE_ALIASES = {
    "boosting_type": "boosting", "colsample_bytree": "feature_fraction",
    "min_child_samples": "min_data_in_leaf", "min_child_weight": "min_sum_hessian_in_leaf",
    "min_split_gain": "min_gain_to_split", "random_state": "seed", "reg_alpha": "lambda_l1",
    "reg_lambda": "lambda_l2", "subsample": "bagging_fraction", "subsample_freq": "bagging_freq",
    "subsample_for_bin": "bin_construct_sample_cnt", "n_estimators": "num_iterations",
    "n_jobs": "num_threads",
}


def _json_text(value):
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Model state must contain only finite JSON values") from exc


def _read_json(path):
    def reject_constant(value):
        raise ValueError("Nonfinite JSON value: " + value)

    def unique_fields(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON field: " + key)
            result[key] = value
        return result

    with Path(path).open(encoding="utf-8") as stream:
        value = json.load(stream, parse_constant=reject_constant, object_pairs_hook=unique_fields)
    _json_text(value)  # A numeric literal such as 1e999 also overflows to infinity.
    return value


def _write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(_json_text(value) + "\n")


def _specification(specification):
    if not isinstance(specification, str) or re.fullmatch(r"[RL][123]", specification) is None:
        raise ValueError("Expected a specification R1/R2/R3 or L1/L2/L3")
    return ("ridge" if specification[0] == "R" else "lightgbm", "F" + specification[1])


def _candidate(model, candidate):
    if not isinstance(candidate, dict) or set(candidate) != {"candidate_id", "parameters"}:
        raise ValueError("Expected a registered candidate_id and parameters")
    parameters = _parameters(model, candidate["parameters"])
    expected = next(item for item in candidate_grid(model) if item["parameters"] == parameters)
    if candidate["candidate_id"] != expected["candidate_id"]:
        raise ValueError("Candidate ID and registered parameters disagree")
    return expected


def _expected_effective(model, candidate, n_train):
    parameters = candidate["parameters"]
    if model == "ridge":
        result = Ridge(alpha=n_train * parameters["lambda_normalized"],
                       fit_intercept=True, solver="svd").get_params(deep=False)
        result["lambda_normalized"] = parameters["lambda_normalized"]
        return result
    return LGBMRegressor(**parameters).get_params(deep=False)


def _check_effective(meta):
    effective = meta["effective_params"]
    if not isinstance(effective, dict):
        raise ValueError("Invalid effective model parameters")
    expected = _expected_effective(meta["model"], meta["candidate"], meta["n_train"])
    if meta["model"] == "lightgbm":
        if not isinstance(effective.get("booster_params"), dict):
            raise ValueError("Missing effective Booster parameters")
        effective = {key: value for key, value in effective.items() if key != "booster_params"}
    if _json_text(effective) != _json_text(expected):
        raise ValueError("Effective parameters disagree with the candidate or training row count")


def _check_metadata(meta):
    required = {"schema", "schema_version", "specification", "model", "feature_group", "feature_names",
                "n_train", "candidate", "effective_params", "library", "library_version", "dependencies",
                "version_policy", "input_space", "representation", "model_file", "preprocessor_file",
                "native_model"}
    if not isinstance(meta, dict) or set(meta) != required:
        raise ValueError("Incomplete or unexpected model metadata")
    if meta["schema"] != _SCHEMA or type(meta["schema_version"]) is not int or meta["schema_version"] != 1:
        raise ValueError("Unsupported model metadata schema")
    model, group = _specification(meta["specification"])
    representation, filename, library = _FORMATS[model]
    if (meta["model"] != model or meta["feature_group"] != group
            or meta["feature_names"] != list(FEATURE_GROUPS[group])
            or meta["representation"] != representation or meta["model_file"] != filename
            or meta["library"] != library or meta["preprocessor_file"] != "preprocessor.json"
            or meta["input_space"] != "raw_feature_columns"):
        raise ValueError("Inconsistent model type, representation, specification or feature schema")
    if type(meta["n_train"]) is not int or meta["n_train"] <= 0:
        raise ValueError("Model training row count must be a positive integer")
    if meta["version_policy"] != "exact_runtime_versions":
        raise ValueError("Unsupported dependency version policy")
    if meta["dependencies"] != {name: version(name) for name in _DEPENDENCIES}:
        raise ValueError("Unsupported dependency versions; use the model's locked environment")
    if meta["library_version"] != meta["dependencies"][library]:
        raise ValueError("Model library version disagrees with the recorded environment")
    if _json_text(_candidate(model, meta["candidate"])) != _json_text(meta["candidate"]):
        raise ValueError("Invalid registered model candidate")
    _check_effective(meta)
    if model == "ridge" and meta["native_model"] is not None:
        raise ValueError("Ridge metadata cannot describe a native tree model")


def _check_native(booster, meta):
    if booster.feature_name() != meta["feature_names"] or booster.num_feature() != len(meta["feature_names"]):
        raise ValueError("Native LightGBM feature names or order disagree with metadata")
    dump = booster.dump_model()
    _json_text(dump)
    if (dump["objective"] != "regression" or dump["num_class"] != 1
            or dump["num_tree_per_iteration"] != 1):
        raise ValueError("Expected a single-output regression Booster")
    expected_native = {"parameters": booster.params, "num_trees": booster.num_trees(),
                       "num_iterations": booster.current_iteration()}
    if _json_text(meta["native_model"]) != _json_text(expected_native):
        raise ValueError("Native LightGBM state disagrees with model metadata")
    if not 1 <= booster.current_iteration() <= meta["candidate"]["parameters"]["n_estimators"]:
        raise ValueError("Native LightGBM iteration count exceeds the registered budget")
    for tree in dump["tree_info"]:
        structure = tree["tree_structure"]
        if structure.get("internal_count", structure.get("leaf_count")) != meta["n_train"]:
            raise ValueError("Native LightGBM training row count disagrees with metadata")
    params = meta["effective_params"]
    for key, value in params.items():
        if key in {"class_weight", "importance_type", "booster_params"}:
            continue
        if booster.params.get(_NATIVE_ALIASES.get(key, key)) != value:
            raise ValueError("Native LightGBM parameters disagree with the registered candidate: " + key)
    expected_booster = {key: value for key, value in params.items()
                        if key not in {"class_weight", "importance_type", "n_estimators", "n_jobs", "booster_params"}}
    expected_booster.update(metric=["regression"], num_threads=params["n_jobs"], num_iterations=params["n_estimators"])
    if _json_text(params["booster_params"]) != _json_text(expected_booster):
        raise ValueError("Recorded fit-time Booster parameters are inconsistent")


def _ridge_state(state, names):
    if (not isinstance(state, dict)
            or set(state) != {"schema", "schema_version", "feature_names", "coef", "intercept"}
            or state["schema"] != "stockrank.ridge_coefficients"
            or type(state["schema_version"]) is not int or state["schema_version"] != 1
            or state["feature_names"] != names):
        raise ValueError("Unsupported Ridge state or feature order")
    if (not isinstance(state["coef"], list) or len(state["coef"]) != len(names)
            or any(type(value) not in {int, float} for value in state["coef"])
            or type(state["intercept"]) not in {int, float}):
        raise ValueError("Ridge coefficient dimension or numeric type is invalid")
    coef = np.asarray(state["coef"], dtype=np.float64)
    intercept = float(state["intercept"])
    if not np.isfinite(coef).all() or not np.isfinite(intercept):
        raise ValueError("Ridge coefficients and intercept must be finite")
    coef.setflags(write=False)
    return coef, intercept


def save_model(directory, fitted: FittedModel, preprocessor: FoldPreprocessor, *, specification, candidate) -> Path:
    """Save one fitted specification in a new directory; do not publish a six-model run."""
    model, group = _specification(specification)
    candidate = _candidate(model, candidate)
    if (not isinstance(fitted, FittedModel) or fitted.model != model
            or not isinstance(preprocessor, FoldPreprocessor)
            or fitted.feature_names != tuple(FEATURE_GROUPS[group])
            or fitted.feature_names != preprocessor.feature_names
            or fitted.n_train != preprocessor.training_rows):
        raise ValueError("Fitted model, specification and frozen preprocessing disagree")
    representation, filename, library = _FORMATS[model]
    meta = {
        "schema": _SCHEMA, "schema_version": 1, "specification": specification, "model": model,
        "feature_group": group, "feature_names": list(fitted.feature_names), "n_train": fitted.n_train,
        "candidate": candidate, "effective_params": deepcopy(fitted.effective_params),
        "library": library, "library_version": fitted.library_version,
        "dependencies": {name: version(name) for name in _DEPENDENCIES},
        "version_policy": "exact_runtime_versions", "input_space": "raw_feature_columns",
        "representation": representation, "model_file": filename,
        "preprocessor_file": "preprocessor.json", "native_model": None,
    }
    _check_metadata(meta)
    expected_type = Ridge if model == "ridge" else LGBMRegressor
    if (not isinstance(fitted.estimator, expected_type)
            or fitted.estimator.n_features_in_ != len(fitted.feature_names)
            or list(fitted.estimator.feature_names_in_) != list(fitted.feature_names)):
        raise ValueError("Estimator type or fitted feature schema is inconsistent")
    expected_params = {key: value for key, value in meta["effective_params"].items()
                       if key not in {"lambda_normalized", "booster_params"}}
    if _json_text(fitted.estimator.get_params(deep=False)) != _json_text(expected_params):
        raise ValueError("Estimator parameters changed after fitting")
    if model == "ridge":
        state = {"schema": "stockrank.ridge_coefficients", "schema_version": 1,
                 "feature_names": list(fitted.feature_names), "coef": fitted.estimator.coef_.tolist(),
                 "intercept": float(fitted.estimator.intercept_)}
        _ridge_state(state, meta["feature_names"])
    else:
        # Explicitly retain all actual trees; no validation/early-stopping choice is made here.
        native_text = fitted.estimator.booster_.model_to_string(num_iteration=-1)
        native = Booster(model_str=native_text)
        meta["native_model"] = {"parameters": native.params, "num_trees": native.num_trees(),
                                "num_iterations": native.current_iteration()}
        _check_native(native, meta)
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=False)
    _write_json(root / "model_meta.json", meta)
    _write_json(root / "preprocessor.json", preprocessor.to_dict())
    if model == "ridge":
        _write_json(root / filename, state)
    else:
        with (root / filename).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(native_text)
    _write_json(root / "manifest.json", {
        "schema": "stockrank.fitted_model_manifest", "schema_version": 1,
        "purpose": "fitted_model", "status": "completed", "model": model,
        "specification": specification,
        "files": {name: sha256_file(root / name) for name in ("model_meta.json", "preprocessor.json", filename)},
    })
    verify_model(root)
    return root


def _restore(directory):
    root = Path(directory).resolve()
    manifest = _read_json(root / "manifest.json")
    if (not isinstance(manifest, dict)
            or set(manifest) != {"schema", "schema_version", "purpose", "status", "model", "specification", "files"}
            or manifest["schema"] != "stockrank.fitted_model_manifest"
            or type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1
            or manifest["purpose"] != "fitted_model" or manifest["status"] != "completed"):
        raise ValueError("Unsupported or incomplete fitted-model manifest")
    model, _ = _specification(manifest["specification"])
    if manifest["model"] != model:
        raise ValueError("Manifest specification and model type disagree")
    names = {"model_meta.json", "preprocessor.json", _FORMATS[model][1]}
    if (not isinstance(manifest["files"], dict) or set(manifest["files"]) != names
            or any(not isinstance(h, str) or re.fullmatch(r"[0-9a-f]{64}", h) is None
                   for h in manifest["files"].values())):
        raise ValueError("Incomplete model artifact inventory or invalid digest")
    if any((root / name).is_symlink() for name in names | {"manifest.json"}):
        raise ValueError("Model artifacts must be regular retained files, not symbolic links")
    verify_snapshot(root)
    meta = _read_json(root / "model_meta.json")
    _check_metadata(meta)
    if meta["model"] != model or meta["specification"] != manifest["specification"]:
        raise ValueError("Model metadata and manifest disagree")
    processor = FoldPreprocessor.from_dict(_read_json(root / "preprocessor.json"))
    if list(processor.feature_names) != meta["feature_names"] or processor.training_rows != meta["n_train"]:
        raise ValueError("Frozen preprocessing disagrees with model feature order or training row count")
    if model == "ridge":
        coef, intercept = _ridge_state(_read_json(root / "ridge.json"), meta["feature_names"])
        booster = None
    else:
        text = (root / "lightgbm.txt").read_text(encoding="utf-8")
        if not text.startswith("tree\n"):
            raise ValueError("Expected LightGBM native tree text")
        try:
            booster = Booster(model_str=text)
            _check_native(booster, meta)
        except Exception as exc:
            raise ValueError("Invalid or inconsistent native LightGBM model: " + str(exc)) from exc
        coef, intercept = None, None
    return LoadedModel(meta, processor, coef, intercept, booster)


@dataclass(frozen=True)
class LoadedModel:
    """Prediction-only state; input is strictly ordered, unprocessed feature columns."""

    _metadata: dict
    preprocessor: FoldPreprocessor
    _coef: np.ndarray | None
    _intercept: float | None
    _booster: Booster | None

    @property
    def metadata(self):
        return deepcopy(self._metadata)

    @property
    def model(self):
        return self._metadata["model"]

    @property
    def feature_names(self):
        return self.preprocessor.feature_names

    @property
    def n_train(self):
        return self._metadata["n_train"]

    def predict(self, raw_feature_df: pd.DataFrame) -> np.ndarray:
        raw = _features(raw_feature_df, self.feature_names)
        transformed = self.preprocessor.transform(raw, model=self.model)
        if transformed.empty:
            return np.empty(0, dtype=np.float64)
        if self.model == "ridge":
            predictions = transformed.to_numpy(dtype=np.float64) @ self._coef + self._intercept
        else:
            predictions = self._booster.predict(transformed, num_threads=4, validate_features=True)
        result = np.asarray(predictions, dtype=np.float64)
        if result.shape != (len(raw),) or not np.isfinite(result).all():
            raise ValueError("Restored model returned invalid or nonfinite predictions")
        return result


def verify_model(directory) -> dict:
    """Verify parameter/schema/version consistency relative to the retained hash manifest."""
    return _restore(directory).metadata


def load_model(directory) -> LoadedModel:
    """Restore frozen parameters and preprocessing; never read labels or call fit."""
    return _restore(directory)
