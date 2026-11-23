"""Full raw-input restoration, schema failures and single-model artifact boundaries."""

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from stockrank.features import FEATURE_GROUPS
from stockrank.models import candidate_grid, fit_model
from stockrank.persistence import load_model, save_model, verify_model
from stockrank.preprocessing import FoldPreprocessor


@pytest.fixture(scope="module", params=("ridge", "lightgbm"))
def artifact(request, tmp_path_factory):
    model = request.param
    rng = np.random.default_rng(918)
    names = FEATURE_GROUPS["F1"]
    train = pd.DataFrame(rng.normal(size=(240, 4)), columns=names)
    train[names[-1]] = 7.0  # A saved zero-variance rule must survive process boundaries.
    label = .03 * train[names[0]] - .02 * train[names[1]] + .01 * train[names[2]] ** 2
    raw = pd.DataFrame(rng.normal(size=(17, 4)), columns=names)
    raw.loc[0, names[0]] = 999.0
    raw.loc[1, names[1]] = -999.0
    raw[names[-1]] = -100.0
    raw.index = ["row-" + str(i) for i in range(len(raw))]
    processor = FoldPreprocessor.fit(train, names)
    candidate = candidate_grid(model)[3 if model == "ridge" else 0]
    fitted = fit_model(model, candidate["parameters"], processor.transform(train, model=model), label)
    expected = fitted.predict(processor.transform(raw, model=model))
    root = tmp_path_factory.mktemp("saved-model") / "artifact"
    save_model(root, fitted, processor, specification="R1" if model == "ridge" else "L1", candidate=candidate)
    return {"root": root, "model": model, "raw": raw, "expected": expected,
            "processor": processor, "fitted": fitted, "candidate": candidate}


def forbidden(*args, **kwargs):
    pytest.fail("Restoring a model must never fit an estimator or preprocessor")


def copied(artifact, tmp_path):
    return Path(shutil.copytree(artifact["root"], tmp_path / "artifact"))


def rewrite(root, filename, change):
    path = root / filename
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value), encoding="utf-8")
    rehash(root, filename)


def rehash(root, filename):
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"][filename] = hashlib.sha256((root / filename).read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_saved_model_replays_frozen_raw_input_without_fit(artifact, monkeypatch):
    monkeypatch.setattr(FoldPreprocessor, "fit", forbidden)
    monkeypatch.setattr(StandardScaler, "fit", forbidden)
    monkeypatch.setattr(Ridge, "fit", forbidden)
    monkeypatch.setattr(LGBMRegressor, "fit", forbidden)
    loaded = load_model(artifact["root"])
    tolerance = 1e-12 if artifact["model"] == "ridge" else 1e-10
    raw_before = artifact["raw"].copy(deep=True)
    actual = loaded.predict(artifact["raw"])
    assert actual.shape == artifact["expected"].shape and np.isfinite(actual).all()
    np.testing.assert_allclose(actual, artifact["expected"], rtol=tolerance, atol=tolerance, equal_nan=False)
    pd.testing.assert_frame_equal(raw_before, artifact["raw"])
    assert loaded.preprocessor == artifact["processor"]
    assert loaded.feature_names == FEATURE_GROUPS["F1"] and loaded.n_train == 240
    assert loaded.model == artifact["model"]
    assert loaded.predict(raw_before.iloc[:0]).shape == (0,)
    np.testing.assert_allclose(loaded.predict(raw_before.iloc[::-1]), actual[::-1],
                               rtol=tolerance, atol=tolerance, equal_nan=False)
    metadata = loaded.metadata
    metadata["model"] = "changed caller copy"
    assert loaded.model == artifact["model"]


def test_cross_process_reload_uses_full_raw_input_chain(artifact, tmp_path):
    input_path, output_path = tmp_path / "raw.json", tmp_path / "predictions.json"
    input_path.write_text(json.dumps({"columns": list(artifact["raw"].columns),
                                     "values": artifact["raw"].to_numpy().tolist()}))
    script = """
import json, sys
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor
from stockrank.preprocessing import FoldPreprocessor
from stockrank.persistence import load_model
def forbidden(*a, **kw):
    raise AssertionError('load/predict must not fit')
Ridge.fit = StandardScaler.fit = LGBMRegressor.fit = FoldPreprocessor.fit = forbidden
raw = json.load(open(sys.argv[2]))
frame = pd.DataFrame(raw['values'], columns=raw['columns'])
predictions = load_model(sys.argv[1]).predict(frame)
with open(sys.argv[3], 'w') as stream:
    json.dump(predictions.tolist(), stream, allow_nan=False)
"""
    result = subprocess.run([sys.executable, "-c", script, str(artifact["root"]), str(input_path), str(output_path)],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    actual = np.asarray(json.loads(output_path.read_text()), dtype=np.float64)
    tolerance = 1e-12 if artifact["model"] == "ridge" else 1e-10
    assert actual.shape == artifact["expected"].shape and np.isfinite(actual).all()
    np.testing.assert_allclose(actual, artifact["expected"], rtol=tolerance, atol=tolerance, equal_nan=False)


@pytest.mark.parametrize("problem", ("reorder", "missing", "extra", "duplicate", "nan", "inf", "bool", "complex", "text"))
def test_raw_schema_is_rejected_before_preprocessing(artifact, monkeypatch, problem):
    loaded = load_model(artifact["root"])
    raw = artifact["raw"].copy()
    first = raw.columns[0]
    if problem == "reorder":
        raw = raw[raw.columns[::-1]]
    elif problem == "missing":
        raw = raw.drop(columns=first)
    elif problem == "extra":
        raw["label"] = 0.
    elif problem == "duplicate":
        raw.columns = [first] * len(raw.columns)
    elif problem in {"nan", "inf"}:
        raw.loc[raw.index[0], first] = np.nan if problem == "nan" else np.inf
    elif problem == "bool":
        raw[first] = True
    elif problem == "complex":
        raw[first] = raw[first].astype(complex) + 1j
    else:
        raw[first] = "not a number"
    monkeypatch.setattr(FoldPreprocessor, "transform", forbidden)
    with pytest.raises(ValueError):
        loaded.predict(raw)


def test_existing_target_is_not_overwritten(artifact):
    manifest_before = (artifact["root"] / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        save_model(artifact["root"], artifact["fitted"], artifact["processor"],
                   specification="R1" if artifact["model"] == "ridge" else "L1", candidate=artifact["candidate"])
    assert (artifact["root"] / "manifest.json").read_bytes() == manifest_before


def test_save_rejects_wrong_preprocessing(artifact, tmp_path):
    processor = replace(artifact["processor"], training_rows=241)
    with pytest.raises(ValueError, match="preprocessing"):
        save_model(tmp_path / "bad", artifact["fitted"], processor,
                   specification="R1" if artifact["model"] == "ridge" else "L1", candidate=artifact["candidate"])
    assert not (tmp_path / "bad").exists()


def test_save_rejects_estimator_parameters_changed_after_fitting(artifact, tmp_path):
    fitted = deepcopy(artifact["fitted"])
    fitted.estimator.set_params(**({"alpha": 999.} if fitted.model == "ridge" else {"reg_lambda": 999.}))
    with pytest.raises(ValueError, match="parameters changed"):
        save_model(tmp_path / "bad", fitted, artifact["processor"],
                   specification="R1" if fitted.model == "ridge" else "L1", candidate=artifact["candidate"])
    assert not (tmp_path / "bad").exists()


def test_changed_artifact_fails_hash_verification(artifact, tmp_path):
    root = copied(artifact, tmp_path)
    with (root / "model_meta.json").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="SHA-256"):
        load_model(root)


@pytest.mark.parametrize("problem", ("version", "library", "schema", "model", "representation", "candidate",
                                    "row_count", "feature_order", "nan", "extra"))
def test_resigned_but_inconsistent_metadata_is_rejected(artifact, tmp_path, problem):
    root = copied(artifact, tmp_path)
    def change(meta):
        if problem == "version":
            meta["dependencies"]["numpy"] = "0.0.0"
        elif problem == "library":
            meta["library_version"] = "0.0.0"
        elif problem == "schema":
            meta["schema_version"] = True
        elif problem == "model":
            meta["model"] = "lightgbm" if meta["model"] == "ridge" else "ridge"
        elif problem == "representation":
            meta["representation"] = "pickle"
        elif problem == "candidate":
            meta["candidate"]["candidate_id"] = "unknown"
        elif problem == "row_count":
            meta["n_train"] = True
        elif problem == "feature_order":
            meta["feature_names"].reverse()
        elif problem == "nan":
            meta["effective_params"]["invalid"] = float("nan")
        else:
            meta["unregistered_field"] = 1
    rewrite(root, "model_meta.json", change)
    with pytest.raises(ValueError):
        verify_model(root)


def test_preprocessor_training_count_is_bound_to_model(artifact, tmp_path):
    root = copied(artifact, tmp_path)
    rewrite(root, "preprocessor.json", lambda state: state.update(training_rows=241))
    with pytest.raises(ValueError, match="preprocessing disagrees"):
        load_model(root)


@pytest.mark.parametrize("problem", ("missing_file", "incomplete_status", "missing_inventory", "path_escape", "wrong_type"))
def test_incomplete_and_wrong_type_packages_are_not_models(artifact, tmp_path, problem):
    root = copied(artifact, tmp_path)
    manifest = json.loads((root / "manifest.json").read_text())
    if problem == "missing_file":
        (root / "preprocessor.json").unlink()
    elif problem == "incomplete_status":
        manifest["status"] = "failed"
    elif problem == "missing_inventory":
        manifest["files"].pop("preprocessor.json")
    elif problem == "path_escape":
        manifest["files"]["../outside.json"] = "0" * 64
    else:
        manifest["model"] = "lightgbm" if artifact["model"] == "ridge" else "ridge"
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_model(root)


@pytest.mark.parametrize("problem", ("dimension", "intercept_bool", "infinite_literal", "duplicate_field"))
def test_ridge_parameter_values_have_strict_shapes_and_json(artifact, tmp_path, problem):
    if artifact["model"] != "ridge":
        pytest.skip("Ridge representation only")
    root = copied(artifact, tmp_path)
    if problem == "dimension":
        rewrite(root, "ridge.json", lambda state: state["coef"].pop())
    elif problem == "intercept_bool":
        rewrite(root, "ridge.json", lambda state: state.update(intercept=True))
    elif problem == "infinite_literal":
        path = root / "ridge.json"
        state = json.loads(path.read_text())
        state["intercept"] = "TOO_LARGE"
        path.write_text(json.dumps(state).replace('"TOO_LARGE"', "1e999"))
        rehash(root, "ridge.json")
    else:
        path = root / "ridge.json"
        path.write_text(path.read_text().rstrip()[:-1] + ', "intercept": 0.0}')
        rehash(root, "ridge.json")
    with pytest.raises(ValueError):
        load_model(root)


@pytest.mark.parametrize("problem", ("feature_order", "native_count", "candidate_parameter"))
def test_native_lightgbm_contents_must_match_metadata(artifact, tmp_path, problem):
    if artifact["model"] != "lightgbm":
        pytest.skip("LightGBM representation only")
    root = copied(artifact, tmp_path)
    if problem == "feature_order":
        path = root / "lightgbm.txt"
        original = "feature_names=" + " ".join(FEATURE_GROUPS["F1"])
        path.write_text(path.read_text().replace(original, "feature_names=" + " ".join(FEATURE_GROUPS["F1"][::-1])))
        rehash(root, "lightgbm.txt")
    elif problem == "native_count":
        rewrite(root, "model_meta.json", lambda meta: meta["native_model"].update(num_trees=1))
    else:
        def change(meta):
            meta["effective_params"]["reg_lambda"] = 2.0
        rewrite(root, "model_meta.json", change)
    with pytest.raises(ValueError):
        load_model(root)


def test_export_permissions_leave_directories_traversable(artifact):
    if os.name == "posix":
        assert artifact["root"].stat().st_mode & 0o100
    assert not list(artifact["root"].glob("*.pkl"))
    metadata = verify_model(artifact["root"])
    assert metadata["version_policy"] == "exact_runtime_versions"
