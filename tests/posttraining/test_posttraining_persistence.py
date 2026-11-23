"""Frozen raw-feature inference and policy-package provenance, using synthetic data."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from test_initialization import panel, reference
from stockrank.features import FEATURES
from stockrank.posttraining.initialization import fit_supervised_control
from stockrank.posttraining.persistence import load_policy, save_policy, verify_policy
from stockrank.posttraining.splits import split_posttraining
from stockrank.posttraining.trainer import CurveConfig, load_checkpoint
from stockrank.preprocessing import FoldPreprocessor


def metadata(method="E-PG"):
    control = method in {"C-FROZEN", "C-SUP"}
    return {"purpose": "teaching", "method": method, "seed": None if control else 42,
            "config": None if control else CurveConfig(method, .003, .1, 2, (1, 2), purpose="teaching").to_dict(),
            "budget": {"training_steps": 0 if control else 1,
                       "training_reward_calls": 0 if control else 64, "training_pair_evals": 0},
            "synthetic": True, "source_note": "Independent synthetic package mechanism check"}


def rewrite(path, value, *, rehash=True):
    path.chmod(0o644)
    path.write_text(json.dumps(value, allow_nan=False) + "\n")
    if rehash:
        manifest_path = path.parent / "manifest.json"
        manifest_path.chmod(0o644)
        manifest = json.loads(manifest_path.read_text())
        manifest["files"][path.name] = sha256(path.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))


def test_policy_roundtrip_scores_return_units_and_no_refit(reference, panel, tmp_path, monkeypatch):
    policy = reference.policy.with_theta(reference.policy.theta + .01)
    package = save_policy(tmp_path / "policy", reference, policy, metadata())
    raw = panel.loc[panel.eligible, list(FEATURES)].iloc[:15].copy()
    transformed = reference.preprocessor.transform(raw, model="ridge").to_numpy()
    expected_scores = transformed @ policy.theta + policy.b0 / policy.d0
    monkeypatch.setattr(FoldPreprocessor, "fit", classmethod(lambda *a, **k: pytest.fail("Loading must not fit")))
    restored = load_policy(package)
    np.testing.assert_allclose(restored.predict_scores(raw), expected_scores, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(restored.predict_returns(raw), expected_scores * policy.d0, atol=1e-12, rtol=1e-12)
    assert restored.feature_names == FEATURES
    assert restored.metadata["synthetic"] is True
    changed = restored.metadata
    changed["method"] = "changed"
    assert restored.metadata["method"] == "E-PG"
    manifest = verify_policy(package)
    assert manifest["purpose"] == "posttraining_policy" and manifest["status"] == "completed"
    assert set(manifest["files"]) == {"reference.json", "policy.json", "metadata.json"}
    assert not any(name in manifest for name in ("adam", "rng_states"))
    assert all(not (p.stat().st_mode & 0o222) for p in package.iterdir())
    assert restored.predict_scores(raw.iloc[:0]).shape == (0,)
    with pytest.raises(FileExistsError):
        save_policy(package, reference, policy, metadata())
    with pytest.raises(ValueError, match="checkpoint"):
        load_checkpoint(package / "manifest.json")


def test_fresh_process_has_identical_saved_function(reference, panel, tmp_path):
    package = save_policy(tmp_path / "policy", reference, reference.policy, metadata("C-FROZEN"))
    raw = panel.loc[panel.eligible, list(FEATURES)].iloc[:7].copy()
    raw_path = tmp_path / "raw.json"
    raw_path.write_text(json.dumps({"columns": list(raw.columns), "values": raw.to_numpy().tolist()}))
    script = """import json,sys,pandas as pd
from stockrank.posttraining.persistence import load_policy
raw=json.load(open(sys.argv[2]))
frame=pd.DataFrame(raw['values'],columns=raw['columns'])
model=load_policy(sys.argv[1])
print(json.dumps({'scores':model.predict_scores(frame).tolist(),'returns':model.predict_returns(frame).tolist()},allow_nan=False))
"""
    result = subprocess.run([sys.executable, "-c", script, str(package), str(raw_path)],
                            text=True, capture_output=True, check=True, timeout=60)
    values = json.loads(result.stdout)
    restored = load_policy(package)
    np.testing.assert_allclose(values["scores"], restored.predict_scores(raw), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(values["returns"], restored.predict_returns(raw), atol=1e-12, rtol=1e-12)


def test_prediction_package_does_not_bind_training_cpu_or_threads(reference, panel, tmp_path, monkeypatch):
    from stockrank.posttraining import trainer
    package = save_policy(tmp_path / "portable", reference, reference.policy, metadata("C-FROZEN"))
    raw = panel.loc[panel.eligible, list(FEATURES)].iloc[:7].copy()
    expected = load_policy(package).predict_returns(raw)
    monkeypatch.setenv("OMP_NUM_THREADS", "999999")
    monkeypatch.setattr(trainer.platform, "machine", lambda: "different-synthetic-machine")
    observed = load_policy(package).predict_returns(raw)
    np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=1e-12)
    assert "runtime_provenance" not in verify_policy(package)


def test_raw_schema_is_checked_before_frozen_transformation(reference, panel, tmp_path, monkeypatch):
    package = save_policy(tmp_path / "policy", reference, reference.policy, metadata("C-FROZEN"))
    restored = load_policy(package)
    raw = panel.loc[panel.eligible, list(FEATURES)].iloc[:3].copy()
    monkeypatch.setattr(FoldPreprocessor, "transform", lambda *a, **k: pytest.fail("Invalid schema reached preprocessing"))
    for bad in (raw.iloc[:, ::-1], raw.drop(columns="ret_20"), raw.assign(extra=0.), raw.rename(columns={"ret_1": "unknown"})):
        with pytest.raises(ValueError, match="Feature names and order"):
            restored.predict_returns(bad)
    bad = raw.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        restored.predict_scores(bad)
    bad = raw.copy()
    bad["ret_1"] = True
    with pytest.raises(ValueError, match="real numeric"):
        restored.predict_scores(bad)


def test_csup_saves_its_own_reference_intercept_and_a_preprocessing(reference, panel, tmp_path):
    supervised = fit_supervised_control(split_posttraining(panel, 2020), reference)
    package = save_policy(tmp_path / "csup", supervised, supervised.policy, metadata("C-SUP"))
    loaded = load_policy(package)
    assert loaded.reference.metadata["role"] == "C_SUP"
    assert loaded.reference.preprocessor.to_dict() == reference.preprocessor.to_dict()
    assert loaded.policy.b0 == supervised.policy.b0
    with pytest.raises(ValueError, match="own reference"):
        save_policy(tmp_path / "wrong", reference, reference.policy, metadata("C-SUP"))


@pytest.mark.parametrize("field,value", [("d0", .9), ("b0", .8), ("sigma", .5)])
def test_current_policy_cannot_change_frozen_reference(reference, tmp_path, field, value):
    from stockrank.posttraining.policy import LinearPolicy
    state = reference.policy.to_dict()
    state[field] = value
    changed = LinearPolicy.from_dict(state)
    with pytest.raises(ValueError, match="frozen reference"):
        save_policy(tmp_path / field, reference, changed, metadata())


def test_modified_bytes_are_detected(reference, tmp_path):
    package = save_policy(tmp_path / "policy", reference, reference.policy, metadata("C-FROZEN"))
    policy_path = package / "policy.json"
    saved = json.loads(policy_path.read_text())
    saved["theta"][0] += 1
    rewrite(policy_path, saved, rehash=False)
    with pytest.raises(ValueError, match="SHA-256"):
        verify_policy(package)


def test_rehashed_inconsistent_metadata_or_reference_is_still_rejected(reference, tmp_path):
    package = save_policy(tmp_path / "policy", reference, reference.policy, metadata("C-FROZEN"))
    path = package / "policy.json"
    changed = json.loads(path.read_text())
    changed["theta0"][0] += .5
    rewrite(path, changed)
    with pytest.raises(ValueError, match="frozen reference"):
        load_policy(package)


def test_version_change_extra_files_symlinks_and_nonfinite_json_rejected(reference, tmp_path):
    package = save_policy(tmp_path / "version", reference, reference.policy, metadata("C-FROZEN"))
    path = package / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["versions"]["numpy"] = "0.0.0"
    rewrite(path, manifest, rehash=False)
    with pytest.raises(ValueError, match="version mismatch"):
        load_policy(package)

    package = save_policy(tmp_path / "extra", reference, reference.policy, metadata("C-FROZEN"))
    (package / "unexpected.txt").write_text("not in inventory")
    with pytest.raises(ValueError, match="unregistered"):
        verify_policy(package)

    package = save_policy(tmp_path / "link", reference, reference.policy, metadata("C-FROZEN"))
    target = tmp_path / "saved-policy.json"
    target.write_bytes((package / "policy.json").read_bytes())
    (package / "policy.json").unlink()
    (package / "policy.json").symlink_to(target)
    with pytest.raises(ValueError, match="ordinary"):
        load_policy(package)

    package = save_policy(tmp_path / "nan", reference, reference.policy, metadata("C-FROZEN"))
    (package / "manifest.json").chmod(0o644)
    (package / "manifest.json").write_text('{"schema": NaN}')
    with pytest.raises(ValueError, match="Nonfinite"):
        load_policy(package)


def test_policy_metadata_has_explicit_training_scope_and_costs(reference, tmp_path):
    for bad in ({}, metadata() | {"budget": {"training_steps": 1}},
                metadata() | {"purpose": "formal-looking-example"},
                metadata() | {"budget": {"training_steps": 1, "training_reward_calls": 63, "training_pair_evals": 0}},
                metadata("C-FROZEN") | {"seed": 42}):
        with pytest.raises(ValueError):
            save_policy(tmp_path / "invalid", reference, reference.policy, bad)
        assert not (tmp_path / "invalid").exists()
