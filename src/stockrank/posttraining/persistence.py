"""Prediction-only policy packages, separate from mutable training checkpoints."""

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys

import numpy as np

from stockrank.features import FEATURES
from stockrank.models import _features
from stockrank.posttraining.initialization import Reference
from stockrank.posttraining.policy import LinearPolicy
from stockrank.posttraining.trainer import CurveConfig


_SCHEMA = "stockrank.posttraining_policy_package"
_FILES = {"reference.json", "policy.json", "metadata.json"}
_METHODS = {"C-FROZEN", "C-SUP", "C-RANK", "E-PG", "E-SPSA"}


def _text(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False) + "\n"


def _read(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate policy-package JSON field")
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError("Nonfinite policy-package value: " + value)

    if path.is_symlink() or not path.is_file():
        raise ValueError("Policy packages require ordinary retained files, not links")
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=pairs, parse_constant=nonfinite)
    _text(value)
    return value


def _versions():
    return {"python": sys.version.split()[0],
            **{name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")}}


def _metadata(value):
    if not isinstance(value, dict) or not {"purpose", "method", "seed", "config", "budget"}.issubset(value):
        raise ValueError("Policy metadata requires purpose, method, seed, config and budget")
    metadata = deepcopy(value)
    _text(metadata)
    if metadata["purpose"] not in {"research", "ablation", "teaching"} or metadata["method"] not in _METHODS:
        raise ValueError("Unknown policy method or experiment purpose")
    seed, budget = metadata["seed"], metadata["budget"]
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("Policy seed must be a nonnegative integer or None for a control")
    if not isinstance(budget, dict):
        raise ValueError("Policy budget must be an explicit ledger")
    for name in ("training_steps", "training_reward_calls", "training_pair_evals"):
        if type(budget.get(name)) is not int or budget[name] < 0:
            raise ValueError("Policy budget requires nonnegative integer training costs")
    controls = metadata["method"] in {"C-FROZEN", "C-SUP"}
    if controls:
        if metadata["config"] is not None or seed is not None or any(budget[k] for k in (
                "training_steps", "training_reward_calls", "training_pair_evals")):
            raise ValueError("Unupdated controls have no post-training curve or reward budget")
    else:
        config = CurveConfig.from_dict(metadata["config"])
        if (config.method != metadata["method"] or config.purpose != metadata["purpose"] or seed is None
                or budget["training_steps"] > config.max_steps):
            raise ValueError("Policy metadata disagrees with its curve configuration")
        calls = config.batch_size * config.samples * (
            2 * config.directions if config.method == "E-SPSA" else 1)
        expected = 0 if config.method == "C-RANK" else budget["training_steps"] * calls
        if budget["training_reward_calls"] != expected:
            raise ValueError("Policy reward count differs from its completed-update budget")
    return metadata


def _compatible(reference, policy, metadata):
    if not isinstance(reference, Reference) or not isinstance(policy, LinearPolicy):
        raise ValueError("Expected Reference and LinearPolicy")
    if (reference.preprocessor.feature_names != FEATURES or policy.theta.shape != (len(FEATURES),)
            or not np.array_equal(policy.theta0, reference.policy.theta0)
            or any(getattr(policy, name) != getattr(reference.policy, name) for name in ("b0", "d0", "sigma"))):
        raise ValueError("Current policy changed its frozen reference, scale or feature schema")
    if metadata["method"] in {"C-FROZEN", "C-SUP"} and not np.array_equal(policy.theta, reference.policy.theta):
        raise ValueError("A control policy must retain its own unupdated reference coefficients")
    expected_role = "C_SUP" if metadata["method"] == "C-SUP" else "A_reference"
    if reference.metadata.get("role") != expected_role:
        raise ValueError("C-SUP must use its own reference; other policies use A initialization")


def save_policy(path, reference, policy, metadata) -> Path:
    """Save a new immutable-by-permission package; no optimizer/RNG state is stored."""
    # Revalidate mutable nested provenance before publishing any files.
    if not isinstance(reference, Reference):
        raise ValueError("Expected a Reference with frozen preprocessing")
    checked_reference = Reference.from_dict(reference.to_dict())
    checked_metadata = _metadata(metadata)
    _compatible(checked_reference, policy, checked_metadata)
    destination = Path(path)
    if destination.is_symlink():
        raise ValueError("Policy output cannot be a symbolic link")
    destination.mkdir(parents=True, exist_ok=False)
    saved = {"reference.json": checked_reference.to_dict(), "policy.json": policy.to_dict(),
             "metadata.json": checked_metadata}
    for name, value in saved.items():
        with (destination / name).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(_text(value))
    manifest = {
        "schema": _SCHEMA, "schema_version": 1, "purpose": "posttraining_policy",
        "status": "completed", "input_space": "raw_F3_feature_columns", "dtype": "float64",
        "experiment_purpose": checked_metadata["purpose"], "method": checked_metadata["method"],
        "feature_names": list(FEATURES), "version_policy": "exact_runtime_versions", "versions": _versions(),
        "files": {name: sha256((destination / name).read_bytes()).hexdigest() for name in sorted(_FILES)},
    }
    (destination / "manifest.json").write_text(_text(manifest), encoding="utf-8")
    for file in destination.iterdir():
        if file.is_file():
            file.chmod(0o444)
    return destination


@dataclass(frozen=True)
class LoadedPolicy:
    """A frozen predictor that internally transforms strictly ordered raw features."""

    reference: Reference
    policy: LinearPolicy
    _metadata: dict

    @property
    def feature_names(self):
        return self.reference.preprocessor.feature_names

    @property
    def metadata(self):
        return deepcopy(self._metadata)

    def _transform(self, raw):
        checked = _features(raw, self.feature_names)
        return self.reference.preprocessor.transform(checked, model="ridge").to_numpy(dtype=np.float64)

    def predict_scores(self, raw):
        return self.policy.scores(self._transform(raw))

    def predict_returns(self, raw):
        return self.policy.predict_returns(self._transform(raw))


def _load(path):
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Policy package must be an ordinary retained directory")
    manifest = _read(root / "manifest.json")
    fields = {"schema", "schema_version", "purpose", "status", "input_space", "dtype", "experiment_purpose",
              "method", "feature_names", "version_policy", "versions", "files"}
    if (not isinstance(manifest, dict) or set(manifest) != fields or manifest["schema"] != _SCHEMA
            or type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1
            or manifest["purpose"] != "posttraining_policy" or manifest["status"] != "completed"
            or manifest["input_space"] != "raw_F3_feature_columns" or manifest["dtype"] != "float64"
            or manifest["feature_names"] != list(FEATURES) or manifest["version_policy"] != "exact_runtime_versions"
            or manifest["versions"] != _versions()):
        raise ValueError("Unsupported policy package or runtime version mismatch")
    if not isinstance(manifest["files"], dict) or set(manifest["files"]) != _FILES:
        raise ValueError("Incomplete or unexpected policy file inventory")
    if {entry.name for entry in root.iterdir()} != _FILES | {"manifest.json"}:
        raise ValueError("Policy directory contains missing or unregistered files")
    for name, digest in manifest["files"].items():
        file = root / name
        if file.is_symlink() or not file.is_file():
            raise ValueError("Policy packages require ordinary files, not links")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("Invalid policy file digest")
        if sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError("Policy file SHA-256 mismatch: " + name)
    reference = Reference.from_dict(_read(root / "reference.json"))
    policy = LinearPolicy.from_dict(_read(root / "policy.json"))
    metadata = _metadata(_read(root / "metadata.json"))
    if metadata["method"] != manifest["method"] or metadata["purpose"] != manifest["experiment_purpose"]:
        raise ValueError("Policy metadata disagrees with package manifest")
    _compatible(reference, policy, metadata)
    return manifest, LoadedPolicy(reference, policy, metadata)


def load_policy(path) -> LoadedPolicy:
    """Load saved parameters and preprocessing only; never fit or restore a trainer."""
    return _load(path)[1]


def verify_policy(path) -> dict:
    """Check schema, versions, file hashes and frozen-reference consistency."""
    return _load(path)[0]
