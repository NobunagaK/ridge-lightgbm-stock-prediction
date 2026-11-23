"""Offline development folds and persisted training-only preprocessing."""

from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd

from stockrank.data import _json, sha256_file, verify_snapshot
from stockrank.features import FEATURE_GROUPS
from stockrank.panel import (SOURCE_MANIFEST_NAME, panel_provenance,
                            retained_panel_provenance)
from stockrank.preprocessing import FoldPreprocessor
from stockrank.splits import load_panel, split_panel

VALIDATION_YEARS = (2020, 2021, 2022, 2023)


@dataclass
class PreparedFold:
    """Original rows retain labels/missingness; matrices contain features only."""

    train: pd.DataFrame
    validation: pd.DataFrame
    x_train: pd.DataFrame
    x_validation: pd.DataFrame
    preprocessor: FoldPreprocessor
    metadata: dict


def _directory(year):
    if type(year) is not int or year not in VALIDATION_YEARS:
        raise ValueError("Development validation year must be one of 2020–2023")
    return f"V{year - 2019}"


def prepare_folds(panel_path, output_dir="data/folds") -> Path:
    """Prepare all four development folds; no acquisition, model fit or scoring."""
    source, output_dir = Path(panel_path).resolve(), Path(output_dir).resolve()
    manifest = panel_provenance(source)
    if "panel.csv" not in manifest["files"] or manifest.get("audit", {}).get("status") != "checks_passed":
        raise ValueError("Fold preparation requires a checks-passed, hashed development panel")
    expected_groups = {key: list(names) for key, names in FEATURE_GROUPS.items()}
    if manifest.get("feature_groups") != expected_groups:
        raise ValueError("Panel feature groups differ from the fixed research protocol")
    if output_dir.is_relative_to(source):
        raise ValueError("Fold outputs must be outside the immutable source panel")
    panel = load_panel(source / "panel.csv")
    if len(panel) != manifest["audit"].get("rows"):
        raise ValueError("Panel row count differs from its audited manifest")

    # Validate all folds before creating an output; validation never fits a scaler.
    prepared = {}
    for year in VALIDATION_YEARS:
        split = split_panel(panel, year)
        if split.train.empty or split.validation.empty:
            raise ValueError(f"V{year - 2019} requires nonempty training and validation signals")
        processors = {group: FoldPreprocessor.fit(split.train, names)
                      for group, names in FEATURE_GROUPS.items()}
        prepared[year] = (split, processors)

    now = datetime.now(timezone.utc)
    output = output_dir / (now.strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    # One retained input copy makes offline loading independent of old absolute paths.
    (output / "panel.csv").write_bytes((source / "panel.csv").read_bytes())
    (output / "source_panel_manifest.json").write_bytes((source / "manifest.json").read_bytes())
    if SOURCE_MANIFEST_NAME in manifest["files"]:
        (output / SOURCE_MANIFEST_NAME).write_bytes((source / SOURCE_MANIFEST_NAME).read_bytes())
    summaries = {}
    for year, (split, processors) in prepared.items():
        directory = output / _directory(year)
        directory.mkdir()
        split.assignments.to_csv(directory / "membership.csv", index=False, lineterminator="\n")
        _json(directory / "split.json", split.metadata)
        for group, processor in processors.items():
            _json(directory / f"{group}_preprocessor.json", processor.to_dict())
        summaries[str(year)] = split.metadata
    _json(output / "summary.json", summaries)
    result = {
        "schema_version": 1, "purpose": "development_folds", "created_utc": now.isoformat(),
        "validation_years": list(VALIDATION_YEARS), "feature_groups": expected_groups,
        "source_panel_manifest_sha256": sha256_file(source / "manifest.json"),
        "source_panel_csv_sha256": sha256_file(source / "panel.csv"),
        "universe_sha256": manifest.get("universe_sha256"),
        "source_sha256": {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
        "models_trained": False, "holdout_accessed": False,
        "files": {p.relative_to(output).as_posix(): sha256_file(p)
                  for p in sorted(output.rglob("*")) if p.is_file()},
    }
    _json(output / "manifest.json", result)
    for path in output.rglob("*"):
        if path.is_file():
            path.chmod(0o444)
    return output


def verify_folds(path) -> dict:
    """Check artifact hashes and required schema without touching market services."""
    root = Path(path)
    manifest = verify_snapshot(root)
    expected_groups = {key: list(names) for key, names in FEATURE_GROUPS.items()}
    if (manifest.get("purpose") != "development_folds"
            or manifest.get("validation_years") != list(VALIDATION_YEARS)
            or manifest.get("feature_groups") != expected_groups):
        raise ValueError("Not a supported four-fold development artifact")
    required = {"panel.csv", "source_panel_manifest.json", "summary.json"}
    for year in VALIDATION_YEARS:
        directory = _directory(year)
        required.update({f"{directory}/membership.csv", f"{directory}/split.json"})
        required.update(f"{directory}/{group}_preprocessor.json" for group in FEATURE_GROUPS)
    if not required.issubset(manifest["files"]):
        raise ValueError("Incomplete development fold manifest")
    for name, key in (("panel.csv", "source_panel_csv_sha256"),
                      ("source_panel_manifest.json", "source_panel_manifest_sha256")):
        if manifest["files"][name] != manifest.get(key):
            raise ValueError(f"Source provenance mismatch: {name}")
    source = json.loads((root / "source_panel_manifest.json").read_text())
    retained_panel_provenance(root, manifest, source)
    return manifest


def load_fold(path, validation_year, feature_group="F3", *, model="ridge") -> PreparedFold:
    """Load frozen preprocessing; never refit it while constructing predictions."""
    directory_name = _directory(validation_year)
    if feature_group not in FEATURE_GROUPS or model not in {"ridge", "lightgbm"}:
        raise ValueError("Expected F1/F2/F3 and ridge/lightgbm")
    root = Path(path)
    verify_folds(root)
    split = split_panel(load_panel(root / "panel.csv"), validation_year)
    directory = root / directory_name
    # Detect incompatible split semantics instead of silently reassigning old rows.
    if split.assignments.to_csv(index=False, lineterminator="\n") != (directory / "membership.csv").read_text():
        raise ValueError("Stored fold membership differs from the current time-boundary rules")
    metadata = json.loads((directory / "split.json").read_text())
    if metadata != split.metadata:
        raise ValueError("Stored split metadata differs from the current time-boundary rules")
    state = json.loads((directory / f"{feature_group}_preprocessor.json").read_text())
    processor = FoldPreprocessor.from_dict(state)
    if (tuple(state["feature_names"]) != tuple(FEATURE_GROUPS[feature_group])
            or state["training_rows"] != len(split.train)):
        raise ValueError("Preprocessor feature order or training row count differs from the fold")
    return PreparedFold(split.train, split.validation,
                        processor.transform(split.train, model=model),
                        processor.transform(split.validation, model=model), processor, metadata)
