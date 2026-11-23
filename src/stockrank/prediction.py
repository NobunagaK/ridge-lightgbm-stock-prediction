"""Development-only frozen inference with identical row keys for eight specifications."""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np
import pandas as pd

from stockrank.baselines import baseline_policy, predict_baseline
from stockrank.data import _json, sha256_file, verify_snapshot
from stockrank.features import FEATURE_GROUPS
from stockrank.final_fit import SPECIFICATIONS, verify_final_models
from stockrank.panel import (SOURCE_MANIFEST_NAME, panel_provenance,
                            retained_panel_provenance)
from stockrank.persistence import load_model
from stockrank.splits import load_panel


PREDICTION_SPECIFICATIONS = (*SPECIFICATIONS, "B0", "B1")
OUTPUT_COLUMNS = ["row_id", "specification", "prediction", "eligible", "status"]


def predict_panel(models_dir, panel_dir, output_dir="artifacts/predictions", *, specifications=None) -> Path:
    """Infer on a verified development panel, retaining ineligible and unlabelled rows.

    This entry point checks dated panel metadata before loading models. The lower
    level raw-feature predictor cannot identify a calendar period from values alone.
    No metrics are calculated and no fit or preprocessing fit occurs here.
    """
    models, source, destination = (Path(p).resolve() for p in (models_dir, panel_dir, output_dir))
    specs = list(PREDICTION_SPECIFICATIONS if specifications is None else specifications)
    if (not specs or any(not isinstance(s, str) or s not in PREDICTION_SPECIFICATIONS for s in specs)
            or len(specs) != len(set(specs))):
        raise ValueError("Specify distinct R1/R2/R3/L1/L2/L3/B0/B1 prediction specifications")
    if destination.is_relative_to(source) or destination.is_relative_to(models):
        raise ValueError("Prediction output must be outside the immutable panel and model inputs")
    panel_manifest = panel_provenance(source)
    if (panel_manifest.get("audit", {}).get("status") != "checks_passed"
            or "panel.csv" not in panel_manifest["files"]
            or panel_manifest.get("feature_groups") != {k: list(v) for k, v in FEATURE_GROUPS.items()}):
        raise ValueError("Predictions require an audited development panel")
    # load_panel rejects holdout prices and entries, even if hashes have been rebuilt.
    panel = load_panel(source / "panel.csv")
    if panel_manifest["audit"].get("rows") != len(panel):
        raise ValueError("Prediction source panel row count disagrees with its audit")
    if verify_final_models(models)["status"] != "completed":
        raise ValueError("Predictions require a completed six-model artifact")
    frames, policies = [], {}
    for spec in specs:
        if spec in {"B0", "B1"}:
            frame = predict_baseline(panel, spec)
            policies[spec] = baseline_policy(spec)
        else:
            restored = load_model(models / "models" / spec)
            scores = np.full(len(panel), np.nan)
            eligible = panel.eligible.to_numpy(dtype=bool)
            raw = panel.loc[panel.eligible, list(FEATURE_GROUPS["F" + spec[1:]])]
            if eligible.any():
                scores[eligible] = restored.predict(raw)
            frame = pd.DataFrame({
                "row_id": panel.row_id.to_numpy(), "specification": spec,
                "prediction": scores, "eligible": eligible,
                "status": np.where(eligible, "ok", "signal_ineligible"),
            })
            policies[spec] = {"allowed_metrics": ["mse", "rank_ic"], "uses_preprocessing": True}
        frames.append(frame)

    output = destination / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8])
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "panel.csv", inputs / "panel.csv")
    shutil.copyfile(source / "manifest.json", inputs / "source_panel_manifest.json")
    if SOURCE_MANIFEST_NAME in panel_manifest["files"]:
        shutil.copyfile(source / SOURCE_MANIFEST_NAME, inputs / SOURCE_MANIFEST_NAME)
    shutil.copyfile(models / "manifest.json", inputs / "source_model_manifest.json")
    pd.concat(frames, ignore_index=True).to_csv(output / "predictions.csv", index=False,
                                              float_format="%.17g", lineterminator="\n")
    _json(output / "policies.json", policies)
    _json(output / "manifest.json", {
        "schema_version": 1, "purpose": "development_predictions", "status": "completed",
        "holdout_accessed": False, "models_fitted": False, "metrics_computed": False,
        "specifications": specs, "panel_rows": len(panel), "prediction_rows": len(panel) * len(specs),
        "source_panel_manifest_sha256": sha256_file(source / "manifest.json"),
        "source_model_manifest_sha256": sha256_file(models / "manifest.json"),
        "files": {p.relative_to(output).as_posix(): sha256_file(p)
                  for p in sorted(output.rglob("*")) if p.is_file()},
    })
    for path in output.rglob("*"):
        if path.is_file():
            path.chmod(0o444)
    return output


def verify_predictions(path) -> dict:
    """Check retained row alignment and integrity, without fitting or scoring."""
    root = Path(path)
    manifest = verify_snapshot(root)
    required = {"predictions.csv", "policies.json", "inputs/panel.csv",
                "inputs/source_panel_manifest.json", "inputs/source_model_manifest.json"}
    optional = {"inputs/" + SOURCE_MANIFEST_NAME}
    if (manifest.get("purpose") != "development_predictions" or manifest.get("status") != "completed"
            or any(manifest.get(k) is not False for k in ("holdout_accessed", "models_fitted", "metrics_computed"))
            or not required.issubset(manifest["files"])
            or not set(manifest["files"]).issubset(required | optional)):
        raise ValueError("Not a complete development prediction artifact")
    for kind in ("panel", "model"):
        if sha256_file(root / "inputs" / f"source_{kind}_manifest.json") != manifest.get(f"source_{kind}_manifest_sha256"):
            raise ValueError("Prediction input manifest hash mismatch")
    source = json.loads((root / "inputs/source_panel_manifest.json").read_text())
    if (source.get("purpose") != "development_panel" or source.get("audit", {}).get("status") != "checks_passed"
            or source.get("files", {}).get("panel.csv") != sha256_file(root / "inputs/panel.csv")):
        raise ValueError("Prediction source panel provenance mismatch")
    retained_panel_provenance(root, manifest, source, prefix="inputs/")
    panel = load_panel(root / "inputs/panel.csv")
    model_source = json.loads((root / "inputs/source_model_manifest.json").read_text())
    if (model_source.get("purpose") != "final_models" or model_source.get("status") != "completed"
            or model_source.get("final_models_fitted") is not True
            or model_source.get("holdout_accessed") is not False):
        raise ValueError("Prediction source must be a completed final-model artifact")
    if (source.get("feature_groups") != {k: list(v) for k, v in FEATURE_GROUPS.items()}
            or source["audit"].get("rows") != len(panel)):
        raise ValueError("Prediction source panel schema or row count mismatch")
    specs = manifest.get("specifications")
    if (not isinstance(specs, list) or not specs or any(s not in PREDICTION_SPECIFICATIONS for s in specs)
            or len(specs) != len(set(specs))):
        raise ValueError("Invalid prediction specifications")
    policies = json.loads((root / "policies.json").read_text())
    expected_policies = {s: (baseline_policy(s) if s in {"B0", "B1"} else
                            {"allowed_metrics": ["mse", "rank_ic"], "uses_preprocessing": True}) for s in specs}
    if policies != expected_policies:
        raise ValueError("Prediction metric policies differ from registered specifications")
    frame = pd.read_csv(root / "predictions.csv", converters={"prediction": lambda v: float(v or "nan")})
    if (list(frame.columns) != OUTPUT_COLUMNS or len(frame) != len(panel) * len(specs)
            or manifest.get("panel_rows") != len(panel) or manifest.get("prediction_rows") != len(frame)):
        raise ValueError("Prediction columns or row counts disagree")
    for i, spec in enumerate(specs):
        part = frame.iloc[i * len(panel):(i + 1) * len(panel)]
        eligible = panel.eligible.to_numpy(dtype=bool)
        scores = part.prediction.to_numpy(dtype=float)
        if (part.row_id.tolist() != panel.row_id.tolist() or not part.specification.eq(spec).all()
                or not np.array_equal(part.eligible.to_numpy(), eligible)
                or not np.array_equal(part.status.to_numpy(), np.where(eligible, "ok", "signal_ineligible"))
                or not np.isfinite(scores[eligible]).all() or not np.isnan(scores[~eligible]).all()):
            raise ValueError("Predictions violate shared row keys or signal eligibility")
        if spec in {"B0", "B1"}:
            expected = predict_baseline(panel, spec).prediction.to_numpy(dtype=float)
            if not np.array_equal(scores, expected, equal_nan=True):
                raise ValueError("Baseline predictions disagree with their fixed formulas")
    return manifest
