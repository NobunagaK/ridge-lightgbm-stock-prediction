"""Create portable evaluation reports and replay them from their original evidence."""

from hashlib import sha256
import io
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from stockrank.data import sha256_file
from stockrank.posttraining.artifacts import clean, provenance, read_json, write_json

from .adapters import load_evaluation_input
from .statistics import analyze


_SOURCE_TYPES = {
    ("mainline", "predictions"): "development_predictions",
    ("mainline", "validation"): "development_validation",
    ("posttraining", "predictions"): "posttraining_predictions",
    ("posttraining", "validation"): "posttraining_development",
}
_CSV = ("weekly_metrics", "paired_differences")
_JSON = ("summary", "bootstrap_results")


def _source_inventory(root, family, kind):
    """Check the package boundary before copying any input or following its references."""
    if not isinstance(family, str) or not isinstance(kind, str):
        raise ValueError("Expected a named evaluation family and source kind")
    expected = _SOURCE_TYPES.get((family, kind))
    if expected is None:
        raise ValueError("Expected a mainline/posttraining predictions or validation package")
    if (root / "manifest.json").is_symlink():
        raise ValueError("Expected a local input manifest")
    manifest = read_json(root / "manifest.json")
    if (manifest.get("purpose") != expected or manifest.get("status") != "completed"
            or manifest.get("holdout_accessed") is not False):
        raise ValueError("Expected a completed, development-only source of the specified kind")
    registered = manifest.get("files")
    if not isinstance(registered, dict) or not registered:
        raise ValueError("Missing input inventory")
    # Only registered regular files can enter an evaluation package. This also
    # prevents a renamed/unregistered extra from becoming evidence during replay.
    actual = _files(root)
    if actual != set(registered) | {"manifest.json"} or "manifest.json" in registered:
        raise ValueError("Input inventory differs from the files on disk")
    return manifest


def _files(root):
    result = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("An evaluation package may only contain local regular files")
        if path.is_file():
            result.add(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise ValueError("Unexpected non-regular entry in package")
    return result


def _report_files(family, results):
    # Encode identically on creation and verification, with enough precision
    # to distinguish nearby weekly scores after a directory move.
    csv_names = (*_CSV, "method_weekly_metrics") if family == "posttraining" else _CSV
    for name in csv_names:
        stream = io.StringIO()
        results[name].to_csv(stream, index=False, float_format="%.17g", lineterminator="\n")
        yield name + ".csv", stream.getvalue().encode("utf-8")
    names = (*_JSON, "seed_breakdown") if family == "posttraining" else _JSON
    for name in names:
        yield name + ".json", _json_bytes(clean(results[name]))


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       indent=2) + "\n").encode("utf-8")


def _calculate(root, family, kind):
    inputs = load_evaluation_input(family, kind, root)
    results = analyze(family, inputs.panel, inputs.predictions, inputs.calendar, inputs.purpose)
    metadata = {
        "schema_version": 1, "artifact_type": "evaluation", "family": family,
        "source_kind": kind, "purpose": inputs.purpose, "origin": inputs.origin,
        "source_manifest_sha256": sha256_file(root / "manifest.json"),
        "source_provenance": clean(inputs.provenance),
        "status": "completed", "holdout_accessed": False, "models_fitted": False,
        "selected_on_reported_validation_folds": kind == "validation",
        "evaluation_calendar_overlaps_selection_years": True,
        "jointly_frozen_holdout": False,
    }
    return metadata, results


def _producer():
    record = provenance()
    record["dependencies"].update({name: version(name) for name in ("lightgbm", "exchange-calendars")})
    record["python"] = platform.python_version()
    return record


def _verify_producer(record):
    """Describe the producing environment even when replay runs in a later checkout."""
    required = {"evaluation/" + module + ".py" for module in ("runner", "statistics", "adapters", "bootstrap")}
    packages = {"numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "exchange-calendars"}
    if not isinstance(record, dict):
        raise ValueError("Missing producer provenance")
    hashes, dependencies = record.get("source_sha256"), record.get("dependencies")
    if (not isinstance(hashes, dict) or not required.issubset(hashes)
            or not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values())
            or not isinstance(dependencies, dict) or not packages.issubset(dependencies)
            or not all(isinstance(value, str) and value for value in dependencies.values())
            or not isinstance(record.get("python"), str) or not record["python"]):
        raise ValueError("Malformed evaluation producer provenance")
    for key, pattern in (("git_commit", r"[0-9a-f]{40}(?:[0-9a-f]{24})?"), ("lock_sha256", r"[0-9a-f]{64}")):
        if key not in record or (record[key] is not None and
                                 (not isinstance(record[key], str) or not re.fullmatch(pattern, record[key]))):
            raise ValueError(f"Malformed evaluation producer {key}")


def run_evaluation(family, source_kind, source_dir, output_dir):
    """Evaluate a verified upstream bundle, publishing a fresh child directory atomically."""
    source, parent = (Path(p).resolve() for p in (source_dir, output_dir))
    if parent.is_relative_to(source):
        raise ValueError("Evaluation output must be outside its immutable input package")
    source_manifest = _source_inventory(source, family, source_kind)
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / uuid4().hex
    with TemporaryDirectory(dir=parent, prefix=".evaluation-") as scratch:
        stage = Path(scratch) / "package"
        retained = stage / "inputs" / "source"
        shutil.copytree(source, retained, symlinks=True, copy_function=shutil.copyfile)
        copied = _source_inventory(retained, family, source_kind)
        if copied != source_manifest:
            raise ValueError("Source manifest changed while taking the evaluation snapshot")
        metadata, results = _calculate(retained, family, source_kind)
        for name, content in _report_files(family, results):
            (stage / name).write_bytes(content)
        # Upstream verification checked every copied payload against this exact
        # inventory. Bind it without hashing a full development search twice.
        files = {"inputs/source/" + name: digest for name, digest in copied["files"].items()}
        files["inputs/source/manifest.json"] = metadata["source_manifest_sha256"]
        files.update({p.name: sha256_file(p) for p in stage.iterdir() if p.is_file()})
        write_json(stage / "manifest.json", {**metadata, "producer": _producer(), "files": files})
        for path in stage.rglob("*"):
            if path.is_file():
                path.chmod(0o444)
        stage.rename(destination)
    return destination


def verify_evaluation(family, evaluation_dir):
    """Verify a moved package, including recalculation from the retained upstream bundle."""
    root = Path(evaluation_dir).resolve()
    inventory = _files(root)
    manifest = read_json(root / "manifest.json")
    if (manifest.get("family") != family or manifest.get("schema_version") != 1
            or manifest.get("artifact_type") != "evaluation"):
        raise ValueError("Unexpected evaluation family or schema")
    kind = manifest.get("source_kind")
    retained = root / "inputs" / "source"
    source_manifest = _source_inventory(retained, family, kind)
    metadata, results = _calculate(retained, family, kind)
    expected = {"inputs/source/" + name: digest for name, digest in source_manifest["files"].items()}
    expected["inputs/source/manifest.json"] = metadata["source_manifest_sha256"]
    for name, content in _report_files(family, results):
        computed = sha256(content).hexdigest()
        if name not in inventory or sha256_file(root / name) != computed:
            raise ValueError(f"Evaluation replay disagrees with {name}")
        expected[name] = computed
    if inventory != set(expected) | {"manifest.json"} or manifest.get("files") != expected:
        raise ValueError("Evaluation inventory or registered digest differs from verified evidence")
    _verify_producer(manifest.get("producer"))
    header = {key: value for key, value in manifest.items() if key not in {"files", "producer"}}
    if _json_bytes(header) != _json_bytes(metadata):
        raise ValueError("Evaluation metadata differs from retained source evidence")
    return manifest
