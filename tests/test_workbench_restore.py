"""Storage and source-binding restoration tests; these fixtures never train models."""

import hashlib
import json
from pathlib import Path
import shutil
import stat
import zipfile

import pytest

from notebooks.workbench_restore import restore_inputs


def _json(value):
    return json.dumps(value, sort_keys=True).encode()


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _bundle(purpose, payload, **extra):
    manifest = _json({"schema_version": 1, "purpose": purpose,
                      "files": {name: _sha(raw) for name, raw in payload.items()}, **extra})
    return {**payload, "manifest.json": manifest}


def _write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for name, raw in contents.items():
            package.writestr(name, raw)
    return path


def _set(directory, run="run-a", *, result_style="new", engineering_mode="download"):
    snapshot = _bundle("development", {"raw/quotes.csv": b"synthetic," + run.encode()},
                       request={"start": "2015-01-01", "end": "2024-01-01"}, run_id=run)
    panel = _bundle("development_panel", {"panel.csv": b"synthetic-panel," + run.encode()},
                    source_manifest_sha256=_sha(snapshot["manifest.json"]), source_snapshot=run)
    folds = _bundle("development_folds", {"panel.csv": panel["panel.csv"],
                                         "source_panel_manifest.json": panel["manifest.json"]},
                    source_panel_manifest_sha256=_sha(panel["manifest.json"]),
                    source_panel_csv_sha256=_sha(panel["panel.csv"]))
    engineering = {f"{part}/{name}": raw for part, items in
                   (("snapshot", snapshot), ("panel", panel), ("folds", folds)) for name, raw in items.items()}
    engineering["run/settings.json"] = _json({"mode": engineering_mode})
    engineering_path = _write(directory / f"stockrank-{engineering_mode}-{run}-a1b2c3.zip", engineering)
    main = _bundle("development_validation", {"inputs/folds/" + name: raw for name, raw in folds.items()},
                   status="completed", source_fold_manifest_sha256=_sha(folds["manifest.json"]))
    extension = _bundle("posttraining_development", {"inputs/source_panel_manifest.json": panel["manifest.json"],
                          "inputs/panel.csv": panel["panel.csv"],
                          "inputs/source_snapshot_manifest.json": snapshot["manifest.json"]}, status="completed")
    if result_style == "new":
        main_name, extension_name = f"mainline_validation-{run}-0000.zip", f"posttraining_validation-{run}-0000.zip"
        main_prefix, extension_prefix = f"mainline_validation/{run}/", f"posttraining_validation/{run}/"
    else:
        main_name, extension_name = f"stockrank-validation-{run}.zip", f"stockrank-posttraining-{run}.zip"
        main_prefix, extension_prefix = f"mainline_validation/{run}/", f"posttraining_validation/{run}/"
    main_path = _write(directory / main_name, {main_prefix + name: raw for name, raw in main.items()})
    extension_path = _write(directory / extension_name, {extension_prefix + name: raw for name, raw in extension.items()})
    return {"engineering": engineering_path, "mainline": main_path, "posttraining": extension_path,
            "snapshot_files": snapshot, "panel_files": panel, "fold_files": folds}


@pytest.mark.parametrize("style,mode", [("old", "download"), ("old", "existing"), ("new", "download")])
def test_old_and_new_names_restore_complete_matching_inputs(tmp_path, style, mode):
    drive = tmp_path / "drive"
    inputs = _set(drive, result_style=style, engineering_mode=mode)
    original = {p: p.read_bytes() for p in drive.glob("*.zip")}
    result = restore_inputs(drive, tmp_path / "local")
    assert set(result) == {"snapshot", "panel", "folds", "mainline", "posttraining", "engineering_root"}
    assert all(Path(value).is_dir() for value in result.values())
    assert Path(result["snapshot"]).parent == Path(result["engineering_root"])
    assert (Path(result["panel"]) / "panel.csv").read_bytes() == inputs["panel_files"]["panel.csv"]
    assert all(p.read_bytes() == raw for p, raw in original.items())
    before = {p: p.stat().st_mtime_ns for p in (tmp_path / "local").rglob("*") if p.is_file()}
    assert restore_inputs(drive, tmp_path / "local") == result
    assert all(p.stat().st_mtime_ns == value for p, value in before.items())


def test_duplicate_old_and_new_copies_do_not_create_ambiguity(tmp_path):
    drive = tmp_path / "drive"
    inputs = _set(drive)
    shutil.copyfile(inputs["mainline"], drive / "stockrank-validation-legacy.zip")
    shutil.copyfile(inputs["posttraining"], drive / "stockrank-posttraining-legacy.zip")
    shutil.copyfile(inputs["engineering"], drive / "stockrank-existing-another-run-abcdef.zip")
    result = restore_inputs(drive, tmp_path / "local")
    assert result["mainline"] and result["posttraining"]
    assert len([p for p in (tmp_path / "local").iterdir() if p.is_dir()]) == 3


def test_engineering_only_is_supported(tmp_path):
    drive = tmp_path / "drive"
    inputs = _set(drive)
    inputs["mainline"].unlink()
    inputs["posttraining"].unlink()
    result = restore_inputs(drive, tmp_path / "local")
    assert result["snapshot"] and result["folds"]
    assert result["mainline"] == result["posttraining"] == ""


def test_multiple_groups_require_explicit_engineering_run_id(tmp_path):
    drive = tmp_path / "drive"
    _set(drive, "run-a")
    chosen = _set(drive, "run-b")
    with pytest.raises(ValueError, match="run_id"):
        restore_inputs(drive, tmp_path / "local")
    assert not (tmp_path / "local").exists()
    result = restore_inputs(drive, tmp_path / "local", run_id="run-b")
    assert (Path(result["panel"]) / "panel.csv").read_bytes() == chosen["panel_files"]["panel.csv"]
    assert restore_inputs(drive, tmp_path / "local", chosen["engineering"].name) == result


def test_unmatched_result_sources_are_not_silently_selected(tmp_path):
    drive = tmp_path / "drive"
    _set(drive, "run-a")
    wrong = _set(drive, "run-b")
    wrong["engineering"].unlink()
    with pytest.raises(ValueError, match="Mixed sources"):
        restore_inputs(drive, tmp_path / "local")


def test_distinct_results_for_one_engineering_group_are_ambiguous(tmp_path):
    drive = tmp_path / "drive"
    inputs = _set(drive)
    with zipfile.ZipFile(inputs["mainline"]) as package:
        content = {name: package.read(name) for name in package.namelist()}
    name = "mainline_validation/run-a/manifest.json"
    header = json.loads(content[name]); header["created_utc"] = "a new independent run"
    content[name] = _json(header)
    _write(drive / "stockrank-validation-another.zip", content)
    with pytest.raises(ValueError, match="Multiple distinct mainline"):
        restore_inputs(drive, tmp_path / "local")


@pytest.mark.parametrize("bad", ["../outside.txt", "/absolute.txt", "a/../../outside.txt", "a\\outside.txt", "."])
def test_unsafe_zip_paths_are_rejected_before_extraction(tmp_path, bad):
    drive = tmp_path / "drive"
    _set(drive)
    _write(drive / "malicious.zip", {bad: b"unsafe"})
    with pytest.raises(ValueError, match="unsafe"):
        restore_inputs(drive, tmp_path / "local")
    assert not (tmp_path / "local").exists()


@pytest.mark.parametrize("kind", ["duplicate", "symlink", "file_directory_conflict"])
def test_duplicate_link_and_conflicting_zip_members_are_rejected(tmp_path, kind):
    drive = tmp_path / "drive"
    _set(drive)
    with zipfile.ZipFile(drive / "unsafe.zip", "w") as package:
        if kind == "duplicate":
            package.writestr("same", "first")
            with pytest.warns(UserWarning):
                package.writestr("same", "second")
        elif kind == "symlink":
            info = zipfile.ZipInfo("link"); info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            package.writestr(info, "../../outside")
        else:
            package.writestr("a", "file"); package.writestr("a/b", "child")
    with pytest.raises(ValueError, match="duplicate|link|conflicting"):
        restore_inputs(drive, tmp_path / "local")


def test_corrupt_source_hash_does_not_publish_corrupt_restored_directory(tmp_path):
    drive = tmp_path / "drive"
    inputs = _set(drive)
    with zipfile.ZipFile(inputs["engineering"]) as package:
        content = {name: package.read(name) for name in package.namelist()}
    content["snapshot/raw/quotes.csv"] = b"tampered but ZIP CRC still valid"
    _write(inputs["engineering"], content)
    with pytest.raises(ValueError, match="SHA mismatch"):
        restore_inputs(drive, tmp_path / "local")
    assert list((tmp_path / "local").iterdir()) == []


def test_existing_restored_tampering_is_preserved_and_rejected(tmp_path):
    drive = tmp_path / "drive"
    _set(drive)
    result = restore_inputs(drive, tmp_path / "local")
    modified = Path(result["panel"]) / "panel.csv"
    modified.write_text("do not overwrite this")
    with pytest.raises(ValueError, match="changed"):
        restore_inputs(drive, tmp_path / "local")
    assert modified.read_text() == "do not overwrite this"


def test_restoration_never_extracts_inside_archive_directory(tmp_path):
    drive = tmp_path / "drive"
    _set(drive)
    with pytest.raises(ValueError, match="local"):
        restore_inputs(drive, drive / "restored")


@pytest.mark.parametrize("prefix", ["", "validation/", "validation/legacy-id/"])
def test_legacy_result_prefixes_restore_without_polluting_native_inventory(tmp_path, prefix):
    drive = tmp_path / "drive"
    inputs = _set(drive, result_style="old")
    expected = {}
    for method in ("mainline", "posttraining"):
        with zipfile.ZipFile(inputs[method]) as package:
            content = {name.split("/", 2)[2]: package.read(name) for name in package.namelist()}
        expected[method] = set(content)
        _write(inputs[method], {prefix + name: raw for name, raw in content.items()})
    result = restore_inputs(drive, tmp_path / "local")
    for method in ("mainline", "posttraining"):
        root = Path(result[method])
        assert {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} == expected[method]
        assert not (root / ".restore.json").exists()


def test_engineering_embedded_legacy_mainline_result_is_discovered(tmp_path):
    drive = tmp_path / "drive"
    inputs = _set(drive)
    with zipfile.ZipFile(inputs["engineering"]) as package:
        engineering = {name: package.read(name) for name in package.namelist()}
    with zipfile.ZipFile(inputs["mainline"]) as package:
        engineering.update({"validation/" + name.split("/", 2)[2]: package.read(name) for name in package.namelist()})
    _write(inputs["engineering"], engineering)
    inputs["mainline"].unlink()
    result = restore_inputs(drive, tmp_path / "local")
    assert Path(result["mainline"]) == Path(result["engineering_root"]) / "validation"


def test_engineering_binding_mismatch_is_rejected_before_extracting(tmp_path):
    drive = tmp_path / "drive"
    inputs = _set(drive)
    with zipfile.ZipFile(inputs["engineering"]) as package:
        contents = {name: package.read(name) for name in package.namelist()}
    header = json.loads(contents["folds/manifest.json"])
    header["source_panel_manifest_sha256"] = "0" * 64
    contents["folds/manifest.json"] = _json(header)
    _write(inputs["engineering"], contents)
    with pytest.raises(ValueError, match="source mismatch"):
        restore_inputs(drive, tmp_path / "local")
    assert not (tmp_path / "local").exists()


def test_named_experiment_exports_used_without_scanning_formal_outputs(tmp_path):
    drive = tmp_path / "drive"
    run = drive / "experiments" / "one"
    _set(run)
    formal = run / "formal"
    formal.mkdir()
    (formal / "outside-scope.zip").write_bytes(b"must not be opened during development")
    result = restore_inputs(drive, tmp_path / "local")
    assert Path(result["mainline"]).is_dir() and Path(result["posttraining"]).is_dir()
