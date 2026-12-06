"""Archive byte integrity and publication failures without training any models."""

import hashlib
import json
from pathlib import Path
import zipfile

import pytest

from notebooks import validation_archive as archive


def _package(tmp_path, method="mainline"):
    """Minimal storage fixture; native model/selection verification is upstream."""
    root = tmp_path / "results" / "run-001"
    root.mkdir(parents=True)
    files = {
        "selection.json": b'{"status":"completed","synthetic":true}\n',
        "inputs/panel.csv": b'row_id,label\nSYN-1,0.01\n',
        "inputs/source_manifest.json": b'{"synthetic":true}\n',
    }
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    manifest = {"schema_version": 1, "purpose": archive._PURPOSES[method], "status": "completed",
                "files": {relative: hashlib.sha256(content).hexdigest() for relative, content in files.items()}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


@pytest.mark.parametrize("method", ["mainline", "posttraining"])
def test_actual_zip_preserves_registered_source_bytes_and_reuses_same_package(tmp_path, method):
    root = _package(tmp_path, method)
    directory = tmp_path / "archives"
    output = archive.backup_validation(method, root, directory)
    original, modified = output.read_bytes(), output.stat().st_mtime_ns
    expected = {f"{method}_validation/{root.name}/{p.relative_to(root).as_posix()}": p.read_bytes()
                for p in root.rglob("*") if p.is_file()}
    with zipfile.ZipFile(output) as package:
        assert package.testzip() is None
        assert {name: package.read(name) for name in package.namelist()} == expected
    assert archive.backup_validation(method, root, directory) == output
    assert (output.read_bytes(), output.stat().st_mtime_ns) == (original, modified)
    assert list(directory.iterdir()) == [output]


@pytest.mark.parametrize("valid_zip", [False, True])
def test_existing_corrupt_archive_is_rejected_and_preserved(tmp_path, valid_zip):
    root = _package(tmp_path)
    output = archive.backup_validation("mainline", root, tmp_path / "archives")
    if valid_zip:
        with zipfile.ZipFile(output) as package:
            contents = {name: package.read(name) for name in package.namelist()}
        contents["mainline_validation/run-001/inputs/panel.csv"] = b"changed bytes with a valid ZIP CRC"
        with zipfile.ZipFile(output, "w") as package:
            for name, content in contents.items():
                package.writestr(name, content)
    else:
        output.write_bytes(b"not a ZIP")
    corrupt = output.read_bytes()
    with pytest.raises(ValueError, match="ZIP"):
        archive.backup_validation("mainline", root, output.parent)
    assert output.read_bytes() == corrupt
    assert list(output.parent.iterdir()) == [output]


@pytest.mark.parametrize("defect", ["failed", "wrong_method", "tampered", "extra", "symlink", "traversal"])
def test_source_rejected_before_archive_creation(tmp_path, defect):
    root = _package(tmp_path)
    manifest = root / "manifest.json"
    header = json.loads(manifest.read_text())
    if defect == "failed":
        header["status"] = "failed"
    elif defect == "wrong_method":
        header["purpose"] = "posttraining_development"
    elif defect == "tampered":
        (root / "inputs/panel.csv").write_text("changed")
    elif defect == "extra":
        (root / "credentials.txt").write_text("must not be archived")
    elif defect == "symlink":
        (root / "inputs/panel.csv").unlink()
        (root / "inputs/panel.csv").symlink_to(root / "selection.json")
    else:
        header["files"]["../outside.txt"] = "0" * 64
    manifest.write_text(json.dumps(header))
    with pytest.raises(ValueError):
        archive.backup_validation("mainline", root, tmp_path / "archives")
    assert not (tmp_path / "archives").exists()


def test_partial_drive_copy_is_removed_and_retry_can_succeed(tmp_path, monkeypatch):
    root = _package(tmp_path)
    directory = tmp_path / "archives"
    original = archive.shutil.copyfile

    def interrupted(source, target):
        Path(target).write_bytes(b"partial")
        raise OSError("simulated interrupted destination copy")

    monkeypatch.setattr(archive.shutil, "copyfile", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        archive.backup_validation("mainline", root, directory)
    assert list(directory.iterdir()) == []
    monkeypatch.setattr(archive.shutil, "copyfile", original)
    assert archive.backup_validation("mainline", root, directory).is_file()


def test_source_change_during_compression_does_not_publish(tmp_path, monkeypatch):
    root = _package(tmp_path)
    directory = tmp_path / "archives"
    original = archive._verify_archive

    def mutate_after_zip_check(*args):
        original(*args)
        (root / "inputs/panel.csv").write_text("source changed after packaging")

    monkeypatch.setattr(archive, "_verify_archive", mutate_after_zip_check)
    with pytest.raises(ValueError, match="source content"):
        archive.backup_validation("mainline", root, directory)
    assert list(directory.iterdir()) == []


def test_archive_inside_source_and_unknown_method_are_rejected(tmp_path):
    root = _package(tmp_path)
    with pytest.raises(ValueError, match="outside"):
        archive.backup_validation("mainline", root, root / "archives")
    with pytest.raises(ValueError, match="method"):
        archive.backup_validation("both", root, tmp_path / "archives")


def test_destination_copy_corruption_is_detected_before_publication(tmp_path, monkeypatch):
    root = _package(tmp_path)
    directory = tmp_path / "archives"

    def corrupted_copy(source, target):
        Path(target).write_bytes(b"storage returned a corrupt copied ZIP")

    monkeypatch.setattr(archive.shutil, "copyfile", corrupted_copy)
    with pytest.raises(ValueError, match="ZIP"):
        archive.backup_validation("mainline", root, directory)
    assert list(directory.iterdir()) == []


def test_another_publishers_lock_is_preserved(tmp_path):
    root = _package(tmp_path)
    directory = tmp_path / "archives"
    output = archive.backup_validation("mainline", root, directory)
    original = output.read_bytes()
    lock = directory / ("." + output.name + ".lock")
    lock.mkdir()
    with pytest.raises(FileExistsError, match="active"):
        archive.backup_validation("mainline", root, directory)
    assert lock.is_dir() and output.read_bytes() == original


def test_native_extension_manifest_excludes_unregistered_atomic_write_temporaries(tmp_path):
    from stockrank.posttraining.artifacts import finish_manifest, verify_manifest

    root = _package(tmp_path, "posttraining")
    leftovers = [root / "selection.interrupted.tmp", root / "inputs" / "state.interrupted.tmp"]
    for path in leftovers:
        path.write_text("uncommitted partial content")
    header = finish_manifest(root, "posttraining_development", "completed", mode="teaching")
    assert verify_manifest(root, "posttraining_development") == header
    output = archive.backup_validation("posttraining", root, tmp_path / "archives")
    original = output.read_bytes()
    with zipfile.ZipFile(output) as package:
        assert set(package.namelist()) == {
            f"posttraining_validation/{root.name}/{relative}" for relative in ["manifest.json", *header["files"]]
        }
        assert all(not name.endswith(".tmp") for name in package.namelist())
    leftovers[0].write_text("ignored temporary content may differ")
    leftovers[1].unlink()
    assert archive.backup_validation("posttraining", root, output.parent) == output
    assert output.read_bytes() == original
    assert leftovers[0].exists()  # Archive creation does not alter the source package.


def test_mainline_unregistered_tmp_remains_an_inventory_error(tmp_path):
    root = _package(tmp_path)
    (root / "interrupted.tmp").write_text("not allowed for mainline")
    with pytest.raises(ValueError, match="unregistered"):
        archive.backup_validation("mainline", root, tmp_path / "archives")


@pytest.mark.parametrize("kind", ["file", "directory", "dangling"])
def test_extension_tmp_symlinks_are_never_skipped(tmp_path, kind):
    root = _package(tmp_path, "posttraining")
    target = {"file": root / "selection.json", "directory": root / "inputs",
              "dangling": root / "not-present"}[kind]
    (root / "unregistered.tmp").symlink_to(target, target_is_directory=kind == "directory")
    with pytest.raises(ValueError, match="ordinary|symbolic"):
        archive.backup_validation("posttraining", root, tmp_path / "archives")


@pytest.mark.parametrize("relative", ["state.tmp.json", "state.TMP", "directory.tmp/unregistered.json"])
def test_extension_tmp_exception_matches_only_the_exact_file_suffix(tmp_path, relative):
    root = _package(tmp_path, "posttraining")
    extra = root / relative
    extra.parent.mkdir(exist_ok=True)
    extra.write_text("not an ignored atomic-write temporary")
    with pytest.raises(ValueError, match="unregistered"):
        archive.backup_validation("posttraining", root, tmp_path / "archives")
