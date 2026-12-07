"""Registered archives are reused and displayed without recomputation or training."""

import json
import builtins
from pathlib import Path
import sys
from types import ModuleType
import zipfile
from uuid import uuid4

import pytest

from notebooks import workbench_archives as archives
from test_workbench_development_cells import NOTEBOOK, _execute, _forbidden


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def cached_run(tmp_path):
    root = tmp_path / "experiment"
    root.mkdir()
    for name in ("snapshot", "panel", "folds"):
        source = root / name
        source.mkdir()
        (source / "panel.csv").write_text("row_id,synthetic\n0,True\n")
        write(source / "manifest.json", {"files": {"panel.csv": archives.digest(source / "panel.csv")}})
    write(root / "inputs.json", {"snapshot": str(root / "snapshot")})
    (root / "panel_path.txt").write_text(str(root / "panel"))
    (root / "folds_path.txt").write_text(str(root / "folds"))
    sources = archives._sources(root, NOTEBOOK)
    data = {**sources, "synthetic": True, "holdout_accessed": False, "train_rows": 17,
            "folds": {str(year): {"train_rows": 17, "validation_rows": 4, "exclusion_counts": {}}
                      for year in range(2020, 2024)}, "transforms": {}, "annual": []}
    files = {"plot_data.json": json.dumps(data).encode(),
             **{name + ext: ("synthetic figure " + name + ext).encode()
                for name in archives.FIGURES for ext in (".png", ".pdf")}}
    import hashlib
    manifest = {**sources, "synthetic": True, "holdout_accessed": False,
                "files": {name: hashlib.sha256(value).hexdigest() for name, value in files.items()}}
    files["manifest.json"] = json.dumps(manifest).encode()
    eda = root / "original-eda.zip"
    with zipfile.ZipFile(eda, "x") as package:
        for name, value in files.items():
            package.writestr(name, value)
    summary = {"synthetic": True, "models_trained": False, "source_manifest_sha256": {
        name: sources[name + "_manifest_sha256"] for name in ("snapshot", "panel", "folds")}}
    write(root / "run_summary.json", summary)
    engineering = root / "original-engineering.zip"
    with zipfile.ZipFile(engineering, "x") as package:
        package.write(root / "run_summary.json", "run/run_summary.json")
        for name in ("snapshot", "panel", "folds"):
            for path in (root / name).iterdir():
                package.write(path, name + "/" + path.name)
    (root / "archive_path.txt").write_text(str(engineering))
    archives.register_archive(root, "engineering", engineering)
    archives.register_archive(root, "eda", eda, notebook=NOTEBOOK)
    return root, engineering, eda


def test_real_cached_notebook_cells_display_original_zip_without_new_files(cached_run, monkeypatch):
    root, engineering, eda = cached_run
    displayed, recorded = [], []
    display_module = ModuleType("IPython.display")
    display_module.Image = lambda *, data: data
    display_module.display = displayed.append
    monkeypatch.setitem(sys.modules, "IPython.display", display_module)
    before = {p.relative_to(root): archives.digest(p) for p in root.rglob("*") if p.is_file()}
    namespace = {"WORKFLOW": "train_and_evaluate", "RUN_DIR": root, "REPO": NOTEBOOK.parents[1],
                 "Path": Path, "read_json": lambda p: json.loads(Path(p).read_text()),
                 "run_project": _forbidden, "uuid4": _forbidden, "show_table": lambda rows: None,
                 "MOUNT_DRIVE": False, "IN_COLAB": False, "DOWNLOAD_ZIP": False,
                 "record_step": lambda *args: recorded.append(args)}
    import hashlib
    namespace["hashlib"] = hashlib
    for _ in range(2):
        for name in ("export", "eda-data", "eda-timeline", "eda-correlation", "eda-transforms",
                     "eda-labels", "eda-export"):
            _execute(name, namespace)
    assert namespace["ARCHIVE"] == engineering and namespace["EDA_ARCHIVE"] == eda
    assert len(displayed) == 8 and all(value.startswith(b"synthetic figure") for value in displayed)
    assert len(recorded) == 4
    after = {p.relative_to(root): archives.digest(p) for p in root.rglob("*") if p.is_file()}
    assert before == after


def test_standard_kernel_does_not_need_repository_imports(tmp_path, monkeypatch):
    original_import = builtins.__import__
    def independent_kernel(name, *args, **kwargs):
        if name.startswith("notebooks"):
            pytest.fail("Standard display kernel cannot import the project checkout")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", independent_kernel)
    calls = []
    def run_project(source, *arguments):
        calls.append(arguments)
        if len(arguments) == 1:
            archive = tmp_path / "standard.zip"
            archive.write_bytes(b"explicit export boundary double")
            (tmp_path / "archive_path.txt").write_text(str(archive))
            write(tmp_path / "run_summary.json", {"synthetic": True, "models_trained": False})
        else:
            write(arguments[1] / "plot_data.json", {"synthetic": True, "train_rows": 17})
    namespace = {"WORKFLOW": "standard", "RUN_DIR": tmp_path, "Path": Path,
                 "read_json": lambda p: json.loads(Path(p).read_text()), "run_project": run_project,
                 "uuid4": uuid4, "MOUNT_DRIVE": False, "IN_COLAB": False, "DOWNLOAD_ZIP": False}
    _execute("export", namespace)
    _execute("eda-data", namespace)
    assert len(calls) == 2 and namespace["EDA_REUSED"] is False


@pytest.mark.parametrize("kind", ["engineering", "eda"])
def test_changed_zip_bytes_are_not_silently_regenerated(cached_run, kind):
    root, engineering, eda = cached_run
    path = engineering if kind == "engineering" else eda
    with path.open("ab") as stream:
        stream.write(b"unexpected bytes")
    with pytest.raises(ValueError, match="SHA-256"):
        archives.load_archive(root, kind, **({"notebook": NOTEBOOK} if kind == "eda" else {}))


def test_changed_source_or_engineering_pointer_blocks_reuse(cached_run):
    root, engineering, eda = cached_run
    (root / "archive_path.txt").write_text(str(eda))
    with pytest.raises(ValueError, match="路径与登记"):
        archives.load_archive(root, "engineering")
    (root / "folds/panel.csv").write_text("changed source")
    with pytest.raises(ValueError, match="输入或绘图代码"):
        archives.load_archive(root, "eda", notebook=NOTEBOOK)


def test_unregistered_pointer_cannot_stand_in_for_a_verified_receipt(cached_run):
    root, _, _ = cached_run
    (root / "engineering_archive.json").unlink()
    with pytest.raises(ValueError, match="缺少登记"):
        archives.load_archive(root, "engineering")


def test_incomplete_eda_zip_cannot_be_registered(cached_run):
    root, _, eda = cached_run
    (root / "eda_archive.json").unlink()
    with zipfile.ZipFile(eda) as original:
        contents = {name: original.read(name) for name in original.namelist() if name != "04_weekly_labels.pdf"}
    with zipfile.ZipFile(eda, "w") as changed:
        for name, content in contents.items():
            changed.writestr(name, content)
    with pytest.raises(ValueError, match="完整包含"):
        archives.register_archive(root, "eda", eda, notebook=NOTEBOOK)
    assert not (root / "eda_archive.json").exists()
