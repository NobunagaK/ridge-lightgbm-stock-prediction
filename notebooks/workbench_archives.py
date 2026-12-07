"""Reuse registered workbench ZIPs without regenerating plots or choosing a new run.

Receipts bind local bytes and input identities; they are not signatures or a
replacement for the native snapshot/fold verifiers run earlier in the notebook.
"""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import zipfile


FIGURES = ("01_time_splits", "02_feature_spearman", "03_preprocessing", "04_weekly_labels")


def digest(path):
    with Path(path).open("rb") as stream:
        return _stream_digest(stream)


def _stream_digest(stream):
    hasher = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        hasher.update(block)
    return hasher.hexdigest()


def _sources(root, notebook=None):
    inputs = json.loads((root / "inputs.json").read_text(encoding="utf-8"))
    paths = {"snapshot": Path(inputs["snapshot"]),
             "panel": Path((root / "panel_path.txt").read_text().strip()),
             "folds": Path((root / "folds_path.txt").read_text().strip())}
    result = {name + "_manifest_sha256": digest(path / "manifest.json") for name, path in paths.items()}
    result["panel_sha256"] = digest(paths["folds"] / "panel.csv")
    if notebook is not None:
        result["notebook_sha256"] = digest(notebook)
    return result


def _check_zip(path, kind, sources):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or archive.testzip() is not None:
            raise ValueError("归档含重复条目或 CRC 损坏，保留原包并恢复完整备份。")
        if kind == "engineering":
            summary = json.loads(archive.read("run/run_summary.json"))
            for name in ("snapshot", "panel", "folds"):
                expected = sources[name + "_manifest_sha256"]
                if (summary["source_manifest_sha256"][name] != expected
                        or hashlib.sha256(archive.read(name + "/manifest.json")).hexdigest() != expected):
                    raise ValueError("工程 ZIP 与固定输入来源不一致。")
            for name in ("snapshot", "panel", "folds", "validation", "selection_snapshot"):
                if name + "/manifest.json" not in names:
                    continue
                manifest = json.loads(archive.read(name + "/manifest.json"))
                for relative, expected in manifest["files"].items():
                    with archive.open(name + "/" + relative) as stream:
                        if _stream_digest(stream) != expected:
                            raise ValueError("工程 ZIP 内的文件与其清单不符。")
            return summary
        expected = {"manifest.json", "plot_data.json", *(
            name + extension for name in FIGURES for extension in (".png", ".pdf"))}
        if set(names) != expected:
            raise ValueError("EDA ZIP 必须完整包含绘图数据、清单和四组 PNG/PDF。")
        manifest = json.loads(archive.read("manifest.json"))
        data = json.loads(archive.read("plot_data.json"))
        if set(manifest["files"]) != expected - {"manifest.json"}:
            raise ValueError("EDA 文件清单不完整。")
        for name, expected_hash in manifest["files"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected_hash:
                raise ValueError("EDA ZIP 文件与哈希清单不符。")
        for key in ("snapshot_manifest_sha256", "folds_manifest_sha256", "panel_sha256", "notebook_sha256"):
            if data.get(key) != sources[key] or manifest.get(key) != sources[key]:
                raise ValueError("EDA ZIP 来源或绘图代码已改变；保留旧包，使用新实验名生成新图。")
        if (data.get("holdout_accessed") is not False or manifest.get("holdout_accessed") is not False
                or type(data.get("synthetic")) is not bool or manifest.get("synthetic") != data["synthetic"]):
            raise ValueError("EDA 数据来源或封存标记不一致。")
        return data


def _receipt(root, kind):
    if kind not in {"engineering", "eda"}:
        raise ValueError("Unknown workbench archive kind")
    return root / (kind + "_archive.json")


def load_archive(root, kind, *, notebook=None):
    """Return (archive, saved summary/plot data), or None when never registered."""
    root = Path(root).resolve()
    receipt = _receipt(root, kind)
    if not receipt.exists():
        if kind == "engineering" and (root / "archive_path.txt").exists():
            raise ValueError("已有工程 ZIP 路径但缺少登记 SHA-256；请保留旧包并恢复完整实验记录，不会直接信任或覆盖。")
        return None
    if receipt.is_symlink():
        raise ValueError("归档登记不能是符号链接。")
    record = json.loads(receipt.read_text(encoding="utf-8"))
    name = record.get("archive", "")
    if (record.get("schema_version") != 1 or record.get("kind") != kind
            or not isinstance(name, str) or not name or Path(name).name != name or "\\" in name):
        raise ValueError("归档登记路径或版本无效。")
    archive = root / name
    if archive.is_symlink() or not archive.is_file() or digest(archive) != record.get("sha256"):
        raise ValueError("已登记 ZIP 缺失或 SHA-256 改变；请恢复原包，不会自动重新生成。")
    sources = _sources(root, notebook)
    if record.get("sources") != sources:
        raise ValueError("归档绑定的输入或绘图代码已改变；请核对原实验，不能复用其他来源。")
    if kind == "engineering":
        pointer = root / "archive_path.txt"
        if pointer.is_symlink() or not pointer.is_file() or Path(pointer.read_text().strip()).resolve() != archive:
            raise ValueError("工程 ZIP 路径与登记不一致。")
    return archive, _check_zip(archive, kind, sources)


def register_archive(root, kind, archive, *, notebook=None):
    """Register only a complete ZIP produced from the currently fixed inputs."""
    root, archive = Path(root).resolve(), Path(archive)
    if archive.is_symlink() or archive.resolve().parent != root:
        raise ValueError("归档须为实验根目录中的普通 ZIP 文件。")
    receipt = _receipt(root, kind)
    if receipt.exists():
        existing = load_archive(root, kind, notebook=notebook)
        if existing[0] != archive.resolve():
            raise ValueError("该实验已有已登记 ZIP；保留原包。")
        return existing
    sources = _sources(root, notebook)
    payload = _check_zip(archive, kind, sources)
    record = {"schema_version": 1, "kind": kind, "archive": archive.name,
              "sha256": digest(archive), "sources": sources}
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        temporary.replace(receipt)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return archive.resolve(), payload


def figure_bytes(archive, name):
    """Read an already verified cached PNG for inline notebook display."""
    if name not in FIGURES:
        raise ValueError("Unknown EDA figure")
    with zipfile.ZipFile(archive) as package:
        return package.read(name + ".png")
