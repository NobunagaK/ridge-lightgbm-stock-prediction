"""Discover matching development ZIPs and restore them to the local runtime.

Only storage integrity and source bindings are checked here. The caller must run
native snapshot, panel, folds and validation verifiers before using the results.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
from tempfile import TemporaryDirectory
import zipfile


_RECEIPT = ".restore.json"
_RESULT_PURPOSES = {"development_validation": "mainline", "posttraining_development": "posttraining"}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _stream(source, target=None):
    digest = hashlib.sha256()
    for block in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(block)
        if target is not None:
            target.write(block)
    return digest.hexdigest()


def _safe_name(name):
    path = PurePosixPath(name)
    if (not name or not path.parts or "\\" in name or path.is_absolute() or ".." in path.parts
            or path.as_posix() != name or ":" in path.parts[0]):
        raise ValueError("ZIP/manifest contains an unsafe path")
    return path


def _members(package):
    files, seen = {}, set()
    for info in package.infolist():
        name = info.filename.rstrip("/") if info.is_dir() else info.filename
        _safe_name(name)
        if name in seen or name == _RECEIPT:
            raise ValueError("ZIP contains duplicate or reserved members")
        seen.add(name)
        mode = stat.S_IFMT(info.external_attr >> 16)
        if mode not in {0, stat.S_IFREG, stat.S_IFDIR} or stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError("ZIP contains a link or a non-ordinary member")
        if bool(info.is_dir()) != (mode == stat.S_IFDIR) and mode != 0:
            raise ValueError("ZIP member type disagrees with its path")
        if info.flag_bits & 1:
            raise ValueError("Encrypted ZIPs cannot be restored automatically")
        if not info.is_dir():
            files[name] = info
    for name in files:
        if any(str(parent) in files for parent in PurePosixPath(name).parents if str(parent) != "."):
            raise ValueError("ZIP has conflicting file and directory paths")
    return files


@dataclass
class _Artifact:
    archive: Path
    prefix: str
    header: dict
    digest: str
    expected: dict
    binding: tuple = ()


def _artifact(package, members, archive, prefix):
    raw = package.read(prefix + "manifest.json")
    header = json.loads(raw)
    files = header.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"Incomplete artifact inventory in {archive.name}")
    expected = {"manifest.json": _sha(raw)}
    for name, digest in files.items():
        _safe_name(name)
        if (name == "manifest.json" or not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError(f"Invalid artifact inventory in {archive.name}")
        expected[name] = digest
    actual = {name[len(prefix):] for name in members if name.startswith(prefix)}
    if header.get("purpose") == "posttraining_development":
        actual = {name for name in actual if name in expected or not PurePosixPath(name).name.endswith(".tmp")}
    if actual != set(expected):
        raise ValueError(f"Missing or unregistered artifact files in {archive.name}")
    return _Artifact(archive, prefix, header, _sha(raw), expected)


def _retained(package, artifact, relative):
    raw = package.read(artifact.prefix + relative)
    if artifact.expected.get(relative) != _sha(raw):
        raise ValueError(f"Retained source binding is corrupt in {artifact.archive.name}")
    return json.loads(raw), _sha(raw)


def _scan(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Archive discovery requires ordinary ZIP files")
    engineering, results = [], []
    with zipfile.ZipFile(path) as package:
        members = _members(package)
        for name in members:
            if name == "snapshot/manifest.json" or name.endswith("/snapshot/manifest.json"):
                base = name[:-len("snapshot/manifest.json")]
                if not all(base + part + "/manifest.json" in members for part in ("panel", "folds")):
                    continue
                group = {part: _artifact(package, members, path, base + part + "/")
                         for part in ("snapshot", "panel", "folds")}
                snapshot, panel, folds = (group[part] for part in ("snapshot", "panel", "folds"))
                if (snapshot.header.get("purpose") != "development"
                        or panel.header.get("purpose") != "development_panel"
                        or folds.header.get("purpose") != "development_folds"
                        or snapshot.header.get("request", {}).get("start") != "2015-01-01"
                        or snapshot.header.get("request", {}).get("end") != "2024-01-01"
                        or panel.header.get("source_manifest_sha256") != snapshot.digest
                        or panel.header.get("source_snapshot") != snapshot.header.get("run_id")
                        or folds.header.get("source_panel_manifest_sha256") != panel.digest
                        or folds.header.get("source_panel_csv_sha256") != panel.expected.get("panel.csv")
                        or folds.expected.get("panel.csv") != panel.expected.get("panel.csv")):
                    raise ValueError(f"Engineering snapshot/panel/folds source mismatch: {path.name}")
                _, retained_panel = _retained(package, folds, "source_panel_manifest.json")
                if retained_panel != panel.digest:
                    raise ValueError(f"Engineering folds retain a different panel: {path.name}")
                aliases = {path.name, path.stem}
                match = re.fullmatch(r"stockrank-(?:download|existing|synthetic)-(.+)-[0-9a-f]{6}", path.stem)
                if match:
                    aliases.add(match.group(1))
                engineering.append({"archive": path, "prefix": base, "artifacts": group,
                                    "identity": (snapshot.digest, panel.digest, folds.digest), "aliases": aliases})
        for name in members:
            if not (name == "manifest.json" or name.endswith("/manifest.json")):
                continue
            header = json.loads(package.read(name))
            if not isinstance(header, dict) or header.get("purpose") not in _RESULT_PURPOSES:
                continue
            if header.get("status") != "completed":
                continue
            artifact = _artifact(package, members, path, name[:-len("manifest.json")])
            method = _RESULT_PURPOSES[header["purpose"]]
            if method == "mainline":
                _, fold_digest = _retained(package, artifact, "inputs/folds/manifest.json")
                if fold_digest != header.get("source_fold_manifest_sha256"):
                    raise ValueError(f"Mainline source-fold binding differs: {path.name}")
                artifact.binding = (fold_digest,)
            else:
                panel, panel_digest = _retained(package, artifact, "inputs/source_panel_manifest.json")
                if panel.get("files", {}).get("panel.csv") != artifact.expected.get("inputs/panel.csv"):
                    raise ValueError(f"Posttraining retained panel bytes differ: {path.name}")
                snapshot_digest = panel.get("source_manifest_sha256")
                if "inputs/source_snapshot_manifest.json" in artifact.expected:
                    _, retained_snapshot = _retained(package, artifact, "inputs/source_snapshot_manifest.json")
                    if retained_snapshot != snapshot_digest:
                        raise ValueError(f"Posttraining snapshot binding differs: {path.name}")
                artifact.binding = (panel_digest, snapshot_digest)
            results.append((method, artifact))
    return engineering, results


def _matches(artifact, method, engineering):
    snapshot, panel, folds = engineering["identity"]
    return artifact.binding == ((folds,) if method == "mainline" else (panel, snapshot))


def _verify_restored(root, digest):
    if root.is_symlink() or not root.is_dir() or (root / _RECEIPT).is_symlink():
        raise ValueError("Existing restore destination is not an ordinary directory")
    record = json.loads((root / _RECEIPT).read_text())
    if record.get("archive_sha256") != digest or not isinstance(record.get("files"), dict):
        raise ValueError("Existing restore receipt differs; preserve it and choose a new destination")
    payload = root / "payload"
    if payload.is_symlink() or not payload.is_dir() or {p.name for p in root.iterdir()} != {_RECEIPT, "payload"}:
        raise ValueError("Existing restore container inventory differs")
    actual = set()
    for folder, directories, files in os.walk(payload, followlinks=False):
        if any((Path(folder) / name).is_symlink() for name in directories):
            raise ValueError("Restored directory contains a symbolic link")
        for name in files:
            path = Path(folder) / name
            if not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError("Restored payload contains a link or non-ordinary file")
            relative = path.relative_to(payload).as_posix()
            actual.add(relative)
    if actual != set(record["files"]):
        raise ValueError("Restored inventory has changed; preserve it and choose a new destination")
    for name, expected in record["files"].items():
        _safe_name(name)
        with (payload / name).open("rb") as stream:
            if _stream(stream) != expected:
                raise ValueError("Restored bytes have changed; preserve them and choose a new destination")


def _extract(archive, destination, expected):
    # Stream Drive to a local temporary ZIP once; decompress only a new archive.
    with TemporaryDirectory(dir=destination, prefix=".restoring-") as temporary:
        temporary = Path(temporary)
        local = temporary / "source.zip"
        with archive.open("rb") as source, local.open("xb") as target:
            digest = _stream(source, target)
        final = destination / ("archive-" + digest[:24])
        if final.exists() or final.is_symlink():
            _verify_restored(final, digest)
            return final / "payload"
        stage = temporary / "restored"
        payload = stage / "payload"
        payload.mkdir(parents=True)
        checksums = {}
        with zipfile.ZipFile(local) as package:
            for name in _members(package):
                path = payload / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with package.open(name) as source, path.open("xb") as target:
                    checksums[name] = _stream(source, target)  # Reading to EOF checks the ZIP CRC.
        if any(checksums.get(name) != checksum for name, checksum in expected.items()):
            raise ValueError(f"Restored artifact SHA mismatch: {archive.name}; source ZIP is unchanged")
        (stage / _RECEIPT).write_text(json.dumps({"schema_version": 1, "archive_sha256": digest,
                                                "files": checksums}, sort_keys=True) + "\n")
        try:
            stage.rename(final)
        except FileExistsError:
            _verify_restored(final, digest)
        return final / "payload"


def restore_inputs(archive_dir, destination, run_id="") -> dict:
    """Restore one matching engineering group and its available completed results.

    ``run_id`` selects an engineering ZIP by filename, stem or its original run
    ID. Identical source/manifest copies are deduplicated; different experiments
    are never chosen by timestamp. Missing result families return empty strings.
    """
    source = Path(archive_dir).expanduser().resolve()
    target = Path(destination).expanduser().absolute()
    if not source.is_dir():
        raise ValueError("Archive directory does not exist")
    resolved = target.resolve()
    if (target.is_symlink() or resolved.is_relative_to(source)
            or resolved.is_relative_to(Path("/content/drive"))):
        raise ValueError("Restore destination must be local and outside the Drive/archive directory")
    groups, results = [], []
    # Only workbench export locations contain development ZIPs. Walking an
    # experiment recursively would traverse large checkpoints and formal test assets.
    archives = list(source.glob("*.zip"))
    experiments = source / "experiments"
    if experiments.is_dir() and not experiments.is_symlink():
        for experiment in experiments.iterdir():
            if experiment.is_dir() and not experiment.is_symlink():
                archives.extend(experiment.glob("*.zip"))
    for archive in sorted(archives):
        try:
            engineering, found = _scan(archive)
        except (zipfile.BadZipFile, KeyError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read archive {archive.name}; isolate or repair that archive") from exc
        groups.extend(engineering)
        results.extend(found)
    grouped = {}
    for group in groups:
        grouped.setdefault(group["identity"], []).append(group)
    selected = {key: value for key, value in grouped.items()
                if not run_id or any(run_id in group["aliases"] for group in value)}
    if len(selected) != 1:
        choices = ", ".join(sorted(group["archive"].name for group in groups)) or "none"
        raise ValueError("Choose one engineering group with run_id=<engineering ZIP filename>; available: " + choices)
    identity, copies = next(iter(selected.items()))
    engineering = copies[0]
    chosen = {}
    for method, artifact in results:
        matches = [key for key, values in grouped.items() if _matches(artifact, method, values[0])]
        if not matches:
            raise ValueError(f"Mixed sources: {artifact.archive.name} has no matching engineering package; "
                             "restore the corresponding engineering ZIP or isolate one matching set")
        if identity not in matches:
            continue
        chosen.setdefault(method, {}).setdefault(artifact.digest, artifact)
    for method, alternatives in chosen.items():
        if len(alternatives) > 1:
            raise ValueError(f"Multiple distinct {method} results match this engineering group; "
                             "place the intended result and engineering ZIPs in a separate directory")
    artifacts = list(engineering["artifacts"].values())
    selections = {method: next(iter(items.values())) for method, items in chosen.items()}
    artifacts.extend(selections.values())
    target.mkdir(parents=True, exist_ok=True)
    by_archive = {}
    for artifact in artifacts:
        by_archive.setdefault(artifact.archive, {}).update(
            {artifact.prefix + name: digest for name, digest in artifact.expected.items()})
    extracted = {path: _extract(path, target, expected) for path, expected in by_archive.items()}
    for artifact in artifacts:
        root = extracted[artifact.archive] / artifact.prefix
        for relative, expected in artifact.expected.items():
            with (root / relative).open("rb") as stream:
                if _stream(stream) != expected:
                    raise ValueError(f"Restored artifact SHA mismatch: {artifact.archive.name}; source ZIP is unchanged")
    engineering_root = extracted[engineering["archive"]] / engineering["prefix"]
    return {**{part: str(engineering_root / part) for part in ("snapshot", "panel", "folds")},
            **{method: str(extracted[selections[method].archive] / selections[method].prefix)
               if method in selections else "" for method in ("mainline", "posttraining")},
            "engineering_root": str(engineering_root)}
