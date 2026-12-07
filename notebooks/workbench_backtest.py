"""Retain development cost backtests without republishing large account ledgers.

The production runner owns all portfolio arithmetic and input validation. This
helper only binds the two validation families, remembers published packages and
reports their actual states. It does not fit, download or open the holdout.
"""

from collections import Counter
import json
from pathlib import Path

from stockrank.backtest.adapters import preflight_binding
from stockrank.backtest.runner import run_backtest, verify_backtest
from stockrank.data import sha256_file, verify_snapshot
from stockrank.posttraining.artifacts import write_json


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _path(value, name):
    if value is None or not str(value).strip():
        raise ValueError(f"{name} requires an explicit nonempty directory")
    return Path(value).expanduser().resolve()


def _inputs(sources, snapshot):
    identities, panels = {}, []
    origin = None
    for family, source in sources.items():
        manifest, _, _, digest, current_origin = preflight_binding(
            family, "validation", source, snapshot)
        prefix = "inputs/folds/" if family == "mainline" else "inputs/"
        # Both families must evaluate exactly the same original engineering
        # panel. Equal ticker counts or a recreated snapshot are insufficient.
        panels.append(tuple(sha256_file(source / (prefix + name))
                            for name in ("source_panel_manifest.json", "panel.csv")))
        identities[family] = sha256_file(source / "manifest.json")
        if manifest.get("status") != "completed" or current_origin not in {"market", "synthetic"}:
            raise ValueError("Backtests require completed validation with a known data origin")
        if origin is not None and origin != current_origin:
            raise ValueError("The two validation families have conflicting data origins")
        origin = current_origin
        identities["snapshot"] = digest
    if panels[0] != panels[1]:
        raise ValueError("Both validation families must retain the same original panel SHA-256")
    return identities, origin


def _backtest(family, source, snapshot, output, state, origin):
    parent = output / family
    if parent.is_symlink():
        raise ValueError("Backtest directories must not be symbolic links")
    entries = list(parent.iterdir()) if parent.exists() else []
    if any(p.is_symlink() or not p.is_dir() for p in entries):
        raise ValueError(f"Ambiguous or unfinished {family} backtest outputs; inspect retained files")
    # Native TemporaryDirectory may survive a hard process termination. Keep
    # it as unfinished evidence; only published siblings can be reused. A new
    # run can restart this accounting calculation without deleting that tree.
    builds = [p for p in entries if p.name.startswith(".backtest-")]
    children = [p for p in entries if p not in builds]
    if len(children) > 1:
        raise ValueError(f"Ambiguous {family} backtest packages; inspect retained files")
    saved = state["backtests"].get(family)
    if saved:
        root = (output / saved["relative_path"]).resolve()
        if root.parent != parent or children != [root]:
            raise ValueError("Saved backtest path differs from its retained output directory")
        if sha256_file(root / "manifest.json") != saved["manifest_sha256"]:
            raise ValueError("Saved backtest manifest SHA-256 changed")
    elif children:
        # A process may die after native atomic publication and before this
        # small index update. Adopt only its unique, fully verified package.
        root = children[0]
    else:
        root = None
    if root is not None:
        verify_snapshot(source)
        verify_snapshot(snapshot)
        manifest = verify_backtest(family, root)
        disposition = "reused"
    else:
        root = Path(run_backtest(family, "validation", source, snapshot, parent)).resolve()
        if root.parent != parent or root.is_symlink():
            raise ValueError("Native backtest returned an unexpected output path")
        manifest = _read(root / "manifest.json")
        disposition = "created"
    if (manifest.get("artifact_type") != "backtest" or manifest.get("family") != family
            or manifest.get("source_kind") != "validation"
            or manifest.get("purpose") != "development_validation"
            or manifest.get("origin") != origin
            or manifest.get("holdout_accessed") is not False
            or manifest.get("models_fitted") is not False
            or manifest.get("status") not in {"completed", "completed_with_invalid_accounts"}
            or manifest.get("source_manifest_sha256") != state["sources"][family]
            or manifest.get("snapshot_manifest_sha256") != state["sources"]["snapshot"]):
        raise ValueError("Backtest does not describe these exact development inputs")
    if manifest.get("files", {}).get("summary.json") != sha256_file(root / "summary.json"):
        raise ValueError("Backtest summary SHA-256 mismatch")
    accounts = _read(root / "summary.json")["accounts"]
    if not accounts or len(accounts) != manifest.get("account_count"):
        raise ValueError("Backtest has no accounts or an inconsistent account count")
    record = {"relative_path": root.relative_to(output).as_posix(),
              "manifest_sha256": sha256_file(root / "manifest.json"),
              "status": manifest["status"]}
    state["backtests"][family] = record
    write_json(output / "index.json", state)
    domain = manifest.get("calendar_and_prices", {})
    return {**record, "path": str(root), "status": manifest["status"],
            "disposition": disposition, "origin": origin,
            "retained_unpublished_builds": sorted(p.name for p in builds),
            "source_manifest_sha256": state["sources"][family],
            "snapshot_manifest_sha256": state["sources"]["snapshot"],
            "account_count": len(accounts),
            "account_status_counts": dict(Counter(row["status"] for row in accounts)),
            "invalid_reason_counts": dict(Counter(str(row.get("reason", "unknown"))
                for row in accounts if row["status"] != "completed")),
            "cost_bps": manifest["cost_bps"],
            "coverage_scope": domain.get("coverage_scope"),
            "entry_start": domain.get("entry_start"),
            "entry_end_exclusive": domain.get("entry_end_exclusive")}


def run_development_backtests(mainline, posttraining, snapshot, output_dir) -> dict:
    """Run both native validation backtests, or verify their saved generations.

    Keep this outside the lightweight evaluation route. Reusing a saved package
    performs the native integrity and arithmetic replay in temporary storage;
    it does not publish another retained ledger or duplicate its input copies.
    A different source tuple requires a different output directory.
    """
    sources = {"mainline": _path(mainline, "mainline"),
               "posttraining": _path(posttraining, "posttraining")}
    snapshot = _path(snapshot, "snapshot")
    output = _path(output_dir, "output_dir")
    if any(output.is_relative_to(path) or path.is_relative_to(output)
           for path in (*sources.values(), snapshot)):
        raise ValueError("Backtest output must not overlap immutable input directories")
    identities, origin = _inputs(sources, snapshot)
    index = output / "index.json"
    state = _read(index) if index.is_file() else {
        "schema_version": 1, "sources": identities, "backtests": {}}
    if (state.get("schema_version") != 1 or state.get("sources") != identities
            or not isinstance(state.get("backtests"), dict)
            or not set(state["backtests"]) <= set(sources)):
        raise ValueError("This output directory is bound to different inputs; use a new directory")
    output.mkdir(parents=True, exist_ok=True)
    write_json(index, state)
    result = {"schema_version": 1, "purpose": "development_validation_backtests",
              "sources": identities, "origin": origin, "models_fitted": False,
              "holdout_accessed": False, "backtests": {},
              "interpretation": "开发验证期已参与选参；含成本回测不是独立测试，合成来源不代表市场表现。"}
    for family, source in sources.items():
        print(f"Development backtest {family}: running or verifying retained package", flush=True)
        result["backtests"][family] = _backtest(family, source, snapshot, output, state, origin)
    result["status"] = ("completed" if all(row["status"] == "completed"
        for row in result["backtests"].values()) else "completed_with_invalid_accounts")
    write_json(output / "summary.json", result)
    lines = ["# 开发期含成本回测", "", result["interpretation"], "",
             f"来源：{origin}。结果索引：index.json。", "",
             "| 路线 | 状态 | 账户数 | 成本（bp） | 原生产物 |",
             "| --- | --- | ---: | --- | --- |"]
    for family, row in result["backtests"].items():
        lines.append(f"| {family} | {row['status']} | {row['account_count']} | "
                     f"{row['cost_bps']} | {row['relative_path']} |")
    lines.extend(["", "完整订单、成交、持仓与净值保留在各原生包中；此摘要不加载大账本。", ""])
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return result
