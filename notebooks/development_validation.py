"""Run or reuse development validation from the project's locked environment.

Reuse requires the original snapshot and panel, plus the original folds for the
mainline. The extension verifies its own retained splits; supplied mainline folds
must still bind the same panel. Exact lineage preserves the joint-freeze contract.
This module neither downloads nor extracts ZIPs.
"""

import json
from pathlib import Path

from stockrank.data import sha256_file
from stockrank.features import FEATURE_GROUPS
from stockrank.folds import verify_folds
from stockrank.panel import panel_provenance, snapshot_provenance
from stockrank.posttraining.runner import run_posttraining, verify_posttraining
from stockrank.splits import load_panel
from stockrank.validation import run_validation, verify_selection, verify_validation


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _original_inputs_error():
    return ValueError(
        "验证结果与当前原始输入 SHA-256 不一致；请使用同一次工程 ZIP 中的原始 "
        "snapshot、panel 和 folds。重新生成的相似面板不能替代原产物。")


def _verified_inputs(snapshot, panel, folds):
    source = snapshot_provenance(snapshot)
    if (source.get("data_origin", {}).get("kind") != "market"
            or source.get("status") != "checks_passed"
            or source.get("purpose") != "development"
            or source.get("request", {}).get("start") != "2015-01-01"
            or source.get("request", {}).get("end") != "2024-01-01"
            or source.get("calendar") != "XNYS"):
        raise ValueError("真实开发验证需要核验通过的 market 开发快照（2015–2023），不接收合成或测试期输入。")
    panel_manifest = panel_provenance(panel, source_snapshot=snapshot)
    groups = {name: list(features) for name, features in FEATURE_GROUPS.items()}
    if (panel_manifest.get("data_origin", {}).get("kind") != "market"
            or panel_manifest.get("audit", {}).get("status") != "checks_passed"
            or panel_manifest.get("feature_groups") != groups
            or len(source.get("tickers", {})) != 50
            or panel_manifest.get("universe_sha256") != source.get("tickers_file_sha256")
            or not panel_manifest.get("universe_sha256")):
        raise ValueError("开发面板须绑定同一个已核验的 50 股市场快照与固定特征协议。")
    # load_panel checks every row's timestamps and rejects holdout observations.
    rows = load_panel(panel / "panel.csv")
    if len(rows) != panel_manifest["audit"].get("rows"):
        raise ValueError("面板行数与审计记录不一致。")
    fold_manifest = verify_folds(folds)
    identity = {"snapshot": sha256_file(snapshot / "manifest.json"),
                "panel": sha256_file(panel / "manifest.json"),
                "panel_csv": sha256_file(panel / "panel.csv"),
                "folds": sha256_file(folds / "manifest.json")}
    if (fold_manifest.get("source_panel_manifest_sha256") != identity["panel"]
            or fold_manifest.get("source_panel_csv_sha256") != identity["panel_csv"]
            or fold_manifest.get("holdout_accessed") is not False):
        raise _original_inputs_error()
    return identity


def _check_binding(method, root, identity):
    retained = root / "inputs" / ("folds" if method == "mainline" else "")
    if (sha256_file(retained / "source_panel_manifest.json") != identity["panel"]
            or sha256_file(retained / "panel.csv") != identity["panel_csv"]):
        raise _original_inputs_error()
    panel = _read(retained / "source_panel_manifest.json")
    if panel.get("source_manifest_sha256") != identity["snapshot"]:
        raise _original_inputs_error()
    if method == "mainline" and sha256_file(retained / "manifest.json") != identity["folds"]:
        raise _original_inputs_error()


def _completed(method, root, identity):
    manifest = verify_validation(root) if method == "mainline" else verify_posttraining(root)
    if manifest.get("status") != "completed" or manifest.get("holdout_accessed") is not False:
        raise ValueError("只可复用已完成的开发验证包；失败或中断结果不会自动当作成功。")
    if method == "mainline":
        verify_selection(root)
    elif manifest.get("mode") != "research" or manifest.get("synthetic") is not False:
        raise ValueError("阶段 E 须为真实市场的完整 research 预算，不能复用 teaching 结果。")
    _check_binding(method, root, identity)
    return root


def develop(method, action, *, run_dir, snapshot_dir, panel_dir, folds_dir, existing=None) -> Path:
    """Execute one explicit action; repeated runs reuse a matching complete result.

    ``reuse`` takes an exact unpacked, completed validation directory and never
    trains. ``run`` owns one method directory inside this session. It refuses
    ambiguous/failed results and resumes only a retained extension run, letting
    the upstream runner enforce its original code, environment and input hashes.
    The Notebook gates its optional ``off`` setting before calling this function.
    """
    if method not in {"mainline", "posttraining"} or action not in {"run", "reuse"}:
        raise ValueError("method 必须为 mainline/posttraining，action 必须为 run/reuse。")
    if action == "run" and existing not in {None, ""}:
        raise ValueError("run 不接收 existing 路径；复用已完成结果请改为 reuse。")
    if action == "reuse" and (existing is None or not str(existing).strip()):
        raise ValueError("reuse 需要精确的已解包验证目录，目录内应直接包含 manifest.json。")
    snapshot, panel, folds = (Path(value).expanduser().resolve()
                              for value in (snapshot_dir, panel_dir, folds_dir))
    identity = _verified_inputs(snapshot, panel, folds)
    if action == "reuse":
        root = Path(existing).expanduser().resolve()
        if not (root / "manifest.json").is_file():
            raise ValueError("reuse 路径应是含 manifest.json 的单个验证包，不是 ZIP 或其父目录。")
        return _completed(method, root, identity)

    destination = Path(run_dir).expanduser().resolve() / (method + "_validation")
    if any(destination.is_relative_to(source) for source in (snapshot, panel, folds)):
        raise ValueError("验证输出不能写入不可变输入目录。")
    children = list(destination.iterdir()) if destination.exists() else []
    if len(children) > 1 or any(not child.is_dir() or child.is_symlink() for child in children):
        raise ValueError("当前方法目录含多个或不明确的结果；请核对后用 reuse 指定单个已完成包。")
    if children:
        root = children[0]
        manifest = _read(root / "manifest.json") if (root / "manifest.json").is_file() else {}
        if manifest.get("status") == "completed":
            return _completed(method, root, identity)
        if method == "mainline":
            raise ValueError("已有主线结果未完成；不会自动再启动 192 次拟合，请先检查原运行。")
        if manifest.get("status") not in {None, "interrupted"} or not (root / "run.json").is_file():
            raise ValueError("已有阶段 E 结果不支持自动恢复；请先检查失败状态和保留的运行目录。")
        _check_binding(method, root, identity)
        result = run_posttraining(panel, destination, source_snapshot=snapshot, resume=root)
    elif method == "mainline":
        result = run_validation(folds, destination)
    else:
        result = run_posttraining(panel, destination, source_snapshot=snapshot)
    return _completed(method, Path(result).resolve(), identity)
