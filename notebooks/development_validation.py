"""Run or reuse development validation from the project's locked environment.

Reuse requires the original snapshot and panel, plus the original folds for the
mainline. The extension verifies its own retained splits; supplied mainline folds
must still bind the same panel. Exact lineage preserves the joint-freeze contract.
This module neither downloads nor extracts ZIPs.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path

from stockrank.data import sha256_file
from stockrank.features import FEATURE_GROUPS
from stockrank.folds import verify_folds
from stockrank.panel import panel_provenance, snapshot_provenance
from stockrank.posttraining.runner import run_posttraining, verify_posttraining
from stockrank.posttraining.artifacts import write_json
from stockrank.splits import load_panel
from stockrank.validation import run_validation, validation_plan, verify_selection, verify_validation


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


@contextmanager
def _run_lock(run_dir, method):
    import fcntl

    run_dir.mkdir(parents=True, exist_ok=True)
    lock = run_dir / ("." + method + "-validation.lock")
    if lock.is_symlink():
        raise ValueError("验证锁不能是符号链接。")
    with lock.open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("该方法仍有活动验证进程；不能同时重新运行。") from exc
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _inventory(root):
    files = {}
    if root.is_symlink() or not root.is_dir():
        raise ValueError("中断证据目录必须保留为普通目录。")
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("中断证据不能包含链接或特殊文件。")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = sha256_file(path)
    return files


def _before_downstream(run_dir):
    names = ("development_evaluation", "formal", "formal_result.json", "evaluation", "evaluations",
             "backtest", "backtests", "freeze", "freezes", "bindings", "final_models", "holdout", "tests", "reports")
    if any((run_dir / name).exists() or (run_dir / name).is_symlink() for name in names):
        raise ValueError("当前实验已有下游评价或正式研究记录，禁止重新运行主线开发验证。")
    index = run_dir / "experiment.json"
    if index.exists() and {"开发评价", "正式研究"}.intersection(_read(index).get("stages", {})):
        raise ValueError("当前实验索引已进入下游评价或正式研究，禁止重新运行主线开发验证。")


def _interrupted_mainline(root, identity):
    _check_binding("mainline", root, identity)
    verify_folds(root / "inputs/folds")
    plan, trials = _read(root / "plan.json"), _read(root / "trials.json")
    if (plan != validation_plan() or not isinstance(trials, list) or len(trials) != len(plan)
            or any(not isinstance(row, dict) for row in trials)
            or any(any(row.get(key) != value for key, value in expected.items())
                   for expected, row in zip(plan, trials))):
        raise ValueError("无法确认中断记录属于完整的192项原始验证计划。")
    allowed = {"completed", "failed", "cancelled", "not_run", "pending", "running"}
    counts = {status: sum(row.get("status") == status for row in trials) for status in allowed}
    if sum(counts.values()) != 192:
        raise ValueError("中断记录包含未知拟合状态。")
    manifest_path, selection_path = root / "manifest.json", root / "selection.json"
    selection = _read(selection_path) if selection_path.exists() else None
    if manifest_path.exists():
        header = verify_validation(root)
        if (header.get("status") != "cancelled" or header.get("holdout_accessed") is not False
                or selection is None or selection.get("status") != "cancelled"
                or not str(selection.get("error", "")).startswith("KeyboardInterrupt:")):
            raise ValueError("只允许明确中断的主线包；failed或没有胜者不能借此重新运行。")
        reason = "native_cancelled_keyboard_interrupt"
    else:
        if (selection is not None and (selection.get("status") != "cancelled"
                                      or not str(selection.get("error", "")).startswith("KeyboardInterrupt:"))
                or not any(counts[name] for name in ("pending", "running", "not_run", "cancelled"))):
            raise ValueError("无manifest且无明确未结束记录，不能确认是中断；保留现场人工检查。")
        reason = "missing_manifest_with_unfinished_registered_trials"
    return reason, counts


def _history(run_dir, destination, identity):
    path = run_dir / "mainline_restart.json"
    if not path.exists():
        return {"schema_version": 1, "purpose": "explicit_mainline_restarts", "identity": identity, "attempts": []}
    history = _read(path)
    if (history.get("schema_version") != 1 or history.get("purpose") != "explicit_mainline_restarts"
            or history.get("identity") != identity or not isinstance(history.get("attempts"), list)):
        raise ValueError("重跑记录不属于同一原始输入，不能替换或清空历史。")
    seen = set()
    for attempt in history["attempts"]:
        name = attempt.get("original_id")
        if (not isinstance(name, str) or Path(name).name != name or name in {".", ".."} or name in seen
                or _inventory(destination / name) != attempt.get("files")):
            raise ValueError("原中断包证据已变化；禁止忽略历史或选择新的结果。")
        seen.add(name)
    return history


def develop(method, action, *, run_dir, snapshot_dir, panel_dir, folds_dir, existing=None,
            restart_incomplete=False) -> Path:
    """Execute one explicit action; repeated runs reuse a matching complete result.

    ``reuse`` takes an exact unpacked, completed validation directory and never
    trains. ``run`` owns one method directory inside this session. It refuses
    ambiguous/failed results. ``restart_incomplete=True`` explicitly permits a
    new full 192-fit mainline run after a confirmed interruption, before local
    downstream work; old packages and their hashes stay at their original paths.
    Extension resume still uses its native code/environment/input checks.
    The Notebook gates its optional ``off`` setting before calling this function.
    """
    if type(restart_incomplete) is not bool:
        raise ValueError("restart_incomplete 必须是布尔值。")
    if restart_incomplete and (method, action) != ("mainline", "run"):
        raise ValueError("restart_incomplete 仅用于 mainline + run。")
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
    with _run_lock(destination.parent, method):
        return _run(method, destination, snapshot, panel, folds, identity, restart_incomplete)


def _run(method, destination, snapshot, panel, folds, identity, restart_incomplete):
    history = _history(destination.parent, destination, identity) if method == "mainline" else None
    superseded = {entry["original_id"] for entry in history["attempts"]} if history else set()
    children = [path for path in destination.iterdir() if path.name not in superseded] if destination.exists() else []
    if len(children) > 1 or any(not child.is_dir() or child.is_symlink() for child in children):
        raise ValueError("当前方法目录含多个或不明确的结果；请核对后用 reuse 指定单个已完成包。")
    if children:
        root = children[0]
        manifest = _read(root / "manifest.json") if (root / "manifest.json").is_file() else {}
        if manifest.get("status") == "completed":
            return _completed(method, root, identity)
        if method == "mainline":
            if not restart_incomplete:
                raise ValueError("已有主线结果未完成；不会自动再启动192次拟合，检查后须显式restart_incomplete=True。")
            _before_downstream(destination.parent)
            reason, counts = _interrupted_mainline(root, identity)
            history["attempts"].append({"original_id": root.name, "reason": reason,
                "authorized_utc": datetime.now(timezone.utc).isoformat(), "trial_status_counts": counts,
                "files": _inventory(root), "replacement": "new_full_192_fit_run"})
            write_json(destination.parent / "mainline_restart.json", history)
            print(f"保留中断包 {root}；显式重新执行完整192项验证，不是继续原拟合检查点。", flush=True)
            result = run_validation(folds, destination)
        else:
            if manifest.get("status") not in {None, "interrupted"} or not (root / "run.json").is_file():
                raise ValueError("已有阶段 E 结果不支持自动恢复；请先检查失败状态和保留的运行目录。")
            _check_binding(method, root, identity)
            result = run_posttraining(panel, destination, source_snapshot=snapshot, resume=root)
    elif method == "mainline":
        if superseded and not restart_incomplete:
            raise ValueError("中断包已留档但新运行尚未开始；须显式restart_incomplete=True才能重跑。")
        _before_downstream(destination.parent)
        result = run_validation(folds, destination)
    else:
        result = run_posttraining(panel, destination, source_snapshot=snapshot)
    return _completed(method, Path(result).resolve(), identity)
