"""Canonical startup cell copied into each standalone teaching notebook."""

import getpass
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def is_project(path):
    return (path / "pyproject.toml").is_file() and (path / "src/stockrank").is_dir()


def clone_teaching_repository(destination):
    token = getpass.getpass("GitHub 本仓库 Contents: Read token（隐藏输入，不保存）：")
    if not token:
        raise ValueError("请提供只读凭据，或设置 REPO_PATH 使用已有 checkout。")
    env = os.environ.copy()
    env.update(STOCKRANK_GITHUB_TOKEN=token, GIT_TERMINAL_PROMPT="0")
    try:
        with tempfile.TemporaryDirectory(prefix="stockrank-teaching-git-") as directory:
            askpass = Path(directory) / "askpass.py"
            askpass.write_text(
                "#!/usr/bin/env python3\nimport os, sys\n"
                "print('x-access-token' if 'username' in sys.argv[1].lower() "
                "else os.environ['STOCKRANK_GITHUB_TOKEN'])\n", encoding="utf-8")
            askpass.chmod(0o700)
            env["GIT_ASKPASS"] = str(askpass)
            subprocess.run([
                "git", "-c", "credential.helper=", "clone", "--single-branch", "--branch", REPO_REF,
                "https://github.com/NobunagaK/ridge-lightgbm-stock-prediction.git", str(destination),
            ], env=env, check=True)
    finally:
        env.pop("STOCKRANK_GITHUB_TOKEN", None)
        token = None


if REPO_PATH:
    REPO = Path(REPO_PATH).expanduser().resolve()
    if not is_project(REPO):
        raise ValueError("REPO_PATH 不是项目 checkout。")
else:
    REPO = next((path for path in (Path.cwd(), *Path.cwd().parents) if is_project(path)), None)
    if REPO is None:
        REPO = (Path("/content") if Path("/content").is_dir() else Path.cwd()) / "ridge-lightgbm-stock-prediction"
        if not is_project(REPO):
            if REPO.exists():
                raise ValueError("目标目录存在但不是项目；请填写 REPO_PATH。")
            clone_teaching_repository(REPO)
    REPO = REPO.resolve()

commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
if EXPECTED_COMMIT and commit != EXPECTED_COMMIT:
    raise ValueError("checkout 与 EXPECTED_COMMIT 不一致；已有目录不会自动切换或拉取。")
if not (REPO / "notebooks/teaching.py").is_file() or not (REPO / "notebooks/lessons" / (LESSON + ".py")).is_file():
    raise RuntimeError("当前 checkout 缺少教学文件；请先取得包含教学文件的代码版本，或用 REPO_PATH 指向该版本。")
sys.path.insert(0, str(REPO))
from notebooks import teaching as teaching_runtime

if Path(teaching_runtime.__file__).resolve() != (REPO / "notebooks/teaching.py").resolve():
    raise RuntimeError("内核已加载另一 checkout 的教学模块；请重启内核后使用新的 REPO_PATH。")

lab = teaching_runtime.TeachingSession(REPO, LESSON)
lab.prepare()
try:
    import numpy as np
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise RuntimeError("请在独立 notebook 内核运行 %pip install matplotlib 后重试；不要安装到项目 .venv。") from exc
