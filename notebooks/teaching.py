"""Shared notebook control and display; calculations run in the locked project Python."""

from datetime import datetime, timezone
import hashlib
import html
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from uuid import uuid4
import zipfile


LESSONS = {
    "stage0": "00_engineering.ipynb",
    "stage1": "01_data_and_features.ipynb",
    "stage2": "02_splits_preprocessing.ipynb",
    "stage3": "03_models_validation.ipynb",
    "stage4": "04_final_fit_persistence.ipynb",
    "stage5": "05_evaluation_uncertainty.ipynb",
    "stage6": "06_backtest_costs.ipynb",
    "stage7": "07_freeze_reproduction.ipynb",
    "stage_e": "08_powell_extension.ipynb",
}
UV_VERSION = "0.13.6"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


_IMPORTED_SOURCE_SHA256 = _sha256(__file__)


def _name(value):
    if not isinstance(value, str) or re.fullmatch(r"[a-z0-9][a-z0-9_]*", value) is None:
        raise ValueError("Use a lowercase step/figure name containing letters, digits and underscores")
    return value


def _json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


class TeachingSession:
    """Run isolated synthetic lesson steps and retain auditable teaching artifacts."""

    def __init__(self, repo, lesson, *, output_root=None):
        if lesson not in LESSONS:
            raise ValueError("Unknown teaching lesson")
        self.repo = Path(repo).resolve()
        if not (self.repo / "pyproject.toml").is_file() or not (self.repo / "src/stockrank").is_dir():
            raise ValueError("Expected the stockrank repository checkout")
        self.lesson = lesson
        self.project_python = self.repo / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        self.run_dir = Path(output_root or self.repo / "data/teaching_runs").resolve() / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + lesson + "-" + uuid4().hex[:8])
        self.env = os.environ.copy()
        for key in ("VIRTUAL_ENV", "PYTHONPATH", "UV_PROJECT_ENVIRONMENT"):
            self.env.pop(key, None)
        self.env["UV_CACHE_DIR"] = str(self.repo / ".cache/uv")
        # Project reports render offscreen; the kernel's inline backend lives in another environment.
        self.env["MPLBACKEND"] = "Agg"
        self.ready = False
        self.files = set()
        self.artifact_hashes = {}

    def prepare(self):
        """Provision locked project dependencies separately from the notebook kernel."""
        if Path(sys.prefix).resolve() == (self.repo / ".venv").resolve():
            raise RuntimeError("请使用项目 .venv 之外的独立 notebook 内核，避免 uv 同步卸载当前内核。")
        if _sha256(__file__) != _IMPORTED_SOURCE_SHA256:
            raise RuntimeError("共享教学代码已改变；请重启 notebook 内核后重新运行。")
        if self.ready:
            return
        uv_path = shutil.which("uv")
        command = [uv_path] if uv_path else [sys.executable, "-m", "uv"]
        probe = subprocess.run(command + ["--version"], capture_output=True, text=True,
                               check=False, env=self.env)
        if probe.returncode or probe.stdout.split()[1:2] != [UV_VERSION]:
            # Install the controller in the independent notebook kernel, not the project venv.
            if importlib.util.find_spec("pip") is None:
                subprocess.run([sys.executable, "-m", "ensurepip", "--upgrade"], check=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "uv==" + UV_VERSION], check=True)
            command = [sys.executable, "-m", "uv"]
        subprocess.run(command + ["sync", "--frozen", "--python", "3.12"], cwd=self.repo,
                       env=self.env, check=True)
        versions = subprocess.check_output([
            str(self.project_python), "-c",
            "import sys,json,importlib.metadata as m; print(json.dumps({'python':sys.version,"
            "'packages':{n:m.version(n) for n in ('numpy','pandas','scikit-learn','lightgbm')}}))",
        ], cwd=self.repo, env=self.env, text=True)
        source_paths = [self.repo / "uv.lock", self.repo / "notebooks" / LESSONS[self.lesson],
                        self.repo / "notebooks/teaching.py", self.repo / "notebooks/lesson_runner.py",
                        self.repo / "notebooks/_teaching_bootstrap.py",
                        self.repo / "notebooks/lessons" / (self.lesson + ".py")]
        if self.lesson in {"stage6", "stage7"}:
            source_paths.extend([self.repo / "notebooks/lessons/stage6_inputs.py",
                                 self.repo / "notebooks/support.py"])
        if self.lesson == "stage7":
            source_paths.append(self.repo / "notebooks/lessons/stage7_inputs.py")
        # Extension modules are nested; recording only top-level files misses their edits.
        source_paths.extend(sorted((self.repo / "src/stockrank").rglob("*.py")))
        self.metadata = {
            "purpose": "independent_synthetic_teaching", "lesson": self.lesson,
            "synthetic": True, "holdout_accessed": False,
            "holdout_scope": "real_market", "synthetic_holdout_exercise": self.lesson == "stage7",
            "git_commit": self._git("rev-parse", "HEAD"),
            "git_branch": self._git("branch", "--show-current"),
            "git_worktree_dirty": bool(self._git("status", "--porcelain")),
            "project_environment": json.loads(versions),
            "source_sha256": {p.relative_to(self.repo).as_posix(): _sha256(p) for p in source_paths},
        }
        self.run_dir.mkdir(parents=True, exist_ok=False)
        _json(self.run_dir / "session.json", self.metadata)
        self.files.add(self.run_dir / "session.json")
        self.ready = True
        print("SYNTHETIC 教学实验；不下载行情、不读取真实训练/测试数据。")
        print("代码：", self.metadata["git_commit"], "未提交修改：", self.metadata["git_worktree_dirty"])
        print("计算环境：", self.metadata["project_environment"])
        print("产物目录：", self.run_dir)

    def _git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.repo, text=True).strip()

    def _require_ready(self):
        if not self.ready:
            raise RuntimeError("Run the shared setup cell (lab.prepare) first")

    def run(self, lesson, step):
        """Run one explicitly named lesson step; repeated cells keep separate records."""
        self._require_ready()
        if lesson != self.lesson:
            raise ValueError("The step must belong to this notebook's lesson")
        _name(step)
        # Saving notebook output is allowed; changed calculation code requires a new session.
        for relative, expected in self.metadata["source_sha256"].items():
            if not relative.endswith(".ipynb") and _sha256(self.repo / relative) != expected:
                raise RuntimeError("计算源码或锁文件已改变；请重启内核并新建教学会话：" + relative)
        target = self.run_dir / f"{step}-{uuid4().hex[:8]}.json"
        result = subprocess.run([
            str(self.project_python), str(self.repo / "notebooks/lesson_runner.py"),
            "--lesson", lesson, "--step", step, "--output", str(target),
        ], cwd=self.repo, env=self.env, capture_output=True, text=True, check=False)
        if result.returncode:
            failure = self.run_dir / f"{step}-failed-{uuid4().hex[:8]}.json"
            _json(failure, {"lesson": lesson, "step": step, "status": "failed",
                            "stdout": result.stdout, "stderr": result.stderr})
            self.files.add(failure)
            raise RuntimeError(f"{lesson}/{step} failed; details: {failure}\n{result.stderr}")
        if result.stderr:
            print(result.stderr, file=sys.stderr, end="")
        record = json.loads(target.read_text(encoding="utf-8"))
        if (record.get("lesson") != lesson or record.get("step") != step
                or record.get("synthetic") is not True):
            raise ValueError("Unexpected lesson output metadata")
        self.files.add(target)
        print(f"{lesson}/{step}: SYNTHETIC calculation and embedded checks passed")
        return record["data"]

    @staticmethod
    def table(rows, columns=None):
        """Render JSON records without importing project pandas into the kernel."""
        from IPython.display import HTML, display

        if not rows:
            print("没有可展示的行")
            return
        columns = columns or list(rows[0])
        head = "".join("<th>" + html.escape(str(c)) + "</th>" for c in columns)
        body = "".join("<tr>" + "".join(
            "<td>" + html.escape(str(row.get(c, ""))) + "</td>" for c in columns) + "</tr>"
            for row in rows)
        display(HTML("<div style='overflow:auto'><table><thead><tr>" + head +
                     "</tr></thead><tbody>" + body + "</tbody></table></div>"))

    def figure(self, fig, name):
        """Mark synthetic figures and save shareable PNG/PDF versions outside Git."""
        self._require_ready()
        _name(name)
        import matplotlib.pyplot as plt

        # Tight bounds include labels and external legends; their units are inches.
        fig.canvas.draw()
        content_bounds = fig.get_tightbbox(fig.canvas.get_renderer())
        footer_y = (content_bounds.y0 - 10 / 72) / fig.get_size_inches()[1]
        fig.text(.99, footer_y, f"SYNTHETIC teaching | {self.lesson} | {self.metadata['git_commit'][:7]}",
                 ha="right", va="top", fontsize=8, color="#555555")
        suffix = uuid4().hex[:8]
        for extension in ("png", "pdf"):
            path = self.run_dir / f"{name}-{suffix}.{extension}"
            fig.savefig(path, dpi=160, bbox_inches="tight")
            self.files.add(path)
        plt.show()
        plt.close(fig)

    def include_artifact_tree(self, path):
        """Register a verified artifact tree inside this session, preserving relative paths."""
        self._require_ready()
        root = Path(path).resolve()
        if not root.is_relative_to(self.run_dir) or root == self.run_dir:
            raise ValueError("Artifact tree must be a child directory of this teaching session")
        manifest_path = root / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError("Artifact manifest must be a regular file")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        hashes = manifest.get("files")
        if not isinstance(hashes, dict) or not hashes:
            raise ValueError("Artifact manifest must list file hashes")
        registered = {manifest_path: _sha256(manifest_path)}
        for relative, expected in hashes.items():
            if (not isinstance(relative, str) or Path(relative).is_absolute()
                    or ".." in Path(relative).parts or not isinstance(expected, str)
                    or re.fullmatch(r"[0-9a-f]{64}", expected) is None):
                raise ValueError("Artifact manifest contains an escaped path or invalid hash")
            candidate = (root / relative).resolve()
            if not candidate.is_relative_to(root) or not candidate.is_file():
                raise ValueError("Artifact manifest contains a missing or escaped file")
            if _sha256(candidate) != expected:
                raise ValueError("Artifact SHA-256 mismatch: " + relative)
            registered[candidate] = expected
        self.files.update(registered)
        self.artifact_hashes.update(registered)

    def export(self, *, download=False):
        """Save a teaching ZIP; optionally request its download in a Colab browser."""
        self._require_ready()
        if type(download) is not bool:
            raise TypeError("download 必须是 True 或 False，不能是字符串或数字。")
        for path, expected in self.artifact_hashes.items():
            if not path.resolve().is_relative_to(self.run_dir) or _sha256(path) != expected:
                raise ValueError("Registered artifact changed before export: " + str(path))
        plotting = {name: importlib.metadata.version(name) for name in ("numpy", "matplotlib")}
        manifest = {**self.metadata, "plotting_environment": plotting,
                    "files": {p.relative_to(self.run_dir).as_posix(): _sha256(p)
                              for p in sorted(self.files)}}
        manifest_path = self.run_dir / "manifest.json"
        _json(manifest_path, manifest)
        archive = self.run_dir / f"{self.lesson}-teaching-{uuid4().hex[:8]}.zip"
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as package:
            for path in [*sorted(self.files), manifest_path]:
                package.write(path, path.relative_to(self.run_dir).as_posix())
        print("教学产物 ZIP：", archive)
        print("SHA-256：", _sha256(archive))
        try:
            from google.colab import files as colab_files
        except ImportError:
            colab_files = None
        if colab_files is not None:
            if download:
                try:
                    colab_files.download(str(archive))
                except Exception as exc:
                    print(f"Colab 下载请求失败（{type(exc).__name__}: {exc}）；ZIP 已保存，可从左侧文件列表下载。")
                else:
                    print("已向 Colab 浏览器请求下载；请确认浏览器实际保存了 ZIP。")
            else:
                print("Colab 可从左侧文件列表下载；需要浏览器下载时设 download=True。")
        else:
            if download:
                print("当前不是 Colab，未发起浏览器下载；ZIP 已保存到上述路径。")
            try:
                from IPython.display import FileLink, display
                display(FileLink(str(archive)))
            except ImportError:
                pass
        print("运行时结束前保存 ZIP；归档路径仍作为返回值提供。")
        return str(archive)
