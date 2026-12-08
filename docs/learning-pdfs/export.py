#!/usr/bin/env python3
"""Export the current learning sources without replacing the historical PDFs.

Requires Python 3.10+, Pandoc, XeLaTeX, Graphviz, Noto CJK fonts and PyMuPDF.
See README.md for the local dependency list and an example invocation.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import quote, unquote, urlsplit
import zipfile


ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "docs/learning"
REMOTE = "https://github.com/NobunagaK/ridge-lightgbm-stock-prediction/blob/"


def run(arguments: list[str], **kwargs) -> str:
    result = subprocess.run(arguments, text=True, capture_output=True, check=False, **kwargs)
    if result.returncode:
        raise RuntimeError(f"Command failed: {arguments[0]}\n{result.stdout[-5000:]}\n{result.stderr[-5000:]}")
    return result.stdout


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def latex_code(text: str) -> str:
    escapes = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}",
               "$": r"\$", "&": r"\&", "#": r"\#", "%": r"\%",
               "_": r"\_", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}
    # Break opportunities preserve every visible character, including long hashes.
    prefix = r"{\cjkmonofont " if any(ord(c) >= 0x2E80 for c in text) else r"\texttt{"
    return prefix + r"\allowbreak{}".join(escapes.get(c, c) for c in text) + "}"


def diagram(source: str, destination: Path) -> None:
    """Render the simple, explicit flowchart subset used by these lectures.

    Fail on unsupported syntax instead of silently dropping nodes or edges.
    """
    nodes: dict[str, str] = {}
    edges: list[tuple[str, str, str | None]] = []
    token = r"([A-Za-z][A-Za-z0-9_]*)(?:\[([^\]]+)\])?"
    for line in source.splitlines():
        line = line.strip()
        if not line or re.fullmatch(r"flowchart (LR|TD|TB|RL|BT)", line):
            continue
        match = re.fullmatch(token + r"\s*-->(?:\|([^|]+)\|)?\s*" + token, line)
        if not match:
            raise ValueError(f"Unsupported Mermaid syntax: {line}")
        left, left_label, edge_label, right, right_label = match.groups()
        for identifier, label in ((left, left_label), (right, right_label)):
            if label is not None:
                if identifier in nodes and nodes[identifier] != label:
                    raise ValueError(f"Conflicting diagram label: {identifier}")
                nodes[identifier] = label
        edges.append((left, right, edge_label))
    if any(node not in nodes for edge in edges for node in edge[:2]):
        raise ValueError("Flowchart contains a node without a label")
    graph = ['digraph G {', 'rankdir=TB; ranksep=0.20; nodesep=0.20;',
             'node [shape=box,style="rounded,filled",fillcolor="#eef5fa",'
             'color="#53738b",fontname="Noto Sans CJK SC",fontsize=11,margin="0.12,0.06"];',
             'edge [fontname="Noto Sans CJK SC",fontsize=10];']
    graph += [f"{node} [label={json.dumps(label, ensure_ascii=False)}];" for node, label in nodes.items()]
    graph += [f"{left} -> {right}" + (f" [label={json.dumps(label, ensure_ascii=False)}]" if label else "") + ";"
              for left, right, label in edges]
    graph.append("}")
    run(["dot", "-Tpdf", "-o", str(destination)], input="\n".join(graph))


def prepare(source: Path, scratch: Path, commit: str) -> tuple[dict, dict]:
    text = source.read_text(encoding="utf-8")
    if source.suffix == ".py":
        # The source is displayed, never imported or executed.
        text = f"# {source.name}\n\n源文件：`{source.relative_to(ROOT)}`。以下为完整源码。\n\n```python\n{text}\n```\n"
    document = json.loads(run(["pandoc", "-f", "markdown+tex_math_dollars", "-t", "json"], input=text))
    counts = {"display_math": 0, "inline_math": 0, "code_blocks": 0, "tables": 0, "diagrams": 0}

    def walk(value):
        if isinstance(value, list):
            return [walk(item) for item in value]
        if not isinstance(value, dict):
            return value
        kind, content = value.get("t"), value.get("c")
        if kind == "CodeBlock":
            attributes, code = content
            if "math" in attributes[1]:
                counts["display_math"] += 1
                return {"t": "Para", "c": [{"t": "Math", "c": [{"t": "DisplayMath"}, code]}]}
            if "mermaid" in attributes[1]:
                counts["diagrams"] += 1
                target = scratch / f"diagram-{counts['diagrams']}.pdf"
                diagram(code, target)
                return {"t": "RawBlock", "c": ["latex", "\\begin{center}\n"
                        f"\\includegraphics[width=\\linewidth,height=.70\\textheight,keepaspectratio]{{{target.as_posix()}}}\n"
                        "\\end{center}"]}
            counts["code_blocks"] += 1
            # Verbatim preserves indentation and all code characters; fvextra wraps long lines.
            options = "numbers=left" + (r",formatcom=\cjkmonofont" if any(ord(c) >= 0x2E80 for c in code) else "")
            return {"t": "RawBlock", "c": ["latex", f"\\begin{{Verbatim}}[{options}]\n" + code + "\n\\end{Verbatim}"]}
        if kind == "Code":
            return {"t": "RawInline", "c": ["latex", latex_code(content[1])]}
        if kind == "Math":
            counts["display_math" if content[0]["t"] == "DisplayMath" else "inline_math"] += 1
        if kind == "Table":
            counts["tables"] += 1
            columns = content[2]
            # Fixed widths let prose and identifiers wrap, including tables with no width hints.
            for column in columns:
                column[1] = {"t": "ColWidth", "c": 1 / len(columns)}
        if kind in {"Link", "Image"}:
            if kind == "Link":
                for index, label in enumerate(content[1]):
                    if label.get("t") == "Str" and label["c"].isascii() and re.fullmatch(r"[\w./-]+", label["c"]) and any(c in label["c"] for c in "._/"):
                        content[1][index] = {"t": "RawInline", "c": ["latex", latex_code(label["c"])]}
            target = content[-1][0]
            parsed = urlsplit(target)
            if not parsed.scheme and parsed.path and not parsed.path.startswith("/"):
                resolved = (source.parent / unquote(parsed.path)).resolve()
                try:
                    relative = resolved.relative_to(SOURCES)
                except ValueError:
                    relative = None
                if relative is not None and resolved.suffix in {".md", ".py"}:
                    # PDF readers differ in external named-destination support; open the target PDF.
                    content[-1][0] = Path(os.path.relpath(relative.with_suffix(".pdf"), source.relative_to(SOURCES).parent)).as_posix()
                else:
                    try:
                        repository_path = resolved.relative_to(ROOT)
                    except ValueError:
                        raise ValueError(f"Relative link escapes repository: {source}: {target}")
                    content[-1][0] = REMOTE + commit + "/" + quote(repository_path.as_posix())
                    if parsed.fragment:
                        content[-1][0] += "#" + parsed.fragment
        return {key: walk(item) for key, item in value.items()}

    return walk(document), counts


def export(source: Path, destination: Path, scratch: Path, commit: str) -> dict:
    import fitz

    scratch.mkdir(parents=True)
    document, counts = prepare(source, scratch, commit)
    latex = run(["pandoc", "-f", "json", "-t", "latex", "--standalone", "--no-highlight",
                 "-V", "documentclass=article", "-V", "fontsize=10pt", "-V", "papersize=a4",
                 "-V", "geometry:margin=18mm", "-V", "mainfont=Noto Serif CJK SC",
                 "-V", "sansfont=Noto Sans CJK SC", "-V", "monofont=DejaVu Sans Mono",
                 "-V", "mathfont=Latin Modern Math", "-V", "colorlinks=true",
                 "-V", "linkcolor=MidnightBlue", "-V", "urlcolor=MidnightBlue",
                 "--include-in-header", str(Path(__file__).with_name("layout.tex"))],
                input=json.dumps(document, ensure_ascii=False))
    # Only oversized display formulae shrink; their mathematical content is unchanged.
    latex = re.sub(r"\\\[(.*?)\\\]", lambda m: "\\begin{center}\\begin{adjustbox}{max width=\\linewidth}"
                   "$\\displaystyle " + m[1] + "$\\end{adjustbox}\\end{center}", latex, flags=re.S)
    (scratch / "document.tex").write_text(latex, encoding="utf-8")
    for _ in range(2):
        run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape", "document.tex"], cwd=scratch)
    log = (scratch / "document.log").read_text(errors="replace")
    missing = sorted(set(re.findall(r"Missing character:.*", log)))
    overfull = re.findall(r"Overfull \\[hv]box.*", log)
    if missing:
        raise ValueError(f"Missing glyphs in {source.name}: {missing}")
    pdf = fitz.open(scratch / "document.pdf")
    outside = []
    for number, page in enumerate(pdf, 1):
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    x0, y0, x1, y1 = span["bbox"]
                    if span["text"].strip() and (x0 < 3 or y0 < 3 or x1 > page.rect.width - 3 or y1 > page.rect.height - 3):
                        outside.append({"page": number, "text": span["text"]})
    if outside:
        raise ValueError(f"Text outside page in {source.name}: {outside[:5]}")
    pages, bookmarks = len(pdf), len(pdf.get_toc())
    pdf.close()
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(scratch / "document.pdf", destination)
    return {"source": source.relative_to(ROOT).as_posix(), "source_sha256": sha256(source),
            "pdf": destination.name,
            "pdf_sha256": sha256(destination), "pages": pages, "bookmarks": bookmarks,
            **counts, "latex_overfull_warnings": overfull, "text_outside_page": outside}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory; prefer a location outside the repository")
    parser.add_argument("--only", nargs="+", help="Optional source paths relative to docs/learning (preview only)")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output == Path(__file__).parent or Path(__file__).parent in output.parents:
        parser.error("Do not write exports into the historical archive directory")
    if output.exists():
        parser.error("Output already exists; choose a new directory")
    for command in ("pandoc", "xelatex", "dot"):
        if not shutil.which(command):
            parser.error(f"Required local command not found: {command}")
    commit = run(["git", "rev-parse", "HEAD"], cwd=ROOT).strip()
    dirty = bool(run(["git", "status", "--porcelain"], cwd=ROOT).strip())
    sources = sorted(path for path in SOURCES.rglob("*") if path.suffix in {".md", ".py"})
    if args.only:
        requested = set(args.only)
        sources = [path for path in sources if path.relative_to(SOURCES).as_posix() in requested]
        if len(sources) != len(requested):
            parser.error("An --only source is absent or is not Markdown/Python")
    source_hashes = {source: sha256(source) for source in sources}
    output.mkdir(parents=True)
    manifest = {"generated_utc": datetime.now(timezone.utc).isoformat(), "source_commit": commit,
                "working_tree_dirty": dirty, "authoritative_source": "docs/learning/ Markdown and Python at the recorded per-file SHA-256",
                "preview": bool(args.only), "exporter_sha256": sha256(Path(__file__)),
                "layout_sha256": sha256(Path(__file__).with_name("layout.tex")),
                "tools": {name: run([name, "--version"]).splitlines()[0] for name in ("pandoc", "xelatex")},
                "fonts": ["Noto Serif CJK SC", "Noto Sans CJK SC", "Noto Sans Mono CJK SC", "DejaVu Sans", "DejaVu Sans Mono", "Latin Modern Math"], "documents": []}
    with tempfile.TemporaryDirectory(prefix="stockrank-pdf-") as temporary:
        scratch = Path(temporary)
        os.environ.setdefault("XDG_CACHE_HOME", str(scratch / "font-cache"))
        for number, source in enumerate(sources):
            target = output / "learning-pdfs" / source.relative_to(SOURCES).with_suffix(".pdf")
            record = export(source, target, scratch / str(number), commit)
            record["pdf"] = target.relative_to(output).as_posix()
            manifest["documents"].append(record)
            print(f"{record['pdf']}: {record['pages']} pages", flush=True)
    if any(sha256(source) != digest for source, digest in source_hashes.items()):
        raise RuntimeError("A source changed during export; no ZIP published. Export again after editing stops.")
    manifest["document_count"] = len(sources)
    manifest["total_pages"] = sum(item["pages"] for item in manifest["documents"])
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "README.txt").write_text(
        "最新版学习讲义 PDF；Markdown/Python 原文为准。\n"
        "每个源文件对应一个 PDF，保持目录结构可打开文档间相对链接。\n"
        "外部 PDF 链接打开目标文档；页内书签可在阅读器中导航。\n"
        "超出本合集的仓库链接指向记录的 Git 提交；未提交的新文件请在当前仓库查阅。\n"
        "manifest.json 记录逐文件源码与 PDF 哈希、页数、公式数量和工具版本。\n"
        "本次导出未修改仓库的历史 PDF/ZIP，也不执行讲义中的 Python 源码。\n", encoding="utf-8")
    archive = output / "stockrank-self-study-pdfs.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.rglob("*")):
            if path.is_file() and path != archive:
                bundle.write(path, path.relative_to(output).as_posix())
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("ZIP integrity check failed")
    print(f"{len(sources)} documents, {manifest['total_pages']} pages: {archive}")


if __name__ == "__main__":
    main()
