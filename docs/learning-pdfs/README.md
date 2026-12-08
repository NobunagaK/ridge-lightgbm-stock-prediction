# 知识讲义 PDF 归档

本目录保留 `docs/learning/` 的 12 份独立 PDF 历史快照，共 38 页。源文件固定于 [`02f4157`](https://github.com/NobunagaK/ridge-lightgbm-stock-prediction/tree/02f41577705c0f818030d4df470a93f1bd6290d5/docs/learning)：11 个 Markdown 文件和 1 个 Python 文件。当前知识讲义以仓库中的 Markdown 为准；阶段目标、输入、执行步骤和产出见[阶段 Notebook 导航](../../notebooks/README.md)。

该快照后续仅将第 6 章的一处特定平台称呼统一为“云环境”，保留原版知识内容、研究状态、字体、页数、公式、代码、书签与链接；未使用新版讲义重新导出历史 PDF。

**[下载全部 PDF（ZIP）](docs_learning_pdfs.zip?raw=true)**

单份文件可在 GitHub 中预览，也可点击文件页的下载按钮。

| 文档 | 页数 |
| --- | ---: |
| [从工程基础到完整复现：学习路线](README.pdf) | 2 |
| [1. 工程基础：让实验可运行、可检查、可重复](01_engineering.pdf) | 3 |
| [2. 数据获取、字段口径与清洗](02_data_and_cleaning.pdf) | 3 |
| [3. 特征、标签与时间分区](03_features_labels_splits.pdf) | 4 |
| [4. Ridge 与 LightGBM：原理和实现边界](04_models.pdf) | 4 |
| [5. 评价、统计不确定性与回测](05_evaluation_backtest.pdf) | 3 |
| [6. 从源码到完整复现](06_reproducibility.pdf) | 3 |
| [7. Powell 框架下的预测模型后训练](07_posttraining.pdf) | 4 |
| [8. 从教材公式到可检查的小实验](08_book_labs.pdf) | 3 |
| [两本书与项目的学习、实现对应关系](book_alignment.pdf) | 4 |
| [参考资料与可重新读取的索引](reference_index.pdf) | 3 |
| [powell_mechanisms.py](examples/powell_mechanisms.pdf) | 2 |

## 导出与校验

- 保留中文、公式、表格与代码排版；代码附行号和语法高亮，PDF 附章节书签与页码。
- 学习路线的流程图保留原有节点与连接关系，改为适合 PDF 阅读的纵向布局。
- 初次导出时已校验 12 个源文件的 Git blob 哈希、中文内容、Python 源码及 Markdown 代码块完整性、页面边界、PDF 相对链接和 ZIP CRC，并逐页查看排版。
- 该次修订核对全部 PDF 正文与元数据、12 份目录文件与 ZIP 成员的 SHA-256、ZIP CRC、书签与链接；修改仅影响第 6 章的一行文字，其余页面渲染保持一致。归档仍保留 12 份 PDF 与 1 份导出说明。
- ZIP 保留 `learning-pdfs/` 与 `examples/` 层级。解压后保留目录结构，以便支持外部 PDF 跳转的阅读器打开文档间链接。
- PDF 内范围外的仓库链接固定到上述源文件提交，仍需相应仓库访问权限。

文档所述的研究实现状态沿用历史源文件；历史称呼清理与归档校验不表示新增模型训练、教材内容或实验结果。上列历史 PDF 和 ZIP 保持原档，不随新版讲义重新导出覆盖。

## 导出当前版本

当前讲义仍以 [`docs/learning/`](../learning/README.md) 中的 Markdown 为准。[export.py](export.py) 会递归读取其中全部 `.md` 和 `.py`，每个文件生成一个 PDF，并生成独立 ZIP、逐文件 SHA-256 清单和阅读说明。Python 文件只作为源码排版，不会执行。

新版 ZIP 可直接作为聊天附件或工作区下载文件交付；不需要把整套二进制 PDF 加入 Git。本目录内的旧 PDF、旧 ZIP 与其来源提交保持不变。PDF 的生成时间与源码身份见新版 ZIP 内 `manifest.json`；不能把旧归档的页数或提交号用来描述新版。

本地依赖为 Python 3.10+、PyMuPDF、Pandoc（已验证 3.1）、XeLaTeX、Graphviz，以及 Noto CJK、DejaVu Sans、Latin Modern Math 字体。TeX 还需 `fontspec`、`unicode-math`、`fvextra`、`adjustbox`、`xurl`、`etoolbox`、`ucharclasses` 和 `longtable`；它们可由常见的 `texlive-xetex`、`texlive-latex-extra`、`texlive-fonts-recommended` 系统包提供。Linux 另可安装 `fonts-noto-cjk`、`fonts-dejavu-core`、`graphviz`、`pandoc`，并在导出环境安装 `PyMuPDF`。这些是文档导出依赖，不是股票实验运行依赖。

在仓库根目录运行，输出目录必须尚不存在，建议放在仓库外：

```bash
python docs/learning-pdfs/export.py \
  --output-dir /tmp/stockrank-learning-pdfs-current
```

先检查少数代表文件可用 `--only`；该产物会明确标记为预览，不能冒充全套：

```bash
python docs/learning-pdfs/export.py \
  --output-dir /tmp/stockrank-learning-pdfs-preview \
  --only 14_powell_posttraining.md examples/powell_mechanisms.py
```

导出保留公式与章节书签，表格固定列宽并自动换行，代码带行号且长行折行。现有简单 Mermaid 流程图转为保留节点和连接关系的纵向图；遇到不支持的图语法会停止，避免静默遗漏。文档间链接改为同层级 PDF 相对路径；外部 PDF 跳转打开目标文件，不保证保留 Markdown 的章节锚点。范围外的仓库链接固定到导出时的 Git 提交，因此正式交付宜先提交最终源码，再导出。

脚本检查缺失字形、页面边界、ZIP CRC 和导出期间源码变动；清单保留公式数、页数及 LaTeX 排版警告供复核。最终交付仍应抽查中文、长表、长代码和复杂公式页面。重新导出可改变 PDF 二进制元数据；复现关注记录的源码、排版工具与内容，不能承诺跨机器生成字节相同的 PDF。
