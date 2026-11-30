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

文档所述的研究实现状态沿用历史源文件；历史称呼清理与归档校验不表示新增模型训练、教材内容或实验结果。本轮仅同步本页对阶段 Notebook 的说明，未重新导出 PDF 或修改 ZIP。
