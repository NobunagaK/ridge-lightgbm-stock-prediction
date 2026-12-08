# 参考资料与可重新读取的索引

初次核对日期：2026-11-12；后续限定复核分别登记，最近一次为 2026-12-09（北京时间）。此页记录实际可读材料、精确版本及引用范围，便于课程学习、准确引用和跨环境查阅。PDF 页序从 1 开始；Python PDF 库的页面下标通常从 0 开始。

## P：Powell 2022，已读取的原书

- 作者：Warren B. Powell。
- 书名：*Reinforcement Learning and Stochastic Optimization: A Unified Framework for Sequential Decisions*。
- 出版：John Wiley & Sons，版权页注明此版首次出版于 2022 年。
- 版权页核实：Hardback ISBN `9781119815037`；ePDF ISBN `9781119815044`。不要把附件文件名中的精装 ISBN 当作电子版 ISBN。
- 当前本地副本：`reference/powell_2022.pdf`；提取文本：`reference/powell_2022.txt`。二者均未提交 Git。
- 文件大小：32,890,404 bytes；总页数：1,138。
- SHA-256：`fea507899e5cf0a651439704ca5455d2280524e076efb589180717cf081d257a`。

核对标题页 PDF 4、版权页 PDF 5，以及以下正文页。正文已核对范围符合 `PDF 页序 = 印刷页码 + 35`；前置罗马数字页不套用这个公式。

| 标识 | 原书位置 | 印刷页 | PDF 页序 | 核对用途 |
| --- | --- | --- | --- | --- |
| P1 | §2.2.1 Universal Model | 65–68 | 100–103 | 五部分建模、当时可知信息 |
| P2 | §3.1.1–3.1.2 Observations / Indexing | 102–103 | 137–138 | 决策先于响应、时间索引 |
| P3 | §9.7；§9.7.3–9.8.2 | 515；518–519 | 550；553–554 | 转移、外生行情、单次指标与整体目标 |
| P4 | §12.1 Policy Search | 657–658 | 692–693 | 参数搜索自身也是序贯问题 |
| P5 | §12.2.3 Linear Decision Rules | 660 | 695 | 线性参数化评分器 |
| P6 | §12.5 Numerical Derivatives，式 12.9–12.10 | 669–670 | 704–705 | SPSA 梯度估计与上升更新 |
| P7 | §12.8.1–12.8.4 | 681–685 | 716–720 | 随机策略与离散动态规划的策略梯度 |
| P8 | §12.9 Supervised Learning | 686–687 | 721–722 | 拟合外部决策后进行策略搜索 |
| P9 | §3.7 Linear Parametric Models | 135 | 170 | 交叉验证选择正则化强度；2026-11-12 核验 |
| P10 | §11.11 Policy Evaluation；§11.12 Parameter Tuning、§11.12.1–11.12.2 | 641–645 | 676–680 | 2026-12-09（北京时间）核验；策略评价、类内参数搜索与跨函数类选择，计算/稳健性/可诊断性的取舍 |

这些是经过核对的关键页索引，不表示已阅读上述页之外的全部章节。P8 的监督对象原本是专家或另一策略给出的决策；项目中收益标签初始化是改编。P7 不是本项目 Gaussian/Rank IC/LOO 算法的逐行出处，其推导见[第 7 章](07_posttraining.md)。P10 区分评价、调参及选择函数类，但没有给出本项目的三股 U 形例子、股票特征变换或后训练有效性结论，应用边界见[第 14 章](14_powell_posttraining.md#feature-shape-policy-class)。

PDF 提取工具仅用于查阅资料，不属于项目运行依赖。

## J：MLFT 第三版，已读取的分卷原书

标题页和版权页已直接核对：Stefan Jansen，*Machine Learning for Trading: A disciplined workflow from research to live execution, with nine case studies and AI agents*，Third Edition，Packt Publishing，2026 年 7 月，ISBN `978-1-80324-697-0`。分卷文件的 PDF 元数据是拆分工具写入的内容，作者和版次以书内标题/版权页为准。

参考材料保存为下列两份分卷，引用时分别核对其哈希与页序。

| 本地文件（Git 忽略） | 大小 / 页数 | SHA-256 |
| --- | --- | --- |
| `reference/mlft3_part1.pdf` | 17,882,572 bytes / 420 页 | `7117680023310cef08c19e4b7cc9f96849db56444cc316e2b960834e72fbe29c` |
| `reference/mlft3_part2.pdf` | 13,836,209 bytes / 404 页 | `c9d208f14c9a774e0f1689c84b79ed8a5e0a3862a3799f0450d2038b0b743000` |

提取文本为同名 `.txt`，本地元数据为 `reference/mlft3_catalog.json`。这些文件均未提交 Git。

**所列分卷的页序规则：**

- 第一卷的正文印刷页 p 对应该卷 PDF 第 `p+40` 页；已核对正文 1、132、255、379 等锚点。前置罗马数字页不使用该公式。第一卷第 420 页为空白页。
- 第二卷第 1 页开始第 15 章，对应正文 381；第 2 页明确标为 382，末页为 784。正文印刷页 p 对应该卷 PDF 第 `p-380` 页。
- 例如，正文 151 在第一卷 PDF 191；正文 414 在第二卷 PDF 34。`+41` 的页码偏移**不适用于这两份分卷**。

下表记录已核验的关键页或相关段落，不表示通读这些章节或全部 824 页。正文的图表和公式部分有文本提取乱码；Ridge 第 255 页的目标与矩阵式另经页面渲染核对，引用以原页为准。

| 标识 | 主题 / 章节 | 已核对印刷页 | 分卷 PDF 页序 |
| --- | --- | --- | --- |
| J2 | 第 2 章，历史股票池、公司行动、标识与供应商质量 | 36–39 | 第一卷 76–79 |
| J6a | §6.3，交易设定与机制/参数区别 | 132–133、135 | 第一卷 172–173、175 |
| J6b | §6.5，时间验证、标签成熟、embargo、holdout | 137–140 | 第一卷 177–180 |
| J6c | §6.7，trial taxonomy 与 run log | 143–145 | 第一卷 183–185 |
| J7a | §7.1，训练期变换、异常、缺失及 mask | 148–150 | 第一卷 188–190 |
| J7b | §7.2–7.3，标签定义、筛查与 Rank IC | 150、152、157–158 | 第一卷 190、192、197–198 |
| J7c | §7.3，分折/期限诊断、单调关联边界；图 7.5 分位组单调与 U 形曲线 | 159–160、162 | 第一卷 199–200、202 |
| J8 | §8.1–8.2，假设、特征角色和量价特征家族 | 176–178、180–181、183–184 | 第一卷 216–218、220–221、223–224 |
| J11 | §11.2，Ridge 及相关正则化、标准化、验证与误差基准 | 255–258、260–261 | 第一卷 295–298、300–301 |
| J11b | §11.6，表 11.5 的线性结果、HAC 区间、Ridge 身份与时期变化 | 280–282 | 第一卷 320–322 |
| J12 | §12.2，boosting、直方图、leaf-wise 与库比较 | 290–295 | 第一卷 330–335 |
| J12b | §12.6，表 12.3 的 GBM 比较、模型选择与损失/叶预算 | 308–311 | 第一卷 348–351 |
| J13 | §13.6，另一套 ETF 单次 60/20/20 切分中的 Ridge 参照 | 330 | 第一卷 370 |
| J16a | §16.2，信号/成交与回测协议 | 414–415 | 第二卷 34–35 |
| J16b | §16.5，报告指标与可比性 | 425–426 | 第二卷 45–46 |
| J16c | §16.7，时间依赖与搜索后的推断 | 439–442 | 第二卷 59–62 |

## M：MLFT 官方配套工程，单独固定源码版本

- 官方仓库：[stefan-jansen/machine-learning-for-trading](https://github.com/stefan-jansen/machine-learning-for-trading/tree/91c903e71c1d0f1b9015f18551fadbb60bcad132)。
- 固定 commit：`91c903e71c1d0f1b9015f18551fadbb60bcad132`；获取日期：2026-11-12。
- [该版本 README](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/README.md)明确第三版身份和第二版分支。
- [该版本 LICENSE](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/LICENSE)：MIT，Copyright (c) 2024–2026 Stefan Jansen。未来复制或实质改编其代码时保留相应许可与版权声明；该许可不自动覆盖教材 PDF 或第三方数据。
- 当前只下载参考文件并阅读相关部分，未执行上游脚本。缓存位于 `reference/mlft_official/`，包括 `source.json`、`tree.json`、`retrieved.json` 与已获取文件，均由 Git 忽略。

| 标识 | 固定源码位置 | 已核对内容 |
| --- | --- | --- |
| M6 | [02_cv_foundations.py](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/06_strategy_definition/02_cv_foundations.py) | label buffer；feature embargo 针对训练块可能晚于验证块的情形 |
| M7a | [02_preprocessing_pipeline.py](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/07_defining_the_learning_task/02_preprocessing_pipeline.py) | `SplitAwarePreprocessor`；尖峰诊断及 `replace` 分支使用后一日信息 |
| M7b | [03_label_methods.py](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/07_defining_the_learning_task/03_label_methods.py) | next-open-to-open 与 close-to-close 标签锚点差异 |
| M8 | [01_price_volume_features.py](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/08_financial_features/01_price_volume_features.py) | 单资产手工收益变换；面板迁移需要按股票分组 |
| M11 | [02_regularization_paths.py](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/11_ml_pipeline/02_regularization_paths.py) | 每 fold 的 1%/99% 裁剪、训练期标准化和预测 |
| M12 | [第 12 章指南](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/12_gradient_boosting/README.md) | GBM、学习排序、Optuna 等为不同选择；不自动纳入本项目搜索 |
| M16 | [01_backtest_first_principles.py](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/16_strategy_simulation/01_backtest_first_principles.py) | 次日开盘、卖出释放现金、按可用现金缩放买入、收盘估值 |

相关章节指南和两条案例的对应关系见[两书学习路线](book_alignment.md)。本项目的合成例子为独立编写，没有复制上述源码；后续如实际复用，应按文件登记。

## 阶段6的限定复核记录

2026-11-24复核MLFT第二卷`reference/mlft3_part2.pdf`，SHA-256与上表一致。实际重新提取并阅读PDF34—35、45—46页，即书页414—415（§16.2）和425—426（§16.5）；同时查看M16固定源码中`simulate_portfolio`的开盘卖出、现金约束缩买及收盘估值实现。此次只核对这些页面和函数，不表示重读全书或执行官方ETF策略。

第16章沿用信号、执行与绩效报告原则；扣费后目标的解析根、实际日数CAGR、周年短期标及缺失处理是独立项目约定。书中的月频ETF/5 bp/60% SPY与40% AGG基准不等于本项目的股票周频协议。对应推导与迁移差异见[第16章](16_backtest_costs.md)。

## 阶段7的限定复核记录

2026-11-24重新核对MLFT第一卷与Powell PDF的SHA-256，均与上表一致。实际读取MLFT第一卷PDF177—180、183—185（书页137—140、143—145，即J6b/J6c），以及Powell PDF692—693（书页657—658，即P4）。前者支持选择与固定holdout隔离、完整研究流程冻结和run来源记录；后者区分参数搜索与外生情景上的策略表现。此次没有执行官方案例，也不表示重读整书。

[第17章](17_freeze_holdout_reproduction.md)中的两步绑定、获取日志、104周日历、容差、表图追溯及课堂报告流程属于本项目设计；教材不保证它们带来投资收益。另重新读取仓库原课程任务书§1.2，确认报告原要求与提交清单；用户提供的Canvas展示更新单列于[报告指南](../reproduction_report_guide.md)，不声称通过工具直接核验Canvas。

## 模型比较与形状诊断的限定复核记录

2026-12-07 的[第 18 章](18_mlft_model_comparison.md)记录了 MLFT 第一卷书页 158、261、280–282、295、308–311、330 的限定核对与表 11.5/12.3 的图像检查。本次将此前遗漏于中央表的 J11/J11b/J12b/J13 页序补齐，保留原来的历史核对日期。

2026-12-09（北京时间）再次计算本地 MLFT 第一卷及 Powell PDF 的 SHA-256，均与上表一致。实际提取阅读 MLFT 第一卷 PDF 198–202、301、320–322、335、348–351、370，即书页 158–162、261、280–282、295、308–311、330；另查看书页 328 的 §13.6 标题定位。渲染核对书页 162、280、308、330，确认图 7.5 的左右两类形状、模型表格及单次切分 MSE 的上下文。第 161 页的分类评价没有加入本项目实验范围。Powell 实际读取 PDF 676–680，即书页 641–645，核对 §11.11 的策略评价、§11.12 的调参与具体函数类选择。

本轮新增讲解来自两层材料：MLFT 提供分位分组与单调/非单调诊断的原理，Powell 提供策略评价与参数/函数类搜索的区分；[三股 U 形手算](18_mlft_model_comparison.md#quantile-shape-diagnostics)、线性评分的表达限制及与 Gaussian/PG/SPSA 的连接由本项目独立推导。没有复制原图，没有执行上游案例，也没有把书页中的示例量级用作本项目新的选模门槛。

教材的出版表格、旧工程运行 `20261206T185929Z-41f0e452` 的开发输出、后续 [`stock-ranking-02`](../../results/stock-ranking-02/README.md) 正式测试，以及新合成机制例子各有不同来源。索引和讲义的补充不表示新增市场训练、分组实证或改变冻结协议。

## 在新环境中查阅与恢复资料

1. 先读本索引、[学习路线](README.md)、[开发记录](../experiment_log.md)，确认实现状态与未完成项。
2. 检查本地 `reference/` 文件是否存在；对两本书的 PDF 校验上述 SHA-256，再按关键页读取。文件不存在时，不能声称仍能查原文。
3. MLFT 源码按固定 commit 取回；不要默认使用届时的 `main`。PDF 副本缺失时需另行取得同一分卷或当前章节的合法访问副本；核对 SHA-256 和页序，不能沿用另一份 PDF 的偏移。
4. 按实验记录恢复数据、环境与运行进度。教材文件、上游参考缓存和行情快照都不随 Git 克隆自动恢复。

[返回两书对应关系](book_alignment.md)
