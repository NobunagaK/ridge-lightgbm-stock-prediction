# 两本书与项目的学习、实现对应关系

本项目以 MLFT 组织从数据到评价的工程，以 Powell 解释信息、决策和随机优化。学习文档是针对本项目的中文讲解；教材理论、官方示例和项目实验分别保留来源与证据。

## 1. 已核验的参考资料范围

2026-11-12 的核对状态如下；完整书目信息、文件标识和页码见[参考资料索引](reference_index.md)。

| 材料 | 已完成 | 尚未完成 |
| --- | --- | --- |
| MLFT 第三版 PDF 分卷 | 核对版权页、目录及第 2、6–8、11–12、16 章的关键页；建立分卷页序映射 | 未通读全书，也未重现书中全部数值与图表 |
| MLFT 作者官方配套工程 | 核对第三版 README、许可、相关章节指南和关键源码片段，固定 commit | 未安装其独立环境、取得其案例数据或运行原工程 |
| Powell 2022 PDF | 核对书名、版次、ISBN，以及 §2.2.1、§3.1.1–3.1.2、§9.7–9.8 的相关页和 §12 的关键小节 | 未通读全书，也未复现作者配套程序 |
| 本项目教学例子 | 日历标签、Ridge 矩阵解，以及新增的 SPSA、Gaussian 梯度、KL 小例子 | 这些是独立机制验证，不是原书股票案例的结果复现 |

MLFT 官方来源为 [Stefan Jansen 的仓库](https://github.com/stefan-jansen/machine-learning-for-trading/tree/91c903e71c1d0f1b9015f18551fadbb60bcad132)，参考版本固定为 `91c903e71c1d0f1b9015f18551fadbb60bcad132`。该版本 README 明确对应第三版，第二版在 `second-edition` 分支。下面链接均固定版本，避免上游更新后学习记录指向另一份实现。

## 2. MLFT：工程与原案例的对应关系

下表结合已读的**原书关键页与官方章节指南**。原书印刷页和所列分卷页序见[参考索引 J2–J16](reference_index.md)；官方代码固定为当前核对版本，不假定它与出版时逐行相同。

| 官方章节与入口 | 应学会的机制 | 本项目采用或改编的方式 |
| --- | --- | --- |
| 第 2 章，书页 36–39 | 历史股票池、公司行动、永久标识、来源与版本 | 当前 Yahoo 小样本用于可行性；正式数据还需记录证券映射、生存者偏差与调整口径 |
| [第 6 章：研究框架](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/06_strategy_definition/README.md)，`02_cv_foundations.py` | 决策时点、walk-forward、标签重叠、试验计数 | 周度信号与四个扩展训练窗口；按标签退出时间排除跨界行，保留所有候选记录 |
| [第 7 章：学习任务](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/07_defining_the_learning_task/README.md)，`02_preprocessing_pipeline.py`、`03_label_methods.py` | 训练期预处理、标签执行锚点、横截面 IC | 训练期分位数和尺度；按真实交易日历构造下一开盘到下一次调仓开盘标签 |
| [第 8 章：金融特征](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/08_financial_features/README.md)，`01_price_volume_features.py` | 先写经济假设、持有期、信号/状态角色，再选择指标 | 固定 15 个量价特征与 F1/F2/F3；不从书中全部指标里按测试表现挑选 |
| [第 11 章：ML 流水线](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/11_ml_pipeline/README.md)，`02_regularization_paths.py` | 收缩、训练期裁剪和标准化、共同时间验证 | 正式 Ridge 使用本地 scikit-learn；项目目标为平均损失，因此 `alpha=n_train*lambda` |
| [第 12 章：梯度提升](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/12_gradient_boosting/README.md)，`02_gbm_comparison.py` | 非线性、复杂度、目标与计算成本 | 使用 LightGBM 平方损失回归，固定 8 配置；保留研究协议的搜索预算 |
| [第 16 章：策略模拟](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/16_strategy_simulation/README.md)，`01_backtest_first_principles.py` | 信号到成交、现金与成本、回测证伪、搜索后的证据边界 | 周度 top 20%、0/10/25 bp、日频估值；成本与扣费后目标权重联立求解 |

原书与当前代码的编号已有差异：书页 137 引用 `01_cv_foundations`，固定代码版本是 `02_cv_foundations.py`；书页 135 的 `02_case_study_overview` 对应当前 `03_case_study_overview.py`。因此按主题和文件内容核对，不能只按数字前缀定位。

每章的 `.py` 与 Notebook 位于同一上游目录。已检查的源码位置可从[参考索引](reference_index.md)直接打开；这些文件还不是本仓库已实现的模块。

阶段 4 的[深入讲义](13_final_fit_persistence.md)和[阶段 Notebook](../../notebooks/04_final_fit_persistence.ipynb)沿用上表第 6、7、11、12 章的方法原则：验证选超参数、训练期估计预处理、明确正则尺度，并把学习后的参数固定用于预测。2016–2023 最终边界、三组预处理与六规格、Ridge JSON/LightGBM 文本包、SHA-256 清单及进程恢复容差都是本项目的工程约定，不声称来自教材现成实现。讲义中的合并样本 Ridge 手算、模型包损坏和版本反例为独立教学设计。它们解释普通重新拟合与 Powell 初始化后继续更新的区别，没有实现新的后训练算法；教材依据限于已有核验记录，尚未运行上游原始案例。

阶段 5 的[深入讲义第 15 章](15_evaluation_uncertainty.md)和[阶段 Notebook](../../notebooks/05_evaluation_uncertainty.ipynb)沿用 MLFT J7b/J16b/J16c 的任务对齐、评价层次、时间依赖与搜索后推断边界。逐段保持原长度的移动区块、主线 4/2000/42/95%、E 8/5000/20261109/97.5% 及 4/13 敏感性、任一短段拒绝、完整入场年历分母、三/五种子层次和 5% 覆盖规则均为项目约定，不是原书给定的现成股票算法。平均秩、配对协方差、AR(1) 方差、短段/单块反例和练习为独立教学；05 使用长人工日历演示完整区间，08 第 17 步保留六周样本并真实返回不足。未重新读取教材或宣称复现原书数值。

阶段6的[第16章](16_backtest_costs.md)、[06 Notebook](../../notebooks/06_backtest_costs.ipynb)与[工程指南](../backtest_guide.md)对应MLFT J16a/J16b和M16。2026-11-24已校验第二卷PDF哈希并实际复核书页414—415、425—426及固定源码的`simulate_portfolio`：保留信号/执行分离、现金约束、收盘估值和完整可比报告的原则。本项目按扣费后目标解自融资根，与原实现先按扣费前净值设目标、卖出后按剩余现金缩买不同；实际日数/365.25、周年短期标、40股门槛、缺新买不再分配、0/10/25 bp、四折清仓、完整seed汇总和快照绑定均为项目规则。手算60/40只是独立权重例子，不是原书SPY/AGG基准收益复现。

### 两条原案例学习线

- [ETF 案例](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/case_studies/etfs/README.md)：官方指南使用 100 ETF、日频数据/月度决策、21 日标签、8 个 walk-forward folds。适合先理解一条完整流水线。来源中的 `01_feasibility_analysis → 02_labels → 03_financial_features → 06_linear → 07_gbm` 是可选的原工程学习顺序，需先满足各脚本的实际上游依赖。
- [US Equities Panel 案例](https://github.com/stefan-jansen/machine-learning-for-trading/blob/91c903e71c1d0f1b9015f18551fadbb60bcad132/case_studies/us_equities_panel/README.md)：官方指南使用 NASDAQ Data Link 的约 3,200 股、1990–2018Q1、日频多空和 16 个 folds，更接近横截面选股主题，但数据、成本和规模均与本项目不同。

本项目使用约 50 股、周频、15 特征与单独冻结的测试期。运行本项目属于**方法迁移**，不能称为复现上述原始样本的数字。上游案例可能覆盖本项目封存的年份；未来运行前应隔离数据、预测和结果访问，记录可能影响本项目设计的接触。

## 3. Powell：从信息时点到参数搜索

| 已读原文；印刷页 / PDF 页序 | 本项目中的问题 | 学习入口 |
| --- | --- | --- |
| §2.2.1，65–68 / 100–103 | 状态包含什么信息，决策之后才到达什么？ | [特征与标签](03_features_labels_splits.md)、[后训练](07_posttraining.md) |
| §3.1.1–3.1.2，102–103 / 137–138 | 为什么同一表格里的输入与响应并非同时已知？ | 标签成熟时间与数据可得时间 |
| §9.7，515 / 550；§9.7.3–9.8.2，518–519 / 553–554 | 行情可作为外生转移；单次指标怎样组成总体目标？ | [评价](05_evaluation_backtest.md)、[后训练](07_posttraining.md) |
| §12.1，657–658 / 692–693 | 市场时间与训练迭代为什么是两层问题？ | 优化器、预算与 RNG 的状态记录 |
| §12.2.3，660 / 695 | 什么是参数化线性决策规则？ | 同一 Ridge 评分器内部系数的更新 |
| §12.5，669–670 / 704–705 | 如何用两侧函数评价估计梯度？ | SPSA 与[机制实验](08_book_labs.md) |
| §12.8.1–12.8.4，681–685 / 716–720 | 随机策略与策略梯度的联系 | 连续 Gaussian 评分的另行推导；不照搬离散动态规划公式 |
| §12.9，686–687 / 721–722 | 监督学习如何提供初始策略？ | 原文是专家/其他策略的决策监督；本项目改为收益标签初始化 |

Powell 支持建模和求解方法；周度 Rank IC、固定噪声 0.30、KL 权重、LOO baseline、训练预算、A/B/V 切分均属于本项目的具体设计。书中没有替本项目验证收益或泛化改善。

阶段 E 是课程主线之外的研究扩展，开发顺序为 **4 → E → 5 → 6 → 7**。配套[深入讲义第 14 章](14_powell_posttraining.md)、[18 步阶段 Notebook](../../notebooks/08_powell_extension.ipynb)及独立[工程指南](../posttraining_guide.md)将上述理论连接到 NumPy/CPU/float64 实现。8 周无放回批量、signal≥40/active≥2 的共同集合、A-only 的固定 b0/d0/变换、独立 K 动作批次的标准误、完整 144/18 曲线与恢复账本都是项目约定。教材页码沿用已有索引，不把本项目组合说成原书算法或已完成的原案例复现。

## 4. 迁移时必须重新检查的差异

| 已核对的上游行为 | 本项目的处理 |
| --- | --- |
| MLFT 预处理示例的尖峰诊断使用后一日收益，`replace` 分支会使用后一日价格 | 可学习其诊断思路；不得在当前信号中使用未来确认或未来修复值。保留原始记录，审计与因果特征分开 |
| MLFT §8.2 的波动率、成交量特征有多种定义 | 本项目 `vol_h` 是未年化、去均值、`ddof=1` 的日收益样本标准差；日频相对成交量不冒充需要逐笔买卖方向的 OFI |
| MLFT 第 255 页 Ridge 用误差求和，当前协议用平均 | 同样写作 lambda 不代表数值可直接复制；本项目库参数为 `alpha=n_train*lambda` |
| MLFT 固定 bar 标签用 `shift(-(h+1))/shift(-1)-1` 表示 next-open 标签 | 本项目周度退出由交易日历确定；缺失行不能让按行位移悄悄缩短持有期 |
| MLFT 的 feature embargo 讨论包含 CPCV 中训练块位于验证块之后的情况 | 本项目纯向前验证仍需清理跨界标签，但不机械删除验证开头 60 日的合法历史特征 |
| MLFT 回测示例先按扣费前净值定目标、卖出后按现金缩放买入 | 本项目固定扣费后目标权重，使用主协议的隐式成本方程；两种规则结果不必相同 |
| Powell §12.5 为正负扰动描述分别采样模拟信息 | 本项目选择两侧共享周批次与动作噪声以控制差分方差；这是明确的实现变体 |
| Powell §12.8 主要讨论离散动作、状态分布与下游回报 | 本项目评分不改变行情或标签可见性，使用单周完整反馈目标的似然比梯度，无需添加价值网络 |

## 5. 后续工程按什么顺序推进

1. **数据与资格。** 明确候选名单来源，核实 2015 年量价口径，按可得信息选股；补齐质量处理规则。学习第 2 章，结合 MLFT 第 6–7 章。
2. **面板与时间规则。** 实现日频特征、周度采样、标签退出时间和 folds；用节假日、缺失行、跨年标签验证。学习第 3 章，结合 MLFT 第 7–8 章和 Powell §3.1.2。
3. **监督基线。** 训练期预处理、Ridge、LightGBM、192 次预定拟合与日志。先解释 NumPy Ridge，再实现正式库封装。
4. **最终拟合与持久化。** 阶段 4 已提供主线六规格的固定参数、预处理保存及跨进程恢复；它不等于已经完成真实研究实验。
5. **阶段 E 后训练。** 在已有[小型机制实验](08_book_labs.md)基础上交付初始化、Gaussian/Rank IC/KL、SPSA/PG、五组控制、完整预算、恢复、18 步 Notebook、深入讲义和工程指南。NumPy 后端不构成缩减教学或实验范围的理由。

阶段 E 新增的固定 B 探针、完整 A+B 标签置乱后多种子重训、线性/非线性/关系变化场景，以及来源/内部 membership/成本核验，是本项目为检查实现和解释结果设计的工程与模拟诊断；不称为原书现成实验，也不新增未经重读核对的教材页码。它们与已有独立梯度算例、正式行情实验分别登记，详见[深入讲义](14_powell_posttraining.md)与[审核清单](../stage_e_review_checklist.md)。
6. **评价与回测。** 阶段 5/6 复用主线与 E 的固定预测，手算 Rank IC、配对区块、现金和成本，再形成完整统计与净值证据。
7. **冻结与完整复现。** 阶段 7 在读取测试表现之前联合冻结主线与 E；保留原案例和项目迁移的独立运行记录。阶段 1—7 与 E 工程已合入 main，真实云端实验已完成，见[结果索引](../../results/stock-ranking-02/README.md)；本地独立重训证据尚未提供。运行前仍须核验开发来源、代码与依赖，并遵循联合冻结顺序，不能把合成验收当成市场证据。

书中额外介绍的 Polars、Optuna、Docker、深度网络和实盘服务可以作为后续选学。本项目不因阅读材料变化而更换已验证的 pandas 工程、扩大模型搜索或添加交易接口。

## 6. 怎样记录学习与复现

每个案例按以下状态推进：**定位来源 → 读懂机制 → 小型核对 → 原工程运行 → 项目迁移 → 样本外复核**。其中原工程运行与项目迁移可以分别进行，不能互相充当完成证明。

记录至少包括：书名/版次/章节、固定源码 commit 与路径、数据标识及获取条件、环境与命令、输入/输出、结果差异、失败原因、迁移改动、未完成项。尚未执行的字段填“未执行”；原数据不可得时用替代数据演示，标为方法演示。

原书和上游参考文件保存在 Git 忽略的 `reference/`。仓库只保存自己的讲解、索引与验证记录；原书 PDF 不上传 GitHub。查阅时按[参考索引](reference_index.md)定位关键页，在新环境中先确认文件存在。索引能恢复学习进度，不能代替原文件或保证附件永久可用。

[返回学习路线](README.md)


## 阶段7：从教材纪律到可核验研究证据

[第17章](17_freeze_holdout_reproduction.md)、[07 Notebook](../../notebooks/07_freeze_reproduction.ipynb)、[工程指南](../reproduction_report_guide.md)及[详细计划](../stage_7_development_plan.md)把联合冻结、完整测试、报告追溯和独立重训分别讲解和验证。2026-11-24实际限定复核J6b/J6c与P4页面，见[索引](reference_index.md)。

| 原书原则 | 项目迁移 | 不应作出的宣称 |
| --- | --- | --- |
| MLFT §6.5：选择与性能估计隔离，完整流程在holdout前固定 | 主线/E联合固定规则，模型完成后另包绑定，104完整持有期按固定函数预测 | 不把开发验证或两次运行同一测试说成两份独立确认 |
| MLFT §6.7：trial/run、版本、数据、配置、产物与选择记录 | 每包来源哈希、访问事件、成本/失败、T4逐周与股票级反向链 | 哈希不证明外部未接触测试或作者身份 |
| Powell §12.1：参数搜索与策略在新情景中的表现是不同问题 | E训练在A/B更新，固定模型在测试只推理；保持全部种子 | 训练奖励提高不自动证明新情景期望收益提高 |

报告素材和独立合成工厂由本项目实现；不是原案例数字复现。跨平台容差、固定选例、Canvas展示安排和课程页数规划都不是两书的原始方法。
