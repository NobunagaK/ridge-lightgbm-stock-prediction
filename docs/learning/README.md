# 项目阶段与知识讲义索引

本项目研究：在相同历史信息和实验规则下，LightGBM 是否比 Ridge 更好地预测并排序下一周股票收益。这里按阶段列出实验入口及配套讲义，便于核对每个数字的来源、训练时可用的信息和结果的适用范围。

这套文档讲解实现背后的知识；[主开发计划](../research_development_plan.md)规定研究协议，[开发记录](../experiment_log.md)记录实际进度，[数据审计](../data_audit.md)记录观测结果。三者用途不同，阅读时应结合使用。

[实施路线](../implementation_roadmap.md)规定实验顺序：先完成代码与离线检查，再云端训练，最后本地复现；也区分当前方案和仍在讨论的备选研究。作业中 Ridge 与 LightGBM 的比较是主线，E 是按登记方案实现的研究扩展，开发顺序是 4 → E → 5 → 6 → 7；正式训练在全部研究代码和离线检查完成后进行。

[各阶段展开计划](../stage_delivery_plan.md)进一步规定每阶段的目标、输入输出、实施步骤、Notebook 实验与图表、知识深化主题和验收条件。[教学标准](teaching_standard.md)规定深度讲义应包含先修知识、直觉、推导、手算、反例与练习，并给出标准化与 Ridge 的完整教学示例。知识讲解不能仅限于“项目用了哪个函数”，要帮助读者理解其他问题中的同类原理。

阶段 Notebook 按阶段目标组织输入、执行步骤、检查和产出；知识讲义解释原理，工程技术文档说明接口与排错，详细计划规定范围与验收。四类材料分别交付、分别核对，不能相互替代。结构整理和去重须保持知识链完整，保留必要解释、例子、练习和证据；运行通过不能代替对原理的理解。

初次使用可以先运行[阶段 0 工程基础](../../notebooks/00_engineering.ipynb)，在第 1 章查解释器、路径、依赖与哈希。想从结果入手，可以先做[三股算例](14_powell_posttraining.md#feature-shape-policy-class)，再读[第 18 章的教材对照](18_mlft_model_comparison.md)和[正式预测结果](../../results/stock-ranking-02/prediction.md)。

原有九章保留原理、公式、算例及总工作台 EDA。第 10—12 章对应阶段 1—3 的 29 个合成机制步骤，第 13 章对应阶段 4 的十三步最终拟合/恢复，第 14 章对应阶段 E Notebook 的 18 步后训练流程。阶段 E 合并时六本 Notebook 共 93 个代码格的证据按当时版本保留；阶段 5 新增[第 15 章](15_evaluation_uncertainty.md)及十四步 05 Notebook，并将 08 统计步骤接入公共实现，新的执行与测试证据单独登记。阶段 6 新增[第16章](16_backtest_costs.md)与十三步06回测Notebook；阶段7新增[第17章](17_freeze_holdout_reproduction.md)及十四步07冻结/复现Notebook，新增[第18章](18_mlft_model_comparison.md)对照MLFT出版结果与本项目开发输出；阶段 0 把工程基础整理成了可独立运行的路径、哈希与测试实验。

2026-11-12 的参考资料记录核对了 MLFT 第三版分卷与 Powell 2022 原书的相关章节，并对照固定版本的 MLFT 官方源码补充讲解。先看[两本书与项目的对应关系](book_alignment.md)和[原书页码/源码版本索引](reference_index.md)。已读关键页、已运行教学例子、待运行原工程分别记录；尚未运行官方原案例；本项目已完成一次真实云端研究，本地独立重训和跨机器比较仍待提供。

## 阶段 Notebook 的目标、输入与产出

下表说明当前阶段入口的实际范围。默认合成输入用于检查机制和工程衔接，不代表已经运行真实行情实验；正式研究继续使用登记的来源、协议与命令。

| 阶段入口 | 阶段目标 | 当前默认输入 | 主要产出 |
| --- | --- | --- | --- |
| [阶段 0](../../notebooks/00_engineering.ipynb) | 追踪环境、配置、调用与文件身份 | 本机环境和临时合成输入 | 运行证据、可重复性核对、错误诊断及归档 |
| [阶段 1](../../notebooks/01_data_and_features.ipynb) | 核对行情口径、特征和周标签 | 小型合成 OHLCV 与交易日历 | 审计、特征和标签中间表及检查记录 |
| [阶段 2](../../notebooks/02_splits_preprocessing.ipynb) | 核对信息边界和训练期变换 | 合成周度样本与时间边界 | 样本归属、训练阈值、冻结变换和泄漏反例 |
| [阶段 3](../../notebooks/03_models_validation.ipynb) | 连接模型计算、官方接口和验证选择 | 合成回归、树分裂与排序算例 | 拟合与选优检查、192 次验证搜索计划 |
| [阶段 4](../../notebooks/04_final_fit_persistence.ipynb) | 从已核验选择得到可恢复预测函数 | 合成面板与实际生成的开发验证包 | 六模型包、八规格预测包、恢复与完整性记录 |
| [阶段 E（08）](../../notebooks/08_powell_extension.ipynb) | 核对初始化、排序目标、优化与恢复 | 合成周度特征和收益 | 五组短运行、梯度/预算/恢复记录与完整搜索计划 |
| [阶段 5](../../notebooks/05_evaluation_uncertainty.ipynb) | 将固定预测转成统计证据 | 人工合成预测；可选已核验的合成预测包 | 周指标、配对区间、覆盖状态及核验记录 |
| [阶段 6](../../notebooks/06_backtest_costs.ipynb) | 将评分转成含成本账户 | 同源合成行情与实际生成的模型/预测包 | 交易账本、净值、回测包与重放记录 |
| [阶段 7](../../notebooks/07_freeze_reproduction.ipynb) | 核对冻结、测试、报告和独立重训 | 同源合成开发输入与完整合成测试快照 | 冻结/绑定包、测试报告、追溯与复现差异 |

总工作台默认负责开发数据、面板、分区与预处理；`main` 的连续路线还提供从头训练或三个 ZIP 恢复、开发统计，以及显式开启的冻结至报告，使用固定 Drive 目录与中文运行索引；阶段 Notebook 展开各阶段的执行与核对。知识章节的推导、手算和练习为这些步骤提供解释，不能由产物文件替代。

## 建议阅读顺序

| 章节 | 需要回答的问题 | 当前实现状态 |
| --- | --- | --- |
| [1. 工程基础](01_engineering.md) | 包、依赖、配置、Git 和测试怎样组成一个可维护项目？ | 已有工程骨架、CLI 和离线测试 |
| [2. 数据获取与清洗](02_data_and_cleaning.md) | 如何取得行情、解释字段并处理异常？ | 候选留档、2015 年筛选和开发快照已实现；证券历史映射仍有限制 |
| [3. 特征、标签与时间分区](03_features_labels_splits.md) | 每条训练样本是什么？怎样避免使用未来信息？ | 15 特征、共享资格、周度标签、四折分区及训练段预处理已实现 |
| [4. Ridge 与 LightGBM](04_models.md) | 模型如何学习？哪些使用官方库，哪些需要自己写？ | 固定网格、四折验证与六规格最终拟合已实现；真实云端训练与测试见下方结果索引 |
| [5. 评价与回测](05_evaluation_backtest.md) | 排序好是否等于收益高？怎样计算成本和不确定性？ | 周度指标已有；阶段 5 提供配对区间与可核验报告，验收证据按版本登记；阶段6新增日频账本与三成本回测 |
| [6. 完整复现](06_reproducibility.md) | 怎样从固定代码和数据重新得到同一组表图？ | 保存加载、统计与账本重放可用；真实云端研究已完成，本地独立重训待提供 |
| [7. Powell 后训练扩展](07_posttraining.md) | 为什么更换目标和训练方法可能改变排名？如何公平比较？ | 已对照原书补充推导；E 工程与阶段 Notebook 已合入 main，真实云端实验已完成 |
| [8. 教材机制实验](08_book_labs.md) | 如何用已知答案核对 SPSA、Gaussian 梯度和 KL？ | 独立 NumPy 合成例子已执行；本章例子与另行登记的真实股票实验分开 |
| [9. Colab / Jupyter 操作](09_colab_workflow.md) | 怎样分步运行、核对中间产物并保存数据？ | `main` 保留标准四折/EDA 路线，另有固定目录的训练或恢复、第 14 节开发统计与显式第 15 节正式流程；真实运行遵循阶段 7 SOP |
| [10. 数据与特征实验](10_data_features_lab.md) | 从原始表到一行可训练样本，调整、缺失和窗口分别改变了什么？ | 阶段 1 Notebook 与十个合成机制步骤；不下载行情 |
| [11. 时间边界与预处理实验](11_temporal_preprocessing_lab.md) | 如何逐行证明可用信息、理解尺度和检测泄漏？ | 阶段 2 Notebook 与十个合成机制步骤；分区包和冻结变换核对 |
| [12. 模型与选择实验](12_models_validation_lab.md) | Ridge、树与提升怎样计算，怎样避免误读验证选优？ | 阶段 3 Notebook 与九个合成机制步骤；不运行完整 192 搜索 |
| [13. 最终拟合与持久化](13_final_fit_persistence.md) | 选好参数后为什么重新拟合？如何证明新进程恢复同一函数，哪些结论不能由哈希保证？ | 阶段 4 Notebook 与十三步合成实验，实际 192 次开发拟合加 6 次最终拟合；人工审查单列 |
| [14. Powell 后训练深入实验](14_powell_posttraining.md) | 五元素怎样落到状态、参数、梯度、预算和证据？奖励提高为何不等于泛化提高？ | E 定向检查与 18 步阶段 Notebook 运行已通过；全量测试/对应提交 CI 单列；E 原版本已合入 main；统计交接按阶段 5 版本单独验收；真实训练与测试结果另行登记 |
| [15. 评价与统计不确定性](15_evaluation_uncertainty.md) | 如何解释配对、种子和相关周，怎样分清区间、覆盖与选择偏差？ | 阶段 5 实现与十四步阶段 5 Notebook（05）从 main 运行，检查证据按版本登记；不拟合真实模型、不解封测试 |
| [16. 组合、成本与回测](16_backtest_costs.md) | 评分怎样变成自融资交易与日频净值？缺数据、成本与种子怎样影响证据？ | 阶段6工程及十三步阶段 6 Notebook（06）已合入 main；默认使用合成输入，真实云端回测结果另行登记 |
| [17. 冻结、测试与独立复现](17_freeze_holdout_reproduction.md) | 怎样隔离选择与测量、追溯T4、区分恢复与真正重训？ | 阶段7工程与十四步阶段 7 Notebook（07）已合入 main，默认使用同源合成输入；真实云端训练与测试已完成，本地独立复现待提供 |
| [18. MLFT模型结果与项目比较](18_mlft_model_comparison.md) | 为什么不能直接比较书中和项目的IC、MSE与区间？怎样解释低IC及模型差异？ | 核对出版表格与固定官方源码，区分用户提供的开发数值、完整包核验与合成验收；未运行原书案例 |

阶段 E 的学习位置紧接阶段 4：先回顾第 7—8 章，再读[第 14 章深入讲义](14_powell_posttraining.md)并运行[阶段 E Notebook（08）](../../notebooks/08_powell_extension.ipynb)。操作、API、恢复与排错另见[工程技术指南](../posttraining_guide.md)，范围、18 步执行清单和验收见[详细展开计划](../stage_e_development_plan.md)。四项材料分别验收，不能以机制脚本代替完整训练编排或深度讲解。

阶段 5 紧接 E，阅读[第 15 章](15_evaluation_uncertainty.md)、运行[05 Notebook](../../notebooks/05_evaluation_uncertainty.ipynb)，并结合[技术指南](../evaluation_guide.md)与[详细计划](../stage_5_development_plan.md)。共享 [evaluation 模块](../../src/stockrank/evaluation/)适配主线/E 的核验来源，保存逐周、配对、区间与来源证据；开发验证和训练内描述都不是独立最终测试。

阶段6阅读[第16章](16_backtest_costs.md)、运行[06 Notebook](../../notebooks/06_backtest_costs.ipynb)，并结合[工程指南](../backtest_guide.md)与[展开计划](../stage_6_development_plan.md)。同源合成OHLC→实际特征/标签→正式接口生成的模型与预测→五本账/重放形成可核验的阶段输入输出链；首次准备包含合成主线及E训练，回测本身不fit，资源分别记录。

阶段7阅读[第17章](17_freeze_holdout_reproduction.md)、运行[07 Notebook](../../notebooks/07_freeze_reproduction.ipynb)，结合[工程与报告指南](../reproduction_report_guide.md)和[详细计划](../stage_7_development_plan.md)。两步固定规则与模型、先记访问再取快照、104完整持有期、T4逐周/股票反向链与reload/retrain分别呈现。两套合成流程实际拟合用于核对独立重训，不把合成结果写成市场确认；真实云端结果的本地独立重训仍未验证。课程报告、展示材料及录制与提交状态统一见[报告指南](../reproduction_report_guide.md#11-报告ppt和课程提交)。

读到真实开发输出后，可结合[第18章](18_mlft_model_comparison.md)比较MLFT的Ridge/LightGBM案例。重点是股票池、标签期限、信号频率、特征和验证方法是否相同，以及单模型均值区间与同周配对差区间的区别；书中较高分数不是本项目的验收阈值。该章保留较早工程运行 `20261206T185929Z-41f0e452` 的开发数值及其核验限制；不要与随后 [`stock-ranking-02` 的开发和测试结果](../../results/stock-ranking-02/README.md)混用。

连续工作台现从 [`main`](https://colab.research.google.com/github/NobunagaK/ridge-lightgbm-stock-prediction/blob/main/notebooks/colab_workflow.ipynb) 打开，表单 `REPO_REF="main"`。`WORKFLOW`默认`standard`；显式`train_and_evaluate`从头开发训练，`restore_and_evaluate`只复用已有开发结果，两者接阶段5。固定位置是 `DRIVE_BACKUP_DIR/experiments/<EXPERIMENT_NAME>/`，可随时打开 `运行索引.md` / `experiment.json`。完整正式流程另需`FINAL_ACTION`和接触声明，并先自动生成`development_backtests/`中的开发折三成本回测；**未知或已接触过留出结果不能填写`untouched`**，项目[既往记录](../holdout_access_log.md)不能因新名字或环境重启抹除。完整操作见[第9章§9.15](09_colab_workflow.md#915-从头训练固定目录与可选正式流程)。

后续每次提交都应复查对应章节的代码入口、例子和验收证据，按实际影响补充或修正；无需改动时记录原因。完整检查范围见[文档影响复查](../stage_delivery_plan.md#14-每次提交分支或-pr-前的文档影响复查)。文档不会因为讲到了后续阶段，就意味着该阶段已经完成。

分区与预处理入口为 `prepare-folds`、`verify-folds` 和 Python `folds.load_fold`，代码见 [splits.py](../../src/stockrank/splits.py)、[preprocessing.py](../../src/stockrank/preprocessing.py) 与 [folds.py](../../src/stockrank/folds.py)。阶段 3 新增 [models.py](../../src/stockrank/models.py)、[metrics.py](../../src/stockrank/metrics.py) 与 [validation.py](../../src/stockrank/validation.py)，以及 `plan-validation`、`validate`、`verify-validation`。计划命令不拟合模型；`validate`会实际拟合；工程验收使用合成输入，明确启动真实开发实验则使用已核验的市场快照与完整协议，两类证据分别登记。

阶段 4 新增 [final_fit.py](../../src/stockrank/final_fit.py)、[persistence.py](../../src/stockrank/persistence.py)、[baselines.py](../../src/stockrank/baselines.py) 和 [prediction.py](../../src/stockrank/prediction.py)。`fit-final` 在验证胜者核验后，对全部合格成熟开发行重新拟合三组预处理和六个模型；`verify-final-models` 核对保存包，`predict` 只做开发面板冻结预测、不评分。B0 为零收益 MSE 参考，B1 为未经预处理的 `ret_20` 排序参考，B2由阶段6依据完整信号资格建立等权组合。深入原理见第 13 章，命令、字段、版本恢复与排错见[最终拟合技术指南](../final_fit_guide.md)，分步执行入口见[阶段 4 Notebook](../../notebooks/04_final_fit_persistence.ipynb)；这三类交付不能互相替代。

历史真实 50 股快照的审计记录不代表模型训练结果；重放时需另外取得相应快照。2026-12-07 的真实云端实验已完成主线与 E 开发、联合冻结、最终拟合、受控测试、回测及报告素材，见[`stock-ranking-02` 结果与证据索引](../../results/stock-ranking-02/README.md)。本地独立重训与跨机器比较尚未提供，不能用已保存模型的加载核验替代。阶段1—7与E已合入`main`，历史开发分支及其检查证据继续保留；00—08 和总工作台的入口与所用分支见[Notebook 导航](../../notebooks/README.md)。旧 checkout 不自动更新，须核对实际 commit 是否包含对应阶段接口。Notebook、测试、CI 和版本状态分别记录在[开发记录](../experiment_log.md)；各阶段 Notebook 的网页交互和执行范围须按各自记录核对，不能由本次云端研究完成推定全部交互已验收。

教材定位依据[来源索引](reference_index.md)；2026-11-24对第16章所需MLFT书页414—415/425—426及M16执行函数作限定复核。独立推导与合成演示不是官方案例收益复现。需要离线阅读时，可按 [PDF 导出说明](../learning-pdfs/README.md) 将当前全部讲义和 Python 算例分别生成为 PDF，并取得一个 ZIP。旧版 12 份 PDF 按历史版本单独存放。

分步操作入口是 [colab_workflow.ipynb](../../notebooks/colab_workflow.ipynb)。默认 `synthetic` 生成虚构数据，经实际筛选代码取 50 股，再执行审计、面板和四折预处理；不下载 Yahoo 行情，默认不训练模型。可选合成开发验证需要显式开启 `RUN_SYNTHETIC_VALIDATION`，仅接受明确标为合成的数据。首次安装环境仍可能联网。标准模式的真实输入先用于数据准备；两种连续工作流的训练/复用与正式终点另由明确表单控制，详情见[第 9 章](09_colab_workflow.md)。当前公开仓库先匿名克隆，无需 GitHub token；仅识别到认证失败才使用隐藏凭据后备路径。Colab 首次启动、独立的 Drive 授权及浏览器下载仍需在实际运行时验证，不能用云端合成执行代替这些证据。

阶段 Notebook 的使用顺序和 Colab 链接见 [Notebook 导航](../../notebooks/README.md)，均不要求先运行总工作台。阶段 1—3 是独立小型机制步骤；阶段 4 的十三步按顺序建立并保留合成输入、真实执行的 192 项开发验证包及六个最终模型包，同会话重复相应单元会核验复用，重新启动新会话则重新计算。步骤 JSON、图表 PNG/PDF 和带来源哈希的归档均留存。各阶段 Notebook 当前默认使用虚构输入，即使列名与正式特征相同，也不能将其结果解释为股票预测证据。

## 先分清三种“接口”

| 接口 | 本项目的使用方式 | 是否把训练交给远程服务？ |
| --- | --- | --- |
| 行情网络接口 | 用第三方 `yfinance` 获取 Yahoo Finance 数据 | 否，只取得数据；`yfinance` 不是 Yahoo 官方 SDK |
| 模型库的 Python API | 用 `sklearn.linear_model.Ridge`、`lightgbm.LGBMRegressor` 的 `fit` / `predict` | 否，计算发生在当前本地或云机器上 |
| 托管模型预测 API | 向远程模型服务提交请求、取得预测 | 当前方案不使用 |

所以，本项目的正式基线会使用成熟库的算法实现，在自己的数据上训练模型；数据加工、验证设计、实验管理和回测由项目代码负责。学习算法时，再用小型手算和 NumPy 例子核对其内部原理。

## 一条样本经过的路径

```mermaid
flowchart LR
    A[原始行情快照] --> B[字段审计与调整价格]
    B --> C[只使用历史的日频特征]
    C --> D[周度信号与资格]
    B --> E[未来开盘到开盘标签]
    D --> F[按时间分区]
    E --> F
    F --> G[训练期拟合预处理和模型]
    G --> H[开发验证与设置选择]
    H --> Q[联合冻结主线与E规则]
    Q --> R[固定设置并重新拟合最终模型]
    R --> K[绑定模型与预处理产物]
    K --> I[最终预测与评价]
    I --> J[辅助回测与结果表图]
```

图中标签由后续行情计算，但训练程序只能使用在训练截止时已经实现的标签。把标签写在同一张表里，不代表它在信号时点已经可知。

## 怎样判断自己学会了

读完一章后，尝试用自己的话解释原理及假设，用几条合成数据手算结果，指出一个适用边界或反例，再把方法用于一个不同的小问题；最后对应到本项目的函数或验收测试。知识讲义保留练习与解答提示；阶段 Notebook 将相关核对放在对应输入、步骤和结果旁，便于理解和复查。模型是否赚钱不决定这些学习目标是否完成，代码通过测试也不替代对原理的理解。
