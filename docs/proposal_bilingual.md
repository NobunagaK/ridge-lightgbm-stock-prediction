# CS5487 Course Project Proposal

> 更新：2026-11-22（英文提交版内容不变）。英文部分是[一页提交版 PDF](CS5487_Proposal.pdf)的源稿；中文部分解释研究范围和实施条件，不放入提交版 PDF。当前已实现股票池、开发面板、时间分区、预处理及基线模型开发验证代码，仅完成合成正确性检查；尚无真实行情训练结果，最终拟合、回测和股票后训练仍待实现。本文不包含模型研究结果。

<!-- BEGIN ENGLISH PROPOSAL -->

## Weekly Stock Return Prediction and Ranking

**Ridge, LightGBM and an Exploratory Policy-Search Extension**

**Student:** Zefeng Chen (72610952)

### 1. Research question and course connection

Does nonlinear modelling improve unseen-period stock return prediction and ranking over a regularised linear model using the same information? I will compare Ridge regression with LightGBM, following Jansen's research workflow [1]. Ridge connects to CS5487 least squares, Gaussian priors, maximum a posteriori (MAP) estimation and regularisation; LightGBM tests whether nonlinearities and feature interactions add value.

### 2. Data, features and prediction target

Daily US equity OHLCV data for 2015-2025 will be obtained from Yahoo Finance via yfinance. A panel of approximately 50 stocks will be fixed using 2015 liquidity within a documented retrospective candidate list; survivorship and delisting biases limit generalisation. Fifteen features cover lagged returns, moving-average deviations, price position, volatility and relative volume, with 2015 for warm-up. Signals use each week's final trading close; labels are corporate-action-adjusted returns from the next session's open to the next weekly rebalance open.

### 3. Models and leakage-controlled experiment

Pooled stock-week Ridge and LightGBM regressors will use identical eligible observations and feature sets. Expanding-window validation starts training in 2016 and validates separately on 2020, 2021, 2022 and 2023. Dates remain intact across stocks; training labels must mature before validation begins. Clipping and Ridge standardisation use training data only. For each return-only, price/volatility or full-feature group, the best of eight predefined settings per model will be selected by mean validation Rank IC. Selected baselines will be refitted on eligible 2016-2023 observations. All choices, including extension inclusion, settings and budgets, will be frozen before a single 2024-2025 test evaluation, without test-driven tuning.

### 4. Evaluation and success criteria

The primary endpoint is mean weekly cross-sectional Spearman correlation (Rank IC); the prespecified comparison is full-feature LightGBM minus Ridge, with a paired time-block bootstrap interval. Secondary measures include MSE, yearly stability and a 20-day momentum ranking baseline. An illustrative long-only portfolio will equally weight the top 20%, trade at the next open, and be compared with equal-weight and momentum portfolios on the same universe. I will report cumulative return, daily maximum drawdown, turnover and sensitivity to 0, 10 and 25 bp one-way costs. Success means working baselines and a reproducible, leakage-controlled comparison with evidence-based explanations of the results. Positive, stable test Rank IC and improvement over baselines would support predictive value; neither improvement nor profitability is assumed.

### 5. Exploratory extension: Powell-inspired post-training

Subject to baseline completion and development checks, I will explore post-training a Ridge scorer within Powell's policy function approximation (PFA) framework [2]. SPSA and policy gradient will target expected Rank IC while constraining deviation from the initial scorer, compared with Ridge refitted on the same available data. This optional, project-specific extension will document implementation limitations or absent gains; it does not replace the core comparison.

### References

[1] S. Jansen, *Machine Learning for Trading*, 3rd ed., Packt, 2026, Chs. 6-8, 11-12, 16.

[2] W. B. Powell, *Reinforcement Learning and Stochastic Optimization: A Unified Framework for Sequential Decisions*, Wiley, 2022, Ch. 12.

<!-- END ENGLISH PROPOSAL -->

---

## 中文说明：主研究与探索性扩展

**题目：** 周度股票收益预测与排序——Ridge、LightGBM 与策略搜索的探索性扩展。

**学生：** Zefeng Chen（72610952）。

### 1. 这份 proposal 承诺什么

必做主线是在相同数据、特征、时间分区和评价规则下，完成 Ridge 与 LightGBM 的可复现比较，解释非线性模型是否带来增益。研究成功不以 LightGBM 必须胜出、Rank IC 必须为正或组合必须盈利为前提，但仍需要正确的实现、足够的实验与清楚的分析；最终评分由课程教师决定。

Powell 后训练是明确列出的探索性扩展：在主线实现完成、关键正确性检查通过且时间允许时，尝试直接优化股票排序奖励。它提出一个需要实验回答的问题，不预先承诺能够训练成功或提升样本外表现。

这里“训练失败或没有提升”专指扩展中的后训练尝试：训练的是 Ridge 评分函数的参数，Powell 提供建模与优化思路。实现未通过正确性检查或训练不稳定时，只能记录实现限制，不能据此断言方法无效；训练和评价正确完成后却没有样本外提升，才构成该设计在本次实验下的性能负结果。Ridge/LightGBM 主线仍须完成有效训练与比较，但不要求其中一个模型一定胜出。

### 2. 数据和主线方法

计划通过 yfinance 获取 Yahoo Finance 的 2015—2025 年美国股票日频 OHLCV。候选名单及其来源留档，使用 2015 年流动性确定约 50 只股票；不能根据未来数据完整程度筛选。回顾性名单的生存者偏差、退市覆盖不足需要披露，结论仅适用于这个样本。

15 个特征涵盖滞后收益、均线偏离、价格位置、波动率和相对成交量；2015 年用于预热。每周最后交易日收盘形成信号，标签为下一交易日开盘至下一次周度调仓开盘的调整后收益。只有退出时点已到、完整收益已知的标签才能进入训练。

Ridge 与 LightGBM 使用相同合格样本和三个特征组合，每种模型预设八组参数。扩展窗口从 2016 年开始训练，分别验证 2020、2021、2022、2023 年，按验证 Rank IC 选定配置；预处理仅使用训练数据拟合。冻结后，主线用合格的 2016—2023 年观测重新拟合，再进行 2024—2025 年最终评估。

主要指标是平均周度横截面 Spearman 相关系数（Rank IC），主比较为完整特征下 LightGBM 减 Ridge，使用配对时间区块 bootstrap 区间。MSE、年度稳定性、动量基准，以及预测排名前 20% 等权组合的收益、日频回撤、换手和单边 0/10/25 基点成本敏感性属于辅助分析。等权全股票池和动量组合用于组合层面的比较。

### 3. Powell 的理论具体用在哪里

采用四类方法中的 **PFA（策略函数近似）**：将已经用收益标签训练的 Ridge 评分函数作为起点，再搜索其内部系数。五个元素分别是历史特征等当时已知状态、预测评分决策、后续行情与成熟标签、行情和标签记录的更新，以及排序奖励的优化目标。预测评分不会改变市场价格；这仍是历史数据上的训练和评价，不承诺实盘或在线交易系统。

拟议的训练目标结合 Gaussian 评分采样、Rank IC 奖励及相对初始策略的 KL 惩罚，比较 SPSA 与策略梯度；leave-one-out baseline 只用于策略梯度降方差。两种优化器使用相同的奖励调用预算，并披露总耗时。评估使用确定性评分排序，同时检查 MSE、评分尺度和随机种子稳定性，不能把随机训练奖励上涨直接等同于真实排序改善。

Powell 第 12 章提供 PFA、策略搜索及监督初始化的思路；**Gaussian＋Rank IC＋KL＋LOO 的组合是本项目改编，原书没有证明这套股票方案有效。**SPSA 源自 Spall，Powell §12.5 介绍了该方法。原文页码、来源与迁移差异见[原书索引](learning/reference_index.md)和[后训练讲解](learning/07_posttraining.md)。

扩展需要与使用同样可用历史数据重新拟合的 Ridge 对照，并包含监督排序损失对照，避免把多看了数据或更换目标的收益全部归因于优化器。完整实施时沿用[扩展研究计划](powell_prediction_posttraining_research_plan.md)中的初始化、数据分段、对照、预算和统计方法。该计划的“核心”“必做”指扩展内部要求，不意味着课程主项目必须完成整套扩展。LightGBM 后训练、小型 MLP、PPO 和在线更新不纳入本次承诺。

### 4. 怎样决定扩展是否继续

| 检查点 | 要证明什么 | 未通过时怎样处理 |
| --- | --- | --- |
| 主线实现 | 数据时点、标签、预处理、Ridge/LightGBM 验证和记录可靠 | 优先修复主线，暂不启动正式扩展 |
| 机制正确性 | 参数移植、零更新、奖励、梯度/扰动方向、KL 等满足已知答案或不变量 | 保留诊断记录；修复前不解释股票性能 |
| 开发期 pilot | 一个开发 fold 能完成训练与评价；数值有限，参考模型保持不变，参数与预测变化可追踪，预算可承担 | 修复或在最终测试前决定延期，并记录原因；不以必须赢过基线作为继续条件 |
| 最终冻结 | 是否纳入扩展、方法、参数、种子、预算、对照与分析均已固定 | 不接触最终测试表现 |
| 样本外评价 | 冻结方案在未用于调参的时期是否有改善、改善有多稳定 | 保留无提升或变差的结果，不追加调参直到“获胜” |

现有 NumPy 教学例子只核对部分数学机制，不能代替正式训练模块的检查，也不能证明真实股票实验会成功。不能只报告成功种子或只保留表现最好的优化器。若预算需要调整，应在最终测试前记录，保持对照公平，并说明偏离原扩展计划的内容。

**2024—2025 年测试边界：** 主线和扩展若共用该时期，必须在查看主线最终测试结果前一并完成扩展的纳入决定与协议冻结。若主线解封后才重新设计扩展，原测试期不能再称为该新设计的未见测试；应另设未用于开发的评价数据，或将结果明确列为探索性分析。

### 5. 内部实施安排与交付（不属于英文提交正文）

[课程说明第 2 页](PA-3-courseproject.pdf#page=2)要求最多一页，包含研究问题、具体方法、数据、特征、算法、评价和良好结果的定义，没有将 work plan 单独列为必需项。英文 PDF 因此保留独立的第 4 节 “Evaluation and success criteria”，以简短第 5 节介绍探索性扩展；时间安排保留在这里供开发参考。

以下周次是排期示意。实际执行遵循[实施路线](implementation_roadmap.md)：先完成拟运行范围内全部代码和离线检查，再开始云端真实行情训练，随后本地重训复现；排期不能绕过这一先后顺序。

| 阶段 | 工作 | 交付 |
| --- | --- | --- |
| 第 1 周 | 正式数据审计、股票池和特征 | 固定数据来源、资格规则、周度面板和检查记录 |
| 第 2 周 | 基线验证、参数选择；时间允许时完善扩展机制检查 | Ridge/LightGBM 开发期结果及可复核实现 |
| 第 3 周 | 扩展 pilot、可行性决定、完整开发实验（若纳入）、协议冻结 | 扩展纳入/延期记录和最终评估配置；未完成则延后扩展 |
| 第 4 周 | 一次最终评估、结果分析、报告、海报和复现说明 | 主线完整交付；附扩展结果或已完成尝试、失败原因与后续计划 |

相对周次用于安排工作，具体截止日按 Canvas 执行。现有课程说明要求 2—3 人组队；这里保留已提供的学生信息，不代表个人完成安排已获教师批准。

当前实际进展包括工程骨架、固定 50 股股票池、2015—2023 开发快照、15 个特征与周度标签、四轮时间分区和训练段预处理，以及独立教学机制检查。新增分区与预处理已用合成数据验证，本工作区尚未恢复真实开发面板；Ridge/LightGBM 实验、回测和股票后训练仍待实现。失败分析可以是扩展的诚实结论，但不能用它替代尚未完成的主线实验。

### 6. 文件与详细协议

- [英文一页 PDF](CS5487_Proposal.pdf)：供下载、审阅和课程提交；不含中文说明。
- [主研究开发计划](research_development_plan.md)：主线的具体数据、模型和评价约定。
- [Powell 扩展计划](powell_prediction_posttraining_research_plan.md)：条件允许时执行的完整扩展设计。
- [开发记录](experiment_log.md)：实际完成的工作与验证，区别于 proposal 中的计划。
- [课程原始要求](PA-3-courseproject.pdf)：正式提交仍需在 Canvas 完成。

参考书的版本、章节及已核对页码见[来源索引](learning/reference_index.md)。仓库不包含整本参考书。
