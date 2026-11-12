# CS5487 Course Project Proposal

> 英文部分与一页 PDF 的正文一致，适用于提交。中文部分供理解和实施参考，不计入英文 PDF。本项目由 Zefeng Chen（72610952）独立完成。

## Weekly Stock Return Prediction and Ranking

**Ridge Regression versus LightGBM**

**Student:** Zefeng Chen (72610952)

### 1. Research question and course connection

Does nonlinear modelling improve unseen-period stock return prediction and ranking over a regularised linear model using the same information? I compare Ridge regression with LightGBM, following the disciplined research workflow in Jansen [1]. Ridge grounds the project in CS5487 least-squares regression, Gaussian priors, maximum a posteriori (MAP) estimation and regularisation [2]; LightGBM tests whether nonlinearities and interactions add value.

### 2. Data, features and prediction target

I will obtain daily US equity OHLCV data for 2015-2025 from Yahoo Finance via yfinance. A documented 50-stock panel will be fixed before modelling; selection within a retrospective candidate list will use 2015 liquidity. Survivorship bias and missing delisting coverage will limit conclusions to this panel. Fifteen features will describe lagged returns, moving-average deviations, price position, volatility and relative volume; 2015 supplies warm-up history. Features are observed at each week's final trading close. The target is the corporate-action-adjusted return from the next session's open to the next weekly rebalance open.

### 3. Models and leakage-controlled experiment

Pooled stock-week Ridge and LightGBM regressors will use identical eligible observations and feature sets. Expanding-window validation will train from 2016 and validate separately on 2020, 2021, 2022 and 2023. Dates will remain intact across stocks; training labels must end before each validation boundary. Clipping and Ridge standardisation will be fitted on training data only. Eight predefined settings per model will be selected by mean validation Rank IC. Return-only, price/volatility and full-feature experiments will isolate feature contributions. After freezing the protocol, each selected specification will be refitted on eligible 2016-2023 observations and evaluated once on 2024-2025, without test-driven tuning.

### 4. Evaluation and success criteria

The primary endpoint is mean weekly cross-sectional Spearman correlation (Rank IC); the prespecified comparison is full-feature LightGBM minus Ridge, with a paired time-block bootstrap interval. Secondary measures include MSE, yearly stability and a 20-day momentum ranking baseline. An illustrative, long-only portfolio will equally weight the top 20%, trade at the next open, and be compared with equal-weight and momentum portfolios on the same universe. I will report cumulative return, daily maximum drawdown, turnover and sensitivity to 0, 10 and 25 bp one-way costs. Success means a reproducible, leakage-controlled comparison with explanations of gains or failures. Positive, stable test Rank IC and improvement over baselines would support predictive value; profitability is not assumed.

### 5. Work plan and references

Week 1: data audit and features; Week 2: validation, tuning and protocol freeze; Week 3: sealed-test evaluation and analysis; Week 4: report, poster and reproducible code. I will independently implement and verify the pipeline and document the work. Reused code will be acknowledged.

[1] S. Jansen, Machine Learning for Trading, 3rd ed., Packt, 2026, Chs. 6-8, 11-12, 16. [2] CS5487 lecture slides: Week 2, pp. 24-27; Week 3, pp. 13, 19.

---

## 中文对照：周度股票收益预测与排序

**Ridge 回归与 LightGBM 的比较**

**学生：** Zefeng Chen（72610952）

### 1. 研究问题与课程联系

在使用相同信息的条件下，非线性模型能否比正则化线性模型更好地预测和排序未见时期的股票收益？本项目遵循 Jansen [1] 的研究流程，对比 Ridge 回归与 LightGBM。Ridge 对应 CS5487 的最小二乘回归、高斯先验、最大后验估计（MAP）与正则化 [2]；LightGBM 用于检验非线性关系和特征交互是否带来增益。

### 2. 数据、特征与预测目标

拟通过 yfinance 获取 Yahoo Finance 的 2015—2025 年美国股票日频 OHLCV 数据。在建模前固定并记录 50 只股票的样本，使用 2015 年流动性在回顾性候选名单中筛选。由于存在生存者偏差且退市数据可能不完整，结论仅适用于该样本。15 个特征涵盖滞后收益、均线偏离、价格位置、波动率和相对成交量；2015 年用于特征预热。每周最后一个交易日收盘时形成特征，预测从下一交易日开盘至下一次周度调仓开盘的公司行动调整后收益。

### 3. 模型与防泄漏实验设计

采用合并股票与周度样本的 Ridge 和 LightGBM 回归模型，使用相同的合格观测和特征组合。扩展窗口从 2016 年开始训练，分别以 2020、2021、2022、2023 年作验证。相同日期的股票保留在同一分区，训练标签结束时间必须早于对应验证边界。截尾和 Ridge 标准化仅在训练数据上拟合。每种模型预设 8 组参数，以平均验证 Rank IC 选择；比较仅收益、价格/波动率、完整特征三个组合。方案冻结后，用合格的 2016—2023 年样本重新拟合各选定规格，在 2024—2025 年进行一次最终评估，不依据测试结果调参。

### 4. 评价与成功标准

主要指标为每周横截面 Spearman 相关系数的均值（Rank IC）；预先指定的主要比较为完整特征下 LightGBM 与 Ridge 的差值，并使用配对时间区块 bootstrap 区间衡量不确定性。辅助指标包括 MSE、年度稳定性及 20 日动量排序基准。示例性多头组合等权持有预测排名前 20% 的股票，于下一开盘执行，并与同股票池等权组合和动量组合比较。报告累计收益、基于日频净值的最大回撤、换手率及单边 0、10、25 基点成本敏感性。成功标准是完成可复现且控制泄漏的比较，解释改善或失败原因。持续为正的测试 Rank IC 和相对基准的改善将支持预测价值，但不预设能够盈利。

### 5. 工作安排与参考资料

第 1 周完成数据审计和特征；第 2 周完成验证、调参和方案冻结；第 3 周完成封存测试集评估和分析；第 4 周完成报告、海报和可复现代码。由本人独立实施和核验研究流程，并记录完成的工作；引用所有复用代码。

**参考资料：**

- [1] Jansen, S. (2026). *Machine Learning for Trading*, 3rd ed. Packt. 第 6—8、11—12、16 章。
- [2] CS5487 课件：第 2 周第 24—27 页；第 3 周第 13、19 页。

## GitHub 文件位置

建议将本文件保存为 `docs/proposal.md`，将英文 PDF 保存为 `docs/proposal.pdf`，将研究开发计划保存为 `docs/research_plan.md`。仓库 `README.md` 链接这三份文档。课程正式提交仍按 Canvas 要求完成。
