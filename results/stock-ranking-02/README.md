# 50 只美股的周度收益排序实验

2024–2025 年的 104 个测试周中，15 特征 LightGBM 相对同特征 Ridge 的平均 Rank IC 差为 **+0.00382**，95% 区间为 **[−0.03965, +0.03930]**。阶段 E 的策略梯度和 SPSA 相对监督重训 Ridge 的平均差值均为负，两项区间均跨零。此次留出测试没有确认三项预设的排序改善。[预测结果与统计区间](prediction.md)

在每次买入和卖出各计 10 bp 成本的回测中，Ridge 组合累计收益 **54.30%**，LightGBM 组合为 **36.06%**，全股票等权基准为 **51.46%**。Rank IC 衡量当周全部股票的排序，组合收益还受入选前 20% 的个股、持仓路径及费用影响。[三档成本回测与逐周案例](portfolio.md)

本次实验的[精简英文报告](../../docs/submission/report.pdf)、[详细英文报告](../../docs/submission/report_full.pdf)、[展示幻灯片](../../docs/submission/spotlight.pptx)和[逐页讲稿](../../docs/submission/spotlight_script.md)使用下列冻结结果。

## 如何读这次实验

| 环节 | 本次运行 | 可核对的材料 |
| --- | --- | --- |
| 数据 | 50 只美股，15 个价量特征，预测下一次周度调仓前开盘到开盘的收益。开发面板有 20,850 个股周，20,800 个标签在开发期内成熟。 | [T1 样本量](tables/T1.csv) · [特征相关性](eda/02_feature_spearman.png) |
| 开发验证 | 2020–2023 年逐年向前验证。主线完成 192 次拟合，扩展完成 144 条曲线和 18 项消融。三项开发比较各有 204 个共同周，开发验证参与了选参。 | [T2 主线候选及胜者](tables/T2.csv) · [三项开发比较](development/comparisons.csv) · [完整数值摘要](development/summary_public.json) |
| 冻结与最终训练 | 先锁定选择、预算、种子、指标和交易成本，再完成最终拟合并登记模型。测试前对既往接触状态的声明为 `untouched`。 | [冻结协议](evidence/frozen_protocol.yaml) · [环境与代码版本](evidence/freeze_record.json) · [阶段记录](evidence/state_public.json) |
| 正式测试 | 2024–2025 年共 5,200 个股周。R3 和 L3 使用同一批周和股票比较。扩展先在每周计算各个种子的指标，再跨种子取均值。 | [T3 全期与分年指标](tables/T3.csv) · [T4 配对比较](tables/T4.csv) · [扩展假设与判断](extension/outcomes.json) |
| 组合与费用 | 下一开盘执行。模型组合持有排名前 20% 的合格股，B2 等权持有全部合格股。三档单边费用为 0、10、25 bp。 | [T5 收益与风险](tables/T5.csv) · [预设案例](cases/selections.json) |
| 教材对照 | 开发期与留出期结果分别与 MLFT 第三版的美股和 ETF 案例对照。股票池、预测期限和开收盘时点的差异影响可比性。 | [教材对照表](mlft_comparison.md) |

这 50 只股票来自回顾性的候选名单，再按 2015 年流动性筛选。名单可能遗漏后来退市的公司。结果反映这组股票与这段行情，未覆盖当时全市场；成本回测使用固定费率，实际成交冲击还会随交易规模变化。[股票池和偏差说明](../../docs/research_development_plan.md)

## 查看图表

| 问题 | 图 |
| --- | --- |
| 各折用哪些年份训练与验证？ | [F1 研究时间轴](figures/F1.png) · [四折数据切分](eda/01_time_splits.png) |
| 特征变换和开发标签有什么特点？ | [V1 训练特征相关性](eda/02_feature_spearman.png) · [截尾与标准化前后](eda/03_preprocessing.png) · [各年标签分布](eda/04_weekly_labels.png) |
| 模型排序和前 20% 组合的表现是否一致？ | [F2 排序表现](figures/F2.png) · [F3 10 bp 净值与回撤](figures/F3.png) · [0 bp](figures/F3_cost_0bp.png) · [25 bp](figures/F3_cost_25bp.png) |
| 增加价量特征后，主线测试期排序如何变化？ | [F4 三组特征的排序表现](figures/F4.png) |
| 阶段 E 的估计对抽样有多大不确定性？ | [扩展区块区间](extension/bootstrap_results.json) · [五个种子明细](extension/seed_breakdown.json) |

## 运行版本与证据范围

实验名为 `stock-ranking-02`。2026 年 12 月 7 日，Colab 在提交 `03a53d9` 上完成了从冻结到报告导出的七步。完整运行以 Drive 归档中的固定行情快照、预处理器和模型作为重放输入。这里提供报告用的汇总表、图、部分逐周依据和原始校验值，可离线阅读。测试前的接触声明由研究者填写。现有证据覆盖一次云端实验，本地独立重训尚无结果。[运行源码](https://github.com/NobunagaK/ridge-lightgbm-stock-prediction/tree/03a53d9d08b0c165b73c91221f2d46119654e3a0) · [该版本工作台](https://github.com/NobunagaK/ridge-lightgbm-stock-prediction/blob/03a53d9d08b0c165b73c91221f2d46119654e3a0/notebooks/colab_workflow.ipynb) · [正式运行指南](../../docs/reproduction_report_guide.md)

### 八份原始材料的去向

| 原始材料 | 本页保留的内容 |
| --- | --- |
| 正式报告 ZIP | 提取 T1–T5、主图和成本敏感性图、扩展比较、案例与相应逐周表。原始全包清单的 SHA-256 登记在阶段记录中。 |
| 开发评价 `summary.json` | [开发摘要](development/summary_public.json)保留原始数值，移除两处临时挂载目录，并另附可直接查看的[比较表](development/comparisons.csv)。 |
| `运行索引.md` | 本页按阶段重编索引，使用仓库相对链接；各原始阶段包的目录名和哈希可在[阶段记录](evidence/state_public.json)中查找。 |
| `mlft_comparison.md` | [教材对照表](mlft_comparison.md)保留上传的数字，将结尾的校验提示改为本页可访问的文件。 |
| `state.json` | [阶段记录](evidence/state_public.json)保留状态、时间线和各阶段清单哈希，移除 Drive 挂载路径。 |
| `frozen_protocol.yaml` | [冻结协议原件](evidence/frozen_protocol.yaml)。 |
| `freeze_record.json` | [冻结记录原件](evidence/freeze_record.json)。 |
| EDA ZIP | [时间划分](eda/01_time_splits.png)、[相关性](eda/02_feature_spearman.png)、[预处理](eda/03_preprocessing.png)与[标签分布](eda/04_weekly_labels.png)四张原始 PNG。图中的留出期封存说明对应开发数据分析时点。 |

对照原归档时，[校验值索引](evidence/source_hashes.json)中的 `source_sha256` 对应八份上传原件，`original_file_sha256` 对应本目录逐字节保留的文件。两份经路径清理的 JSON 以及本页整理的 Markdown、CSV 属于阅读版。完整上游预测、模型和行情留在实验归档中。
