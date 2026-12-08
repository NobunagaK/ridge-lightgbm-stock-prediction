# 阶段 5 工程指南：固定预测、逐周评价与配对区间

本指南解释实际输入契约、调用方式、输出、核验和错误处理。统计原理、推导、反例与练习见[第 15 章](learning/15_evaluation_uncertainty.md)；详细范围与验收见[阶段 5 开发计划](stage_5_development_plan.md)；逐步合成实验见 [05_evaluation_uncertainty.ipynb](../notebooks/05_evaluation_uncertainty.ipynb)。四类材料分别维护，不能用一组命令代替完整学习。

阶段 5 提供固定预测的统计评价，工程交付时使用合成输入与已有产物核验。真实云端实验 `stock-ranking-02` 的开发评价、阶段 7 受控测试及报告证据另见[结果索引](../results/stock-ranking-02/README.md)；阶段 5 本身仍不提供测试解封或交易执行。代码落盘、定向/完整测试、Notebook 顺跑、人工审查与合并分开记录，实际状态见[开发记录](experiment_log.md)。

## 1. 环境与计算范围

复用锁定的 Python 3.12、NumPy/pandas/SciPy 环境，不新增训练后端或外部服务。Notebook 内核负责画图；项目统计在已有 `.venv` 子进程中运行，不把 Jupyter 安装进会被精确同步的工程环境。

```bash
uv sync --frozen --system-certs
source .venv/bin/activate
python -m stockrank.cli --help
```

评价不调用模型/预处理的 `fit`，不查询 Yahoo，不根据区间重新选模型。读取验证包时复核其既有选择，不产生新的选择。正式流程仍是全部约定代码和离线检查就绪后，再云端真实训练，最后本地独立重训；本指南的命令存在不改变执行顺序。

## 2. 两种来源与两个 family

`family` 为 `mainline` 或 `posttraining`；`source_kind` 为 `predictions` 或 `validation`。四种组合各自走现有上游核验，不能仅因为 CSV 列名相同就互换。

| family / 来源 | 上游检查 | 规格与统计用途 |
| --- | --- | --- |
| mainline / predictions | `prediction.verify_predictions` | 八确定性规格；最终模型在开发面板的 `in_sample` 描述 |
| mainline / validation | `validation.verify_selection`，包含验证包核验 | 选定六学习规格的四折保留预测，适配 B0/B1；`development_validation` |
| posttraining / predictions | `posttraining.runner.verify_posttraining_predictions` | 17 预测器：C-FROZEN/C-SUP＋三方法各五 seeds；`in_sample` |
| posttraining / validation | `posttraining.runner.verify_posttraining` | 11 预测器身份：两控制＋三方法各三开发 seeds；`development_validation` |

主线学习规格为 R1/R2/R3/L1/L2/L3，基准为 B0/B1；E 三优化方法为 C-RANK/E-PG/E-SPSA。缺规格、重复身份、缺固定 seed、源包失败或选择不一致不能靠缩小表格绕过。评价时只读冻结选择的参数/节点，未选候选不加入配对比较。

`in_sample` 说明这些预测来自已经在相同开发历史拟合的最终模型；即使数值很高、区间很窄，也不是未见测试。`development_validation` 中每折预测遵守其训练边界，但整体设置由开发验证选出，因此区间有选择后的解释限制。真正的 2024—2025 测试仍由阶段 7 门控，本模块没有解封选项。

来源类别根据包内绑定证据记录为 `synthetic/market/unknown`，不能由股票代码、目录名或预测形状猜测。既有上游入口的来源约束继续生效；未知不是默认真实，教学结果不因经过完整核验就变成市场结论。

## 3. 受控适配与标准输入

`adapters.load_evaluation_input(family, source_kind, path)` 返回 `EvaluationInput`：

| 成员 | 内容 |
| --- | --- |
| `panel` | 保留原行键、信号/入场时点、资格、标签与缺失原因的面板 |
| `predictions` | 七列统一表示：row_id、specification、seed、score_norm、y_pred_return、eligible、status |
| `calendar` | 从独立 XNYS 周日历生成的 signal_session 与 entry_year |
| `purpose` | in_sample 或 development_validation |
| `origin` | 来自保留证据的 synthetic、market 或 unknown |
| `provenance` | 来源清单/选择哈希、source role、完整 roster、seed_count、metric policies 等 |

主线收益模型的排序分数和收益预测具有相同来源数值；E 则显式使用归一化分数和还原后的收益。`score_norm` 对主线只是统一排序列名，不施加新的归一化。B1 的 score 是原始 ret_20，收益列缺失；B0 两列为零，但指标政策限制其用途。共同列名不取消各规格的语义。

真实 CLI 只能通过适配器读取合法上游包。阶段 5 Notebook 的人工合成固定预测可以调用纯统计层，必须明确人工合成来源，不捏造通过 `verify_predictions` 的模型包。这两种调用都可用于验证数学，却提供不同的来源证据。

纯统计接口为 `statistics.analyze(family, panel, predictions, calendar, purpose)`。返回 `weekly_metrics`、`method_weekly_metrics`、`summary`、`paired_differences`、`bootstrap_results`，E 另含 `seed_breakdown`。方法周表先检查该方法所有登记 seeds，再按周平均；CLI 的已验证来源与 Notebook 的人工分数可以复用该数学函数，但它们的来源声明必须保留。

## 4. 完整日历与评价资格

最终拟合的开发预测使用纽约入场年 2016—2023 的 XNYS 周日历；开发验证使用 2020—2023。分母在读到任何方法成绩之前确定，不能从成功预测表中出现的周数重新构造。源数据没有某周时，不伪造预测或标签，但周表仍记录该日历周和缺失原因。

旧冻结来源可能含 2015 年预热行：先核验完整来源和 roster，再按入场年对面板及全部预测器统一排除，并在 provenance 记录 `excluded_warmup_rows/weeks`。2015 年末发出、2016 年入场的首周仍在窗口内。新主线 fold→验证→冻结预测链可携带绑定的源快照清单字节；旧包缺此证据仍记 unknown，不因为它曾通过文件校验就改称 market。

先确定信号合格股票数，再看标签：至少 40 只信号合格股票才进入排序周判断；共同有限合法标签至少两只、标签不全相同。50 只合格而只得到 39 个标签，可以在这 39 个共同股票上算 IC；39 只原本合格则不满足排序门槛。标签缺失的合格行仍需要有限预测，不能用未来可得性改变信号集合。

每个方法的预测常数、非有限或缺失与数据侧标签不足、目标常数、整周缺失分别披露。常数 IC 无定义，不填零。收益误差有自己的合法集合；低于 40 股或目标常数的周仍可能有可定义误差，不能把两种集合硬并为一个。

平均 IC 按有效周等权，标准差采用 `ddof=1`，不足两周留空。MSE/MAE 先按周对股票平均，再按有效周平均。年度拆解按入场年，完整期均值直接由全部有效周重算，不先把每年均值等权平均。

## 5. 指标政策与单位检查

| 规格 | 正式允许的本阶段指标 | 不允许的解释 |
| --- | --- | --- |
| R/L 六规格 | IC 与登记的收益 MSE | 任意分数尺度都具有收益单位 |
| B0 | 仅 MSE | 将其常数 IC 的缺失当成学习模型故障或零相关 |
| B1 | 仅 IC | 把历史 20 日动量当下一周收益计算 MSE/MAE |
| E 五组/全部 seeds | score_norm 的 IC；y_pred_return 的 MSE 与 MAE | 用归一化 score 直接对收益求误差 |

例如 y=0.02、score_norm=2、d0=0.01，则收益预测是 0.02，平方误差为零。若误用分数，得到 `(2−0.02)^2=3.9204`。不能先计算这个错误值再覆盖；极端分数可能在中途溢出。共享 `evaluate_predictions(..., return_predictions=...)` 从开始就分离排序与误差输入。

误差很小不保证排名好，IC 很高不保证收益校准。正比例缩放保留数学上的排序，但改变误差与 Gaussian 探索尺度；浮点计算在巨大共同截距下还可能产生并列。图表、列名和政策应一起保留，不用无单位的“prediction”混写两种输出。

## 6. 配对差值、家族集合和种子

主线固定差值为 `IC_L3−IC_R3`。E 固定 H1=`IC_E-PG−IC_C-SUP`、H2=`IC_E-SPSA−IC_C-SUP`；每周先对固定 seeds 的 IC 差平均，然后跨周平均。这个顺序不是“先平均股票评分再算 IC”的集成。

E 的联合集合要求 C-SUP、所有 PG seeds、所有 SPSA seeds 在同一周均有效，两项主要区间因此使用同样周位置。各 H 自身无效周的统计另行保留，并分清数据原因与方法原因；另一 H 单独失败造成的 family 排除，不能被重复描述为本 H 的预测失败。

无效率以完整预定日历为分母，恰好 5% 仍未超过阈值，严格大于 5% 标记不稳定。删除坏周后再改分母会改变判定。例：100 周缺 5 周是 5%；缺 6 周是 6%。30 个 seeds 在一个周的结果也只是一周市场信息，不能把种子数乘进时间样本量。

在 `summary.primary_comparisons` 中，`expected_weeks` 是完整日历分母，`paired_weeks/excluded_weeks` 是共享主要支持及其损失；`own_pair_available_weeks` 和 `excluded_for_own_evidence` 描述该 H 自身，`excluded_by_shared_primary_support` 是自己可评价但因其他主要方法失败额外损失的周。`own_exclusion_causes/shared_exclusion_causes` 分别列数据/方法原因。不能只复制一项 `excluded_weeks` 就把全部损失归罪于某个方法。

另有预定的描述性辅助比较：主线 L3−B1、R3−B1、L1−R1、L2−R2；E 的 PG−SPSA、PG/SPSA−C-RANK、PG/SPSA−C-FROZEN、C-RANK−C-SUP。它们保留各自配对周与年度差值，不增加未登记区间、不替换主要 H1/H2，也不改变两项主要比较的共同支持。

最终 E 包有五 seeds，开发验证有三 seeds。原协议“至少 4/5 个种子总体差值为正”的确认条件只适用于预定五种子确认性评价；不对开发三 seeds 改成 2/3，也不把开发区间包装成封存测试结论。

## 7. 分段移动区块 bootstrap API

```python
from stockrank.evaluation.bootstrap import paired_interval

result = paired_interval(
    week_ordinals, differences,
    block_length=4, repetitions=2000, seed=42, confidence=0.95,
)
```

`week_ordinals` 是完整日历中的严格递增、非负整数位置；`differences` 是一维、有限的配对周差值。不能先把有效周重新编号成 0、1、2…，否则缺周会消失。纯函数不读文件、不修改输入、不评价模型。

按 ordinal 间隙分段。每段长度 n≥L 时，候选块是本段的 n−L+1 个重叠、非环形连续块；每轮独立抽 ceil(n/L) 个块，截断至本段原 n，再按原周数组合各段求均值。不同片段不共用一个混合块池。时间排序不能被任意打乱后仍称为移动区块。

相邻日历年或验证 fold 边界不自动制造缺口。只要实际周序号连续且属于共同有效集合，就可以延续同一段；真实缺周必须断开。这个规则没有额外增加未经登记的年末截断。

算法显式使用 PCG64。相同 ordinal、L、重复数和 seed 产生相同抽样索引；E 两个 H 共享 family 支持和设置，因而使用相同时间抽样。返回 `resampling_indices_sha256` 供核对，不能用“两个区间各有相同 seed”代替对相同支持的检查。

| `status` | 含义与处理 |
| --- | --- |
| `ok` | 结构允许重抽样，报告 point_estimate/lower/upper；常数差值可以形成点区间，并标 distribution_degenerate |
| `no_pairs` | 没有配对周；描述均值和区间均无定义 |
| `insufficient_contiguous_weeks` | 任一非空段短于 L；保留描述均值，lower/upper 为 null，不抽样 |
| `degenerate_single_block` | 唯一一段长度恰好 L，只有一个候选块；保留均值，不伪造零宽推断 |
| `degenerate_no_resampling_variation` | 多段都恰好长度 L，每段只有自身一个块；没有结构性重抽样变化，保留均值、无区间 |

常数数据与没有可抽样结构是不同问题：前者可能在合法丰富结构上得到所有重复值相同，后者在看到数据值之前就缺少重抽样自由度。不能把两者统一成“结果一样所以通过”。

结果还保存 confidence、block_length、repetitions、resampled_repetitions、seed、rng、quantile_method、paired_week_count、segment_lengths，以及每段 start/end ordinal、length、candidate_blocks、blocks_per_repetition。百分位使用线性插值，不另把 bootstrap 标准差误称分析标准误。

## 8. 固定统计协议与判断范围

主线使用 4 周、2,000 次、seed 42、95% 区间。E 主设置为 8 周、5,000 次、seed 20261109，两项比较各 97.5% 区间；1.25%/98.75% 百分位对应预定两比较 Bonferroni，4/13 周仅作全部保留的敏感性分析。某个 L 无法估计时保留状态，不能改用能出显著结果的 L 作为主结果。

统计报告同时给效应、区间、年度方向、覆盖、种子结果与适用性。E 的 0.005 实际意义参照不是自然常数，MSE 相对恶化超过 5% 是目标取舍提示，不是显著性检验。零误差参考、缺年度、无效区间或三种子开发来源需要明确“不适用/不可判定”及原因，不能默认为通过。

`descriptive_criteria` 分别列出幅度、区间下界、报告年度方向、五种子条件和覆盖；三种子时 `at_least_4_of_5_seeds_positive=null`。`formal_verdict=disabled_for_development_or_in_sample`，且 `improvement_claim_authorized=false`，即使描述条件都满足也不能宣布测试确认。MSE 比率严格大于 1.05 才报告超过 5% 恶化；不存在给接近边界结果另加宽松容差的政策。滚动 IC 固定 13 个连续有效周、至少 13 个，遇缺周断开，不把缩短窗口造成的跳动当稳定趋势。

当前输入全部为开发期。工具可以算描述区间，却不能据此认证未见测试成功；阶段7已合入main，通过独立统一门控对固定测试调用相同统计协议，见[工程指南](reproduction_report_guide.md)；本阶段CLI仍只接受开发来源。阶段 6 当前将相同冻结预测与同源日频价格接入交易账务，见[回测指南](backtest_guide.md)和[详细计划](stage_6_development_plan.md)。回测需要实际成交/估值时点及来源，不能仅用本阶段 IC 或周收益标签推断组合盈利。

## 9. 四个 CLI 与包级调用

以下路径是占位符，替换为完整已核验的合成包。每次运行在 `--output` 下创建唯一子目录，命令打印实际路径；不要覆盖源包，也不要把 `--output` 父目录误当可核验的单次运行。

```bash
python -m stockrank.cli evaluate-mainline --predictions artifacts/predictions/<合成预测包> --output artifacts/evaluation_mainline
python -m stockrank.cli evaluate-mainline --validation artifacts/validation/<合成验证包> --output artifacts/evaluation_mainline
python -m stockrank.cli verify-evaluation-mainline --evaluation artifacts/evaluation_mainline/<本次运行>

python -m stockrank.cli evaluate-posttraining --predictions artifacts/posttraining_predictions/<合成预测包> --output artifacts/evaluation_posttraining
python -m stockrank.cli evaluate-posttraining --validation artifacts/posttraining/<合成开发包> --output artifacts/evaluation_posttraining
python -m stockrank.cli verify-evaluation-posttraining --evaluation artifacts/evaluation_posttraining/<本次运行>
```

一个 evaluate 命令必须恰好选择 `--predictions` 或 `--validation`，不能同时传两者。上面两种来源演示是替代选择，不要求为了获得一份报告重新执行所有训练。

```python
from stockrank.evaluation.runner import run_evaluation, verify_evaluation

path = run_evaluation("mainline", "predictions", source_dir, output_dir)
manifest = verify_evaluation("mainline", path)
```

`run_evaluation` 返回新建运行目录 Path；`verify_evaluation` 返回已核验 manifest 字典，从保留的上游输入包重新计算全部结果。核验可能执行区块抽样复算，但不训练，不把重放动作当新的市场试验。

## 10. 输出结构和逐项证据

```text
<评价运行目录>/
  weekly_metrics.csv
  method_weekly_metrics.csv    仅 E：完整种子集合的每周方法平均
  paired_differences.csv
  summary.json
  bootstrap_results.json
  seed_breakdown.json          仅 E
  manifest.json
  inputs/source/               完整已核验的原来源包，含其 manifest
```

| 文件 | 核对什么 |
| --- | --- |
| weekly_metrics.csv | 每日历周/规格/seed 的 IC、合法收益误差、资格/标签数量、有效性及原因；无效周可见 |
| method_weekly_metrics.csv | 仅 E：各日历周/方法在完整固定 seeds 上的均值、状态及滚动值 |
| paired_differences.csv | 固定比较、共同周、逐周差值；E 是完整固定 seeds 的逐周平均差，没有 seed 列 |
| summary.json | 整期/年度、覆盖、数据与方法失效、指标政策、来源用途与判断边界 |
| bootstrap_results.json | 主要及全部预定敏感性设置、状态、片段、索引指纹、均值与区间 |
| seed_breakdown.json | E 三/五 seed 的整期/年度结果、离散性及适用性；每 seed 比较差另见 summary.primary_comparisons.seed_mean_differences |
| manifest.json | 注册 schema、family、source、来源/协议/文件哈希及清单；完成不等于所有 CI 有效 |

JSON 必须有限；未定义数字写 null 并配原因，CSV 按约定保留缺失。不要把所有空白填成 0 方便画图。指标表有状态字段，绘图先读取状态再决定显示空点、错误条或说明。

输入来源副本使整个目录可搬迁，不能依赖原机器绝对路径。完整来源的体积属于复核成本，不能只保留一个选中参数 JSON 就宣称可以重现全部选择和输入合法性。

当前 manifest 使用 `schema_version=1`、`artifact_type=evaluation`，保留 family、source_kind、purpose、origin、source_manifest_sha256、source_provenance、producer 与 files。`models_fitted=false`、`holdout_accessed=false`、`jointly_frozen_holdout=false` 明确本阶段边界；开发验证来源另记 `selected_on_reported_validation_folds=true`。两类开发报告均记 `evaluation_calendar_overlaps_selection_years=true`，不能只看模型已冻结就忽略选择用过这些年份。输出在临时目录完整计算后原子发布到 UUID 子目录，普通文件只读，目录仍可遍历；失败不发布一个伪成功的半包。核验重算时比较重新编码的确定性 CSV/JSON 与库存，不只相信保存摘要。

`producer` 留存代码和环境声明，来源文件的 SHA 绑定所提供的证据。重算能检查该包在当前核验实现下是否内部一致，不能加密认证历史生产者、证明文件从未被整体重写，或独立证实行情供应商口径。只读权限也不是不可变存储；研究可信度仍需固定输入、审查记录与外部来源相互支持。

## 11. 核验、故障与排查次序

核验顺序为库存/哈希 → 来源包合法性 → family/规格/seed/政策 → 日历/行键/资格 → 周指标/配对 → 全部区间与汇总。只验证输出哈希不足以证明其从固定输入计算而来；修改表格再改同一清单的 SHA，仍应因独立重算不一致被拒绝。

| 症状 | 先检查 | 正确处理 |
| --- | --- | --- |
| 输入被拒绝 | 是否传完整正确 family 包、源核验是否通过、规格/seed 是否齐全 | 恢复原包，不能手造缺失记录 |
| 比预期少很多有效周 | 完整日历、入场归属、标签缺失、信号资格和常数预测 | 读取逐周原因，不改变 40 股门槛或按结果删周 |
| B0 没有 IC、B1 没有 MSE | 指标政策 | 这是预定用途，不用数值函数强行补列 |
| 区间为 null | bootstrap 状态、最短连续段、候选块数 | 保留描述差值和原因，不改变正式 L |
| E 两 H 使用不同周 | family 支持、全部固定 seeds、共同索引 | 修对齐，不各选自己的最好有效周 |
| 开发三 seeds 未满足 4/5 | source purpose 与 seed_count | 报不适用，不改成 2/3 |
| 同一输入区间不同 | 版本、seed、ordinal、L、重复数、分位数方法 | 对比 manifest/索引指纹，不挑更显著版本 |
| 搬迁后无法核验 | 输入副本是否完整、旧绝对路径是否被误用 | 复制完整包，保持来源层级 |
| 评价看起来成功但源是 in_sample | source role 和训练范围 | 按训练内描述，不改名样本外 |

无效指标与程序错误要分开：合法短数据得到 `insufficient_contiguous_weeks` 可以是诚实完成的报告；损坏输入、违反模式或不一致的重算结果必须拒绝。不能靠把异常都捕获成“无显著改善”来隐藏实现问题。

## 12. 教学、运行版本与导出

05 以十四个步骤展示手算、单位、周权重、种子、完整日历、分段抽样、两个协议、AR(1) 反例、判断边界、只读产物与成本。使用足够长的合成 2022—2023 预测实际运行预定区块预算，不拟合模型；人工固定预测的来源会明确标记。

可选参数 `MAINLINE_SOURCE`、`POSTTRAINING_SOURCE` 可指向已有并核验通过的 synthetic 预测包，实际调用包级 run/verify 和篡改反例。不配路径的默认教学仍可运行，但它只验证人工固定预测的数学流程，不冒称完成了上游已训练包的评价链。验收可注入已有合成产物单独核对该可选路径，不为演示重新训练真实股票。

08 第 17 步改用公共统计接口。六周中间有洞形成两个三周片段时，正式 L=8/4/13 都不足；L=2 只作机制图，不“补救”正式区间。这让已有教学解释与实际工程规则一致。

阶段6已合入 `main`，阶段 5 的稳定入口使用 `main`，各本的版本及 Colab 链接见[Notebook 导航](../notebooks/README.md)。已有 checkout 不自动切分支或更新，记录实际 SHA 和 dirty/source hashes；05/08 需要包含阶段 5 统计 API 的版本，旧版 main 不能替代该版本。开发分支及其当时的检查结果保留在开发记录中。

图表显示用途、单位、周数、seed/协议和缺失原因；同一比较各敏感性设置全部保留。导出步骤 JSON、图表 PNG/PDF、声明的合成产物与哈希清单，排除凭据、环境、缓存和无关原始数据。实际 Notebook 内核运行、图表视觉检查、ZIP 核验以及 Colab 登录/Drive/下载分别记证据。

## 13. 运行与交付自查

1. 输入完整且上游已核验，family/source kind 与用途明确，没有测试期或新训练。
2. 日历独立生成，所有资格/缺失原因保留，规格政策与收益单位准确。
3. 主比较固定，E family/per-H 支持分清，三/五 seeds 不混用。
4. 每段恢复原长度，短段/退化准确报告，主设置和敏感性不按结果挑选。
5. 评价包可搬迁、可独立复算，篡改和不完整来源拒绝。
6. 教学、讲义、指南、详细计划和导航同步；实际通过数及远程 CI 仅按对应提交报告。

本阶段的完成证明评价工具按预定规则工作，不证明真实模型有效。区间是有限样本下的一个证据组成部分，来源可信、时间边界、预定比较、负结果和研究限制仍需同时呈现。
