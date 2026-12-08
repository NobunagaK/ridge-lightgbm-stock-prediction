# 阶段 6 工程指南：固定评分、交易成本与日频回测

阶段6实现已合入 `main`，将固定预测转换为组合、订单、成交、持仓、现金与日频净值，供课程报告解释信号的经济含义。它复用阶段 4/E 的来源包和同源日频快照，不训练模型、不重新选择配置、不读取2024—2025测试行情。

完整推导、手算、反例与迁移练习见[第16章](learning/16_backtest_costs.md)，逐步实验见[06_backtest_costs.ipynb](../notebooks/06_backtest_costs.ipynb)，范围与验收见[阶段6计划](stage_6_development_plan.md)。工程检查与阶段 6 Notebook 的默认验证运行使用合成输入；真实研究、独立重训和封存测试分别登记，不由一个成功回测包代替。

## 1. 入口依赖与输入用途

`family` 取 `mainline` 或 `posttraining`，`source_kind` 取 `predictions` 或 `validation`。输入是完整上游包，不是一份手写CSV或汇总IC表。

| 来源 | 用途与时间账户 | 模型身份 |
| --- | --- | --- |
| mainline / predictions | `in_sample`，开发历史单账户区间 | R1—R3、L1—L3、B1；另由面板资格生成B2，不建立B0账户 |
| mainline / validation | `development_validation`，V1—V4独立账户 | 同上，使用开发验证全局选定配置在各折保留的固定预测 |
| posttraining / predictions | `in_sample`，开发历史单账户区间 | C-FROZEN/C-SUP及三随机方法各5个种子，共17个预测器 |
| posttraining / validation | `development_validation`，V1—V4独立账户 | 两确定性对照及三随机方法各3个种子，共11个预测器 |

每个身份和每个有效账户段都独立执行0、10、25 bp。主线每完整段24个账户，E最终来源每段51个、开发验证来源每段33个。正式四折各自完整报告；教学预声明短窗口之外的折在日历元数据中标明，不制造不存在的账户。

`in_sample` 来自最终模型已经使用的开发历史；`development_validation` 的选择利用过相同验证年度。二者都不是独立最终测试，也不因完成交易记账变成确认性收益结论。

## 2. 环境与文件准备

使用项目锁定的Python 3.12环境，不新增回测专属依赖：

```bash
uv sync --frozen --system-certs
.venv/bin/python -m stockrank.cli --help
```

需要已有的完整预测/验证包及原始日频快照目录。源码克隆不会带来Git忽略的行情、模型、验证输出或认证信息。复核合成回测时，可运行[阶段 6 Notebook](../notebooks/06_backtest_costs.ipynb) 生成输入。正式行情回测使用已核验的预测或验证包与对应快照。

阶段 6 的稳定入口使用 `main`，各本的版本与 Colab 链接见[Notebook 导航](../notebooks/README.md)。已有checkout不自动更新，运行06前确认实际版本包含阶段6回测接口。Notebook展示内核与项目虚拟环境分开。项目计算通过锁定环境执行，图表读取保存结果；不要在正在使用的项目内核中重复`uv sync`。当前公开仓库匿名克隆，无需 GitHub token；仅识别到认证失败才提示隐藏输入凭据。Drive 挂载另需 Google 账号授权，浏览器下载也须实际核对；离线测试不覆盖这些网页交互。

## 3. 为什么必须传 `--snapshot`

周度预测没有日频价格路径。回测从固定快照的 `derived/<ticker>.csv` 读取价格。标签和账户共用[复权报价检查](../src/stockrank/prices.py)：开盘成交价须与 `open × (adj_close / close)` 一致，日终估值价须与供应商的 `adj_close` 一致，两项各自检查有限正值。核对容差为 `rtol=1e-10, atol=1e-12`。输入文件须保留 `open, close, adj_close, open_adj, close_adj` 五列；具备合法来源、字段相符的旧快照可照常使用。

适配层依次检查：

1. 上游包类型、完成状态、完整文件清单、开发用途和原面板来源记录。
2. 日频快照声明为development、XNYS，起止请求为2015-01-01至2024-01-01（右边界不包含），注册50股且没有未解决的下载错误。
3. 面板保存的快照`run_id`和manifest精确SHA-256，与传入快照一致；股票池哈希也必须一致。
4. 日频文件日期先通过2015—2023 XNYS范围检查，再核验文件与解析价格；不借完整性检查绕过测试期边界。
5. 完整来源核验、源面板时间窗、调整价格及已有可用标签交叉核对。

快照可有`checks_passed`或`review_required`状态：后者不自动代表所有价格适合执行。重复日期、非正或非有限报价在价格矩阵中保留为不可用，由账户层区分新买阻止与持仓失效，不静默挑一条重复值。已有可用标签应与同源开盘比率一致；不通过价格回填被明确标为不可用的标签。

**旧包兼容边界。** 旧面板未内嵌快照manifest，但保留了源run_id和精确SHA时，可以显式提供匹配的原快照完成绑定；不改写旧包。缺少可验证绑定的旧包拒绝。`market/synthetic/unknown`来源保留其证据状态，未知来源不能因字段完整就改称真实市场。

## 4. 运行命令

将路径替换为本机已经生成并核验过的目录。`--predictions`和`--validation`必须且只能提供一个。

```bash
.venv/bin/python -m stockrank.cli backtest-mainline \
  --predictions /path/to/mainline_predictions \
  --snapshot /path/to/exact_daily_snapshot \
  --output artifacts/backtest/mainline

.venv/bin/python -m stockrank.cli backtest-mainline \
  --validation /path/to/mainline_validation \
  --snapshot /path/to/exact_daily_snapshot \
  --output artifacts/backtest/mainline_validation

.venv/bin/python -m stockrank.cli backtest-posttraining \
  --predictions /path/to/posttraining_predictions \
  --snapshot /path/to/exact_daily_snapshot \
  --output artifacts/backtest/posttraining

.venv/bin/python -m stockrank.cli backtest-posttraining \
  --validation /path/to/posttraining_validation \
  --snapshot /path/to/exact_daily_snapshot \
  --output artifacts/backtest/posttraining_validation
```

`--output`是输出父目录，`--output-dir`为同义参数。每次发布新的UUID子目录，返回路径才是后续核验对象。输出不能放进任一输入目录，以免复制自身或污染原件。命令没有改成本、top比例、测试期或任意起止日期的开关。

```bash
.venv/bin/python -m stockrank.cli verify-backtest-mainline \
  --backtest artifacts/backtest/mainline/<运行目录>

.venv/bin/python -m stockrank.cli verify-backtest-posttraining \
  --backtest artifacts/backtest/posttraining/<运行目录>
```

Python入口与CLI一致：

```python
from stockrank.backtest.runner import run_backtest, verify_backtest

path = run_backtest(
    "mainline", "predictions",
    "/path/to/mainline_predictions", "/path/to/exact_daily_snapshot",
    "artifacts/backtest/mainline",
)
manifest = verify_backtest("mainline", path)
print(path, manifest["status"], manifest["account_count"])
```

CLI返回0表示运行/核验命令完成，不保证所有账户均有效。来源/文件错误通常返回1；中断返回130。必须同时检查manifest状态和逐账户结果，不把shell成功码当成策略成功。

## 5. 决策规则与缺失状态

[backtest/rules.py](../src/stockrank/backtest/rules.py)的`target_weights`只读信号时信息，不读未来标签或执行价格。包级入口保证完整注册股票截面；低层规则函数本身不能证明数据源完整。

| 场景 | 结果 |
| --- | --- |
| 完整截面、N≥40、必要评分有效 | 排名组取ceil(20%×N)，按分数降序、ticker升序，选中股等权 |
| 完整截面、N<40、必要信息有效 | `cash / below_minimum_eligible`，下一开盘转现金 |
| 排名组的合格股票缺分数或有非有限数 | `invalid / missing_eligible_score`，不是低资格现金 |
| 整个信号周缺失 | `missing_signal_rows`，独立日历仍保留该周 |
| 已存在的周缺注册股票行 | 来源适配拒绝，不把缺行改成不合格 |
| B2 | 只依据资格，对全部合格股等权，不依赖评分 |
| B0 | 仅MSE基准，拒绝创建组合 |

B1使用原始`ret_20`。E使用固定确定性`score_norm`；回测不从Gaussian策略再采样动作。并列按ticker执行，与Rank IC采用平均秩的统计定义分开。

标签仅用于来源一致性检查，不能决定当时选股。信号合格但标签缺失的股票仍按规则得到评分与目标；随后需要的真实执行/估值价格是否可用，在正确时点单独处理。

## 6. 账户与费用契约

[backtest/accounting.py](../src/stockrank/backtest/accounting.py)的接口为：

```python
simulate_account(
    windows, signals, open_prices, close_prices,
    specification=..., seed=..., cost_bps=..., min_stocks=40,
)
```

输入`windows`为连续完整持有期的signal/entry/exit会话；相邻窗口的退出等于下一窗口入场。价格表是完整会话×注册股票。每个账户初始现金净值为1；模拟持仓用调整价格单位，非真实股数。

按当前开盘重估旧持仓得到V⁻与权重a，目标b相对扣费后净值。`solve_post_cost_ratio(a,b,cost_rate=c)`在绝对值断点间解析求解：

$$z+c\sum_i|zb_i-a_i|=1.$$

`solve_post_cost_ratio_bisection`提供独立二分核对。执行按先卖后买记录现金流，不通过借款支付费用；同时核对费用残差、资金变化与净值恒等式，当前核对容差为atol/rtol均1e-12。

实际费率只有0、10、25 bp。q为买卖绝对金额合计/V⁻，没有除以二；初始、末次和合法现金调仓都进入平均q及分位数。现金收益固定为零，没有融资、卖空、整数股、税费或容量模型。

### 缺报价

- 新选股票从未持有且执行开盘不可用：原目标保留，可执行目标置零，不重新归一、不补选；该分配留现金，调仓为`partial_execution / missing_new_open`。
- 已有持仓的执行开盘不可用：账户`invalid / missing_held_open`。
- 已有持仓的每日估值收盘不可用：账户`invalid / missing_held_close`。
- 账户失效后保留此前账本和失效行，全期指标为空；不能把可见前缀当作成功全期路径。

## 7. 时间段与终止

正式`predictions`来源在2016—2023开发历史形成一个`in_sample`段，完整内部跨年持有期保留。正式`validation`来源形成V1—V4四个独立账户，每折从现金开始，在该折最后完整退出开盘平仓，首末成本都计入。

入场年不是信号年。每个窗口还必须完整退出在相应边界之前；2023末跨入2024的持有期不补测试价格。最后净值事件为`final_open`，不是最后交易日收盘，也不是下载文件的最后一行。

日历与价格元数据在`manifest.calendar_and_prices`保存，逐段记录`registered_weeks`、`declared_window_weeks`、`complete_holding_weeks`、`excluded_boundary_weeks`、`missing_prediction_weeks`和状态。缺周不压缩成连续时间。

仅明确synthetic来源可以在原始快照manifest中预声明：

```json
"backtest_teaching_window": {
  "entry_start": "2023-01-01",
  "entry_end_exclusive": "2023-02-28"
}
```

该声明在面板绑定快照哈希之前产生；它是06教学数据生成规则，不是修改现有manifest的操作指令。不能因为预测缺失而事后缩短范围，不能给真实来源添加这个字段绕过完整开发范围。

## 8. 输出目录与五本账

```text
<运行目录>/
  manifest.json
  summary.json
  orders.csv
  trades.csv
  holdings.csv
  daily_nav.csv
  rebalances.csv
  t5.csv                      # 主线专用
  f3.csv                      # 主线专用，报告图3的10 bp数据
  inputs/
    source/                   # 完整预测或验证源包
    snapshot/                 # 精确绑定的原日频快照
```

所有账本以`segment/specification/seed/cost_bps`区分账户，并保留`session/event`。确定性规格的seed为空。不要将同一天不同event去重，也不要混算不同成本或账户段。

| 账本 | 主要字段与解释 |
| --- | --- |
| orders | ticker、score_norm、target_weight/executable_weight、pre_units/pre_value、target_value/executed_target_value、requested_delta_value/executed_delta_value、status/reason |
| trades | side、非负units、price、gross_amount、cost、带符号cash_flow；只有实际成交进入本表 |
| holdings | ticker、units、price、market_value、weight、status；记录实际持仓的估值，不是完整候选清单 |
| daily_nav | initial_open/close/final_open或失效事件，nav、cash、holdings_value、trading_cost、drawdown、status |
| rebalances | pre_nav/post_nav、cash_before/after、z、traded_fraction、gross_traded、cost、eligible_count、selected_count、executed_count、status/reason |

`orders.status`区分`executed/unchanged/blocked/unexecuted`；调仓状态区分`rebalanced/cash/partial_execution/liquidated/invalid`。一个`blocked`新买不必使账户失效；一个`invalid`持仓估值则使全期结果不可验证。已有持仓缺执行开盘但信号合法时，`unexecuted`订单保留计划权重，未知金额为空、`executed_delta_value=0`，无新增成交；缺信号时目标未知，不造订单。

## 9. 汇总字段与主表/图3

`summary.accounts`为平面逐账户记录，含身份、status/reason/failure、起止会话、`calendar_days`、`year_basis_days=365.25`、`short_horizon_annualization`和各指标。

| 字段 | 定义与空值条件 |
| --- | --- |
| cumulative_return / final_nav | 最终清仓净值相对初始1的收益及财富；失效时为空 |
| cagr | 实际日历天数/365.25复合年化；溢出时为空并记录原因 |
| max_drawdown | 初始开盘、每日收盘和最终开盘路径的最大回撤幅度 |
| mean_traded_fraction | 所有计划执行事件的q均值，包含初末和现金事件 |
| traded_fraction_distribution | q的min/p25/median/p75/max；分位数用linear |
| mean_cash_weight | 每日收盘cash/nav的均值；不是所有event混合平均 |
| total_cost | 实际成交费用金额之和，不是最终财富差的别名 |
| annualized_volatility | 连续收盘简单收益样本标准差×sqrt(252)，不足两项收盘收益为空 |
| metric_reasons | 指标不可用的具体原因；空值不填零 |

结束日期早于起始日期的一周年时`short_horizon_annualization=true`；CAGR分母仍采用实际日数/365.25。这两项规则分别判断完整日历年和计算年化，不用365.25天替代周年边界。初始开盘到首日收盘、最后收盘到最终开盘不混入完整收盘日收益的波动率，但继续影响累计收益与回撤。

主表T5固定为R3/L3/B1/B2×三个费率，保留失败行及原因；其他学习规格仍有完整账户和账本。`f3.csv`固定同四组10 bp的已完成路径。失效账户的前缀只留在`daily_nav.csv`供审计，不作为图3中的完整成绩线。**这里F3指报告Figure 3，不是特征组F3。**

## 10. E跨种子汇总

E独立重放每个种子，不先平均评分或净值。两确定性对照各是一份账户；三个随机方法分别按`segment/specification/cost_bps`汇总。

`summary.seed_summary`列出`seeds`、`n_completed`、`failed_seeds`及`metrics`。全部登记种子完成且该指标均有定义时，才给`mean/std/min/max`；std采用ddof=1。只要一个所需种子失效，不能报告其余种子的均值冒充完整结果；即使账户都完成，某项指标因短样本不可定义，该项汇总也应为空。

E不重复输出主线T5/F3，不重新生成B1/B2。开发验证实际三seed、最终预测来源五seed，数量从经核验的来源读取，不人为补足。确定性控制不复制为多次实验。

## 11. 保存、核验与失败包

输出先在临时目录完成，原子发布到UUID子目录。普通文件设只读，目录仍可进入；这种权限是防误写，不是不可篡改存储。输入复制保留相对层级，完整目录移动到另一机器后不依赖原绝对路径。

manifest使用`artifact_type=backtest`、`schema_version=1`，包含family/source_kind/purpose/origin、两份来源manifest哈希、`source_provenance`、`calendar_and_prices`、成本、主规格、账户数、producer与files。`models_fitted=false`和`holdout_accessed=false`描述回测本身；上游合成模型确实可能经过训练，不能因此写成整个教学链零fit。

包状态为`completed`或`completed_with_invalid_accounts`。后一种是完整保存了失败证据，不是全账户成功。账户状态为`completed/invalid`。输入不兼容或计算异常发生在发布前时，不发布伪成功半包；中断后保留完整上游，修复后新建回测运行。本阶段没有训练checkpoint式的回测续跑接口。

`verify_backtest`先检查清单、来源绑定和哈希，再从保留的原始输入重新适配、重算每个账户和报告，比较确定性CSV/JSON；不仅检查summary中的数字是否看起来合理。核验从冻结评分重建账本，不重新运行模型推理、fit或选择，也不信任伪造的胜者表。主线预测包不含六模型权重；完整模型恢复需要另外保存原模型包。

producer记录代码哈希、Git与锁文件信息、Python及依赖版本。来源模型包仍遵守其既有版本加载策略；回测producer是可追溯记录，不能把字段存在当作生产者身份认证。跨环境应先恢复锁定依赖，重放不一致时检查版本与输入，不能改清单“修复”差异。

## 12. 06 Notebook的真实计算与资源

十三步讲解：contracts、hand_portfolio、cost_arithmetic、rebalance、timing、missing_quotes、baseline_ties、synthetic_inputs、mainline_backtest、extension_backtest、path_metrics、artifacts、resources。

前七步使用独立小型手算与低层接口。第八步通过[stage6_inputs.py](../notebooks/lessons/stage6_inputs.py)生成同源合成OHLCV，实际调用股票池、特征、标签、分区与模型接口；主线执行192+6次拟合，E执行完整教学网格144条核心曲线/18条消融、最终17个预测器。教学更新预算缩小但网格不缩水，原始快照提前声明短回测域；不存在手工伪造已完成包。

首次准备可能是本Notebook最耗时的部分，具体耗时以运行记录为准。缓存保存来源与完整包，后续核验复用，不因重复绘图重新拟合；源代码/输入/模式变化时不能把旧缓存冒充同一运行。失败需要保留原因，不为了凑齐种子改随机数。

资源报告把合成前置训练与回测/机制检查分开。回测不fit，但来源核验、复制、重放与CSV写盘均有成本；只测内部账户循环不能代表整个教学流程。安装、内核绘图、网页认证、挂载及浏览器下载的时间也不应混为算法耗时。

Notebook图表保留SYNTHETIC标记。`lab.export(download=False)`生成当次归档，Colab可显式`download=True`；下载失败仍可从运行目录获取ZIP。完整包可能大于单张图，移动后再次核验，保留源目录层次。

## 13. 排错顺序

| 现象 | 核对与处理 |
| --- | --- |
| source/snapshot SHA或run_id不匹配 | 找回面板绑定的原快照；新下载即使同日期也不是同一输入 |
| 旧包没有来源绑定 | 保留旧证据并从可信原输入重建新包；不手写哈希/来源类型 |
| snapshot超出开发日期 | 使用正确开发快照；不要放宽护栏读取测试价格 |
| incomplete ticker cross-section | 检查面板是否遗漏股票行；明确不合格也应保留行 |
| missing_signal_rows | 比较独立日历与实际预测周，不靠缩短区间隐藏缺口 |
| missing_eligible_score | 检查该身份/seed的评分与状态；不删股、不填0 |
| missing_new_open | 查看blocked订单和现金，通常是可继续的部分执行 |
| missing_held_open/close | 全期指标不可验证，保留失效账本与源数据问题 |
| q看起来约为2而不是1 | 完全换仓包含买卖两侧；先核对定义，不擅自除2 |
| CAGR很大但只有数周 | 查看实际calendar_days与短期年化标记，不解释为一年实绩 |
| seed_summary某项为空 | 检查全部登记seed状态及该指标是否逐个有定义 |
| 核验文件清单/重放失败 | 检查复制完整性、额外文件、版本和源码；不改manifest消除错误 |

## 14. 验收证据与复现交接

应分别记录：闭式手算与独立二分、随机合法权重核对、两份现金恒等式、首次/末次费用、60/40与缺新仓、时间边界、完整截面/缺评分/B2、持仓缺价失效、三费率和全部seed、同源输入绑定、搬迁重放、损坏反例及Notebook完整顺跑。

工程检查、深入讲义、指南、详细计划、图表可读性与真实实验各有证据。正式研究仍在全部研究代码与离线检查完成后开展，按固定快照与配置先云端开发、联合冻结/最终拟合、预定测试，再本地独立重训比较，见[阶段7指南](reproduction_report_guide.md)。一个可下载的回测ZIP不代表阶段7已完成，也不证明策略可实盘盈利。
